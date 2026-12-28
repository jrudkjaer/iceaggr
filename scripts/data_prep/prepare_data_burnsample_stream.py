"""Prepare real data (no labels) for inference, streaming version of prepare_data_burnsample.py.

Same output as prepare_data_burnsample.py:
    <out>/data/part-NNNNNN.parquet       time, charge, sensor_id, auxiliary (sorted by event, then time)
                                         + the --extra-pulse-cols (default: all usable ones)
    <out>/data_meta/part-NNNNNN.parquet  event_id, batch_id, first/last_pulse_index, label, dataset,
                                         event_no, run, L3_oscNext_bool, total_subrun_weight
    <out>/settings.json

Difference: the pulse files are read one after another and every finished event is written out,
so memory stays at a few GB instead of holding all pulses of all events at once.
This works because the pulse files are ordered by event_no and an event is split over at most
neighbouring files. An event that also appears in the next file is held back until that file has
been read. If an event turns up again after it was written, the script stops with an error.
"""
import argparse, glob, json, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from iceaggr.data.pulse_columns import ALL_EXTRA_COLUMNS, check_extra_columns, to_store_dtype

PULSE_COLS = ["event_no", "dom_time", "charge", "string", "dom_number", "hlc"]

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)        # .../ic86_2011_2022_burnsample
ap.add_argument("--runs-csv", required=True)    # from select_data_runs.py
ap.add_argument("--out", required=True)
ap.add_argument("--events-per-part", type=int, default=200_000)
ap.add_argument("--truth-run-col", default="RunID")
ap.add_argument("--require-l3", action="store_true", help="keep only events with L3_oscNext_bool == 1")
ap.add_argument("--extra-pulse-cols", nargs="*", default=list(ALL_EXTRA_COLUMNS),
                help="Raw pulse columns to store besides time, charge, sensor_id, auxiliary (default: all usable ones, "
                     "see iceaggr.data.pulse_columns). Give the option with nothing after it to store none.")
args = ap.parse_args()
args.extra_pulse_cols = list(check_extra_columns(args.extra_pulse_cols))
OUT_COLS = ("time", "charge", "sensor_id", "auxiliary", *args.extra_pulse_cols)

t_start = time.time()
base = Path(args.base)
runs = pd.read_csv(args.runs_csv)
T = float(runs["livetime_s"].sum())
weight = 1.0 / T
E = args.events_per_part

# 1. events that belong to the chosen runs (same as prepare_data_burnsample.py)
ev, rn, l3 = [], [], []
for f in sorted(glob.glob(str(base / "**" / "truth" / "*.parquet"), recursive=True)):
    t = pq.read_table(f, columns=["event_no", args.truth_run_col, "L3_oscNext_bool"]).to_pandas()
    t = t[t[args.truth_run_col].isin(runs["run"].values)]
    if args.require_l3:
        t = t[t["L3_oscNext_bool"] == 1]
    ev.append(t["event_no"].to_numpy()); rn.append(t[args.truth_run_col].to_numpy())
    l3.append(t["L3_oscNext_bool"].to_numpy())
ev, rn, l3 = np.concatenate(ev).astype(np.int64), np.concatenate(rn), np.concatenate(l3)
o = np.argsort(ev, kind="stable"); ev, rn, l3 = ev[o], rn[o], l3[o]
n_dup = int(np.sum(np.diff(ev) == 0))
if n_dup:
    print(f"WARNING: {n_dup:,} duplicate event_no in the truth files, keeping the first of each", flush=True)
    keep = np.r_[True, np.diff(ev) != 0]
    ev, rn, l3 = ev[keep], rn[keep], l3[keep]
print(f"events in chosen runs: {len(ev):,}", flush=True)
if len(ev) == 0:
    raise SystemExit("no events in the chosen runs")


def in_chosen_runs(e):
    """True for every pulse whose event_no is in ev (ev is sorted; much faster than pc.is_in on 40M ids)."""
    i = np.searchsorted(ev, e)
    i[i == len(ev)] = 0
    return ev[i] == e


EMPTY = {"event_no": np.empty(0, np.int64), "time": np.empty(0, np.float32), "charge": np.empty(0, np.float32),
         "sensor_id": np.empty(0, np.int16), "auxiliary": np.empty(0, np.int8),
         **{c: to_store_dtype(c, np.empty(0)) for c in args.extra_pulse_cols}}


def load(f):
    """Pulses of one file that belong to the chosen events, converted like prepare_data_burnsample.py."""
    t = pq.read_table(f, columns=PULSE_COLS + args.extra_pulse_cols)
    keep = in_chosen_runs(t["event_no"].to_numpy())
    if not keep.any():
        return EMPTY
    c = {k: t[k].to_numpy()[keep] for k in PULSE_COLS + args.extra_pulse_cols}
    return {
        "event_no": c["event_no"].astype(np.int64),
        "time": c["dom_time"].astype(np.float32),
        "charge": c["charge"].astype(np.float32),
        "sensor_id": ((c["string"] - 1) * 60 + (c["dom_number"] - 1)).astype(np.int16),
        "auxiliary": (np.nan_to_num(c["hlc"]) == 0).astype(np.int8),
        **{k: to_store_dtype(k, c[k]) for k in args.extra_pulse_cols},
    }


def take(d, m):
    return {k: v[m] for k, v in d.items()}


def cat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in EMPTY}


# 2. + 3. + 4. read the pulse files in order, write every finished event
out = Path(args.out)
(out / "data").mkdir(parents=True, exist_ok=True)
(out / "data_meta").mkdir(parents=True, exist_ok=True)

written = np.zeros(len(ev), dtype=bool)   # safety check: no event may be written twice
n_parts = 0
n_events_written = 0
n_l3_written = 0
buf, buf_n = [], 0                         # finished events waiting to be written (pulses, number of events)


def write_parts(final=False):
    """Sort the buffered events and write full parts of E events (and the rest when final)."""
    global buf, buf_n, n_parts, n_events_written, n_l3_written
    if not buf:
        return
    pul = cat(buf)
    o = np.lexsort((pul["time"], pul["event_no"]))
    pul = take(pul, o)
    evs, start, cnt = np.unique(pul["event_no"], return_index=True, return_counts=True)
    a = 0
    while len(evs) - a >= E or (final and a < len(evs)):
        b = min(a + E, len(evs))
        r0, r1 = start[a], start[b - 1] + cnt[b - 1]
        idx = np.searchsorted(ev, evs[a:b])
        if written[idx].any():
            raise SystemExit(f"event(s) {evs[a:b][written[idx]][:5]} were already written: "
                             f"an event is split over pulse files that are not neighbours")
        written[idx] = True
        p = n_parts
        pq.write_table(pa.table({k: pul[k][r0:r1] for k in OUT_COLS}), out / "data" / f"part-{p:06d}.parquet")
        first = start[a:b] - r0
        n = b - a
        l3_part = l3[idx].astype(np.int8)
        pq.write_table(pa.table({
            "event_id": evs[a:b].astype(np.int64),            # = event_no for data
            "batch_id": np.full(n, p, np.int32),
            "first_pulse_index": first.astype(np.int64),
            "last_pulse_index": (first + cnt[a:b] - 1).astype(np.int64),
            "label": np.full(n, -1, np.int8),                 # no labels for data
            "dataset": np.zeros(n, np.int32),
            "event_no": evs[a:b].astype(np.int64),
            "run": rn[idx].astype(np.int64),
            "L3_oscNext_bool": l3_part,
            "total_subrun_weight": np.full(n, weight),
        }), out / "data_meta" / f"part-{p:06d}.parquet")
        n_parts += 1
        n_events_written += n
        n_l3_written += int(l3_part.sum())
        a = b
    # keep the events that did not fill a whole part
    rest = slice(start[a], len(pul["event_no"])) if a < len(evs) else slice(0, 0)
    buf = [take(pul, rest)] if a < len(evs) else []
    buf_n = len(evs) - a


files = sorted(glob.glob(str(base / "SplitInIcePulses" / "part-*.parquet")))
cur = load(files[0]) if files else EMPTY
for i in range(len(files)):
    nxt = load(files[i + 1]) if i + 1 < len(files) else EMPTY
    # events that continue in the next file are held back and merged with it
    if len(nxt["event_no"]) and len(cur["event_no"]):
        hold = np.isin(cur["event_no"], np.unique(nxt["event_no"]))
    else:
        hold = np.zeros(len(cur["event_no"]), dtype=bool)
    done = take(cur, ~hold)
    if len(done["event_no"]):
        buf.append(done)
        buf_n += len(np.unique(done["event_no"]))
    if buf_n >= E:
        write_parts()
    cur = cat([take(cur, hold), nxt])
    if i % 50 == 0:
        print(f"pulse file {i}/{len(files)}   events written {n_events_written:,}   "
              f"parts {n_parts}   {time.time() - t_start:.0f} s", flush=True)
write_parts(final=True)

n_nopulse = len(ev) - n_events_written
print(f"events with pulses: {n_events_written:,}   without pulses (dropped): {n_nopulse:,}   "
      f"passing L3: {n_l3_written:,}", flush=True)

(out / "settings.json").write_text(json.dumps({
    "runs_csv": args.runs_csv, "n_runs": int(len(runs)), "T_seconds": T, "total_subrun_weight": weight,
    "n_events": int(n_events_written), "n_events_without_pulses": int(n_nopulse),
    "n_events_l3": int(n_l3_written), "require_l3": bool(args.require_l3),
    "events_per_part": E, "script": "prepare_data_burnsample_stream.py",
    "extra_pulse_cols": args.extra_pulse_cols}, indent=2))
print(f"done in {time.time() - t_start:.0f} s")
