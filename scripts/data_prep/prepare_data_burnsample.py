"""Prepare real data (no labels) for inference: <out>/data/part-NNNNNN.parquet + <out>/data_meta/part-NNNNNN.parquet

Pulse parts: time, charge, sensor_id, auxiliary + the --extra-pulse-cols (default: all usable ones), like prepare_pid_data.py.
"""
import argparse, glob, json, math
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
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

base = Path(args.base)
runs = pd.read_csv(args.runs_csv)
T = float(runs["livetime_s"].sum())
weight = 1.0 / T

# 1. events that belong to the chosen runs
ev, rn, l3 = [], [], []
for f in sorted(glob.glob(str(base / "**" / "truth" / "*.parquet"), recursive=True)):
    cols = ["event_no", args.truth_run_col, "L3_oscNext_bool"]
    t = pq.read_table(f, columns=cols).to_pandas()
    t = t[t[args.truth_run_col].isin(runs["run"].values)]
    if args.require_l3:
        t = t[t["L3_oscNext_bool"] == 1]
    ev.append(t["event_no"].to_numpy()); rn.append(t[args.truth_run_col].to_numpy())
    l3.append(t["L3_oscNext_bool"].to_numpy())
ev, rn, l3 = np.concatenate(ev), np.concatenate(rn), np.concatenate(l3)
o = np.argsort(ev); ev, rn,  l3 = ev[o], rn[o], l3[o]
print(f"events in chosen runs: {len(ev):,}", flush=True)

# 2. pulses of those events (an event can be split over two files: just collect everything)
value_set = pa.array(ev)
chunks = []
files = sorted(glob.glob(str(base / "SplitInIcePulses" / "part-*.parquet")))
for i, f in enumerate(files):
    t = pq.read_table(f, columns=PULSE_COLS + args.extra_pulse_cols)
    t = t.filter(pc.is_in(t["event_no"], value_set=value_set))
    if t.num_rows == 0:
        continue
    c = {k: t[k].to_numpy() for k in PULSE_COLS}
    chunks.append({
        "event_no": c["event_no"],
        "time": c["dom_time"].astype(np.float32),
        "charge": c["charge"].astype(np.float32),
        "sensor_id": ((c["string"] - 1) * 60 + (c["dom_number"] - 1)).astype(np.int16),
        "auxiliary": (np.nan_to_num(c["hlc"]) == 0).astype(np.int8),
        **{k: to_store_dtype(k, t[k].to_numpy()) for k in args.extra_pulse_cols},
    })
    if i % 50 == 0:
        print(f"pulse file {i}/{len(files)}", flush=True)
pul = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
del chunks

# 3. sort by event, then time; one row range per event
o = np.lexsort((pul["time"], pul["event_no"]))
pul = {k: v[o] for k, v in pul.items()}
evs, start, cnt = np.unique(pul["event_no"], return_index=True, return_counts=True)
run_of = rn[np.searchsorted(ev, evs)]
l3_of  = l3[np.searchsorted(ev, evs)]
n_nopulse = len(ev) - len(evs)
print(f"events with pulses: {len(evs):,}   without pulses (dropped): {n_nopulse:,}", flush=True)

# 4. write parts
out = Path(args.out)
(out / "data").mkdir(parents=True, exist_ok=True)
(out / "data_meta").mkdir(parents=True, exist_ok=True)
E = args.events_per_part
for p in range(math.ceil(len(evs) / E)):
    a, b = p * E, min((p + 1) * E, len(evs))
    r0, r1 = start[a], start[b - 1] + cnt[b - 1]
    pq.write_table(pa.table({k: pul[k][r0:r1] for k in ("time", "charge", "sensor_id", "auxiliary", *args.extra_pulse_cols)}),
                   out / "data" / f"part-{p:06d}.parquet")
    first = start[a:b] - r0
    n = b - a
    pq.write_table(pa.table({
        "event_id": evs[a:b].astype(np.int64),            # = event_no for data
        "batch_id": np.full(n, p, np.int32),
        "first_pulse_index": first.astype(np.int64),
        "last_pulse_index": (first + cnt[a:b] - 1).astype(np.int64),
        "label": np.full(n, -1, np.int8),                 # no labels for data
        "dataset": np.zeros(n, np.int32),
        "event_no": evs[a:b].astype(np.int64),
        "run": run_of[a:b].astype(np.int64),
        "L3_oscNext_bool": l3_of[a:b].astype(np.int8),
        "total_subrun_weight": np.full(n, weight),
    }), out / "data_meta" / f"part-{p:06d}.parquet")

(out / "settings.json").write_text(json.dumps({
    "runs_csv": args.runs_csv, "n_runs": int(len(runs)), "T_seconds": T, "total_subrun_weight": weight,
    "n_events": int(len(evs)), "n_events_without_pulses": int(n_nopulse),
    "events_per_part": E, "extra_pulse_cols": args.extra_pulse_cols}, indent=2))
print("done")