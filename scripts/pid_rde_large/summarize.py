"""Compare setups with a baseline, seed by seed, at ALL neutrino energies. Writes an Obsidian note, the same text as
<scores>/summary.txt, and <scores>/runs.csv.

Reads <scores>/<setup>_seed<n>.parquet from score_events.py. Validation events without muongun 139008.
    python scripts/pid_rde_large/summarize.py --scores predictions/pid_rde_large \
        --prepared <prepared folder> --note notes/PID_rde_large_results.md
"""
import argparse
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp
from scipy.stats import t as student

from iceaggr.models.pid_evaluation import load_prepared_summary, rescale_weights_by_dataset

ENERGY_EDGES = (0, 5, 10, 30, 100, 300, 1000, np.inf)
BKG_FRACTIONS = (0.01, 0.003, 0.001, 0.0003)
BKG_RATES = (0.003, 0.01, 0.03, 0.1)                  # Hz

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scores", required=True)
ap.add_argument("--prepared", required=True)
ap.add_argument("--note", required=True)
ap.add_argument("--baseline", default="baseline")
ap.add_argument("--setups", nargs="+", default=["rde"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = ap.parse_args()
scores, note = Path(args.scores), Path(args.note)
now = datetime.datetime.now()
head = (f"---\ntitle: PID rde on the large set – results\ncreated: {now:%Y-%m-%d}\n"
        "tags: [icecube, pid, iceaggr, ablation]\n---\n\n# PID rde on the large set – results\n\n"
        "Automatic output of `iceaggr/scripts/pid_rde_large/summarize.py`. "
        "Background: [[PID_extra_variables_ablation]].\n\n")

wanted = [(s, k) for s in [args.baseline] + args.setups for k in args.seeds]
missing = [f"{s}_seed{k}" for s, k in wanted if not (scores / f"{s}_seed{k}.parquet").exists()]
if missing:
    note.write_text(head + f"> [!failure] Not finished: {len(missing)} of {len(wanted)} runs are missing\n> "
                    + ", ".join(missing) + "\n>\n> See the README in `slurm/pid_rde_large/` for how to restart them.\n")
    raise SystemExit(f"missing runs: {missing}")

meta = pd.concat([pd.read_parquet(f, columns=["event_id", "dataset", "label", "class_weight", "energy"])
                  for f in sorted(Path(args.prepared, "val_meta").glob("*.parquet"))], ignore_index=True)
meta = meta[meta["dataset"] != 139008].reset_index(drop=True)
label = meta["label"].to_numpy()
y = np.minimum(label, 2)
nu = y == 2
energy = meta["energy"].to_numpy()
w, _ = rescale_weights_by_dataset(meta["class_weight"].to_numpy(), meta["dataset"].to_numpy(),
                                  load_prepared_summary(f"{args.prepared}/summary.csv"))
if not np.isfinite(w).all():
    raise RuntimeError("non-finite class weights")

groups = {"all neutrinos": nu, "νe": label == 2, "νμ": label == 3, "ντ": label == 4}
energy_names = []
for lo, hi in zip(ENERGY_EDGES[:-1], ENERGY_EDGES[1:]):
    name = f"above {lo} GeV" if np.isinf(hi) else f"{lo}–{hi} GeV"
    groups[name] = nu & (energy >= lo) & (energy < hi)
    energy_names.append(name)
if sum(groups[n].sum() for n in energy_names) != nu.sum():
    raise RuntimeError("the energy ranges do not cover all neutrinos")


def measure(setup, seed):
    """Every number of one run (accuracies and efficiencies as fractions), and the loss of every event."""
    f = pd.read_parquet(scores / f"{setup}_seed{seed}.parquet")
    if not np.array_equal(f["event_id"].to_numpy(), meta["event_id"].to_numpy()):
        raise RuntimeError(f"{setup}_seed{seed}: events do not match the prepared folder")
    x = f[["noise", "muon", "neutrino"]].to_numpy(dtype=float)
    pred = x.argmax(1)
    event_loss = -log_softmax(x, axis=1)[np.arange(len(y)), y]
    r = {"loss": event_loss.mean(), "accuracy": (pred == y).mean(),
         "noise accuracy": (pred[y == 0] == 0).mean(), "muon accuracy": (pred[y == 1] == 1).mean(),
         "neutrino → noise": (pred[nu] == 0).mean(), "neutrino → muon": (pred[nu] == 1).mean()}
    d = x[:, 2] - logsumexp(x[:, :2], axis=1)
    cuts = {q: np.quantile(d[~nu], 1 - q) for q in BKG_FRACTIONS}
    for name, g in groups.items():
        r[f"acc {name}"] = (pred[g] == 2).mean()
        for q, cut in cuts.items():
            r[f"eff{q} {name}"] = (d[g] > cut).mean()
    order = np.argsort(-d)
    background = np.cumsum(np.where(nu[order], 0, w[order]))
    signal = np.cumsum(np.where(nu[order], w[order], 0)) / w[nu].sum()
    n_background = np.cumsum(~nu[order])
    for h in BKG_RATES:
        i = max(np.searchsorted(background, h, side="right") - 1, 0)
        r[f"rate{h}"], r[f"n_rate{h}"] = signal[i], n_background[i]
    return r, event_loss


results, event_losses = {}, {}
for s, k in wanted:
    results[s, k], event_losses[s, k] = measure(s, k)
runs = pd.DataFrame(results).T
runs.index.names = ["setup", "seed"]
runs.to_csv(scores / "runs.csv")
base = runs.loc[args.baseline]


def row(title, metric, setup, scale=100.0, digits=2, lower=False, n=None):
    d = (runs.loc[setup, metric] - base[metric]) * scale
    better = int(((d < 0) if lower else (d > 0)).sum())
    unit = " %" if scale == 100 else ""
    count = "" if n is None else f" {int(n):,} |"
    return (f"| {title} |{count} {base[metric].mean() * scale:.{digits}f}{unit} | "
            f"{d.mean():+.{digits + 1}f} ± {d.std():.{digits + 1}f} | {better}/{len(d)} |")


text = head
for s in args.setups:
    n_seeds = len(args.seeds)
    d = runs.loc[s, "loss"] - base["loss"]
    p = 2 * student.sf(abs(d.mean() / (d.std() / np.sqrt(n_seeds))), n_seeds - 1)
    per_event = np.mean([event_losses[s, k] - event_losses[args.baseline, k] for k in args.seeds], axis=0)
    passes = bool((d < 0).all() and -d.mean() > 2 * d.std())
    text += (f"> [!{'success' if passes else 'warning'}] `{s}`: {'passes' if passes else 'does NOT pass'} the rule\n"
             f"> Rule: lower loss in every seed, and mean gain more than 2× the standard deviation over seeds.\n"
             f"> Loss change {d.mean():+.5f} ± {d.std():.5f} over seeds, better in {int((d < 0).sum())}/{n_seeds}, "
             f"paired t-test p = {p:.3f}. Uncertainty from the finite number of validation events: "
             f"± {per_event.std() / np.sqrt(len(per_event)):.5f}.\n\n"
             f"{len(y):,} validation events without 139008, of which {int(nu.sum()):,} neutrinos. Changes are `{s}` minus "
             "baseline for the same seed, mean ± standard deviation over seeds. Percentages change in points.\n\n")
    columns = "| Baseline | Change | Seeds better |\n"
    text += f"## `{s}`: overall\n\n| " + columns + "|---|---|---|---|\n"
    text += "\n".join([row("Loss", "loss", s, 1, 5, True), row("Accuracy", "accuracy", s),
                       row("Muon accuracy", "muon accuracy", s), row("Noise accuracy", "noise accuracy", s),
                       row("Neutrino called muon", "neutrino → muon", s, lower=True),
                       row("Neutrino called noise", "neutrino → noise", s, lower=True)]) + "\n\n"
    text += (f"## `{s}`: neutrino accuracy, all energies\n\nTrue neutrinos classified as neutrino. Every MC event counts "
             "equally.\n\n| | Events " + columns + "|---|---|---|---|---|\n")
    text += "\n".join(row(n, f"acc {n}", s, n=g.sum()) for n, g in groups.items()) + "\n\n"
    text += (f"## `{s}`: neutrino efficiency at fixed background\n\nNeutrinos kept when the cut lets through a fixed "
             "fraction of the MC noise + muon events.\n\n")
    for q in BKG_FRACTIONS:
        text += (f"### {100 * q:g} % of the background ({q * (~nu).sum():,.0f} events)\n\n| | Events " + columns
                 + "|---|---|---|---|---|\n"
                 + "\n".join(row(n, f"eff{q} {n}", s, n=g.sum()) for n, g in groups.items()) + "\n\n")
    text += (f"## `{s}`: weighted efficiency at a fixed background rate\n\nAll neutrinos, with event weights. Few MC events "
             "means a noisy row.\n\n| Background rate | Background MC events " + columns + "|---|---|---|---|---|\n")
    text += "\n".join(row(f"{h} Hz", f"rate{h}", s, n=base[f"n_rate{h}"].mean()) for h in BKG_RATES) + "\n\n"
text += ("## Not done automatically\n\n- [ ] Compare data and MC with the chosen model\n"
         "- [ ] Run the test set once, at the very end\n\n"
         f"Per-run numbers: `{scores / 'runs.csv'}`. Written {now:%Y-%m-%d %H:%M}.\n")
note.write_text(text)
(scores / "summary.txt").write_text(text)             # same text as the note
print(text)
