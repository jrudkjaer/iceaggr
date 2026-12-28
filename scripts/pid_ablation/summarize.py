"""Collect the ablation results: every setup minus A_none for the SAME seed.

    python scripts/pid_ablation/summarize.py [--dir predictions/pid_ablation]
Writes <dir>/summary.txt and <dir>/runs.csv. All numbers: validation events without muongun 139008.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

LOWER_IS_BETTER = ["loss", "muon_rate_eff80", "muon_rate_eff90", "noise_rate_eff80", "noise_rate_eff90"]
METRICS = ["loss", "accuracy"] + LOWER_IS_BETTER[1:]

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="predictions/pid_ablation")
d = Path(ap.parse_args().dir)

rows, permuted = [], []
for f in sorted(d.glob("*_seed*.json")):
    r = json.loads(f.read_text())
    setup, seed = f.stem.rsplit("_seed", 1)
    rows.append({"setup": setup, "seed": int(seed), **r["metrics"]})
    for name, m in r.get("permuted", {}).items():
        permuted.append({"shuffled": name, "seed": int(seed), "loss_increase": m["loss"] - r["metrics"]["loss"],
                         "accuracy_change": m["accuracy"] - r["metrics"]["accuracy"]})
if not rows:
    raise SystemExit(f"no results in {d}")
runs = pd.DataFrame(rows).set_index(["setup", "seed"]).sort_index()
runs.to_csv(d / "runs.csv")

lines = [f"{len(runs)} of 15 runs finished. Validation events without 139008.", "",
         "Mean over seeds", runs[METRICS].groupby("setup").mean().to_string(float_format="%.5g"), "",
         "Difference to A_none (same seed). 'better' = number of seeds in which the setup is better."]
if "A_none" in runs.index.get_level_values(0):
    base = runs.loc["A_none"]
    table = []
    for setup in runs.index.get_level_values(0).unique():
        if setup == "A_none":
            continue
        diff = (runs.loc[setup, METRICS] - base[METRICS]).dropna()
        for m in METRICS:
            better = (diff[m] < 0) if m in LOWER_IS_BETTER else (diff[m] > 0)
            table.append({"setup": setup, "metric": m, "mean_diff": diff[m].mean(), "sd_over_seeds": diff[m].std(),
                          "better": f"{int(better.sum())}/{len(diff)}"})
    lines.append(pd.DataFrame(table).to_string(index=False, float_format="%.3g") if table else "nothing to compare yet")
else:
    lines.append("no A_none run finished: nothing to compare with")
if permuted:
    lines += ["", "Shuffled variable, E_all models (bigger loss increase = the model uses it more)",
              pd.DataFrame(permuted).drop(columns="seed").groupby("shuffled").mean()
              .sort_values("loss_increase", ascending=False).to_string(float_format="%.4f")]
text = "\n".join(lines)
(d / "summary.txt").write_text(text + "\n")
print(text)
