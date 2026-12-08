import argparse, glob
import numpy as np, pandas as pd, pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--truth-glob", required=True)   # e.g. ".../ic86_2011_2022_burnsample/**/truth/*.parquet"
ap.add_argument("--livetime", required=True)     # burnsample_subrun_livetimes.parquet
ap.add_argument("--fraction", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--runs", nargs="*", type=int, default=None)  # explicit runs, overrides --fraction
ap.add_argument("--out", required=True)          # runs csv
args = ap.parse_args()

lt = pd.read_parquet(args.livetime).groupby("run")["livetime_s"].sum()
lt.index = lt.index.astype("int64")

parts = []
for f in sorted(glob.glob(args.truth_glob, recursive=True)):
    parts.append(pq.read_table(f, columns=["RunID"]).column("RunID").to_pandas().value_counts())
counts = pd.concat(parts).groupby(level=0).sum()
counts.index = counts.index.astype("int64")

# inner join: drops truth-only runs (no livetime) and livetime-only runs (no events)
runs = pd.DataFrame({"n_events": counts}).join(lt.rename("livetime_s"), how="inner")
runs.index.name = "run"

if args.runs:
    sel = runs.loc[args.runs]
else:
    rng = np.random.default_rng(args.seed)
    n = max(1, round(args.fraction * len(runs)))
    sel = runs.loc[np.sort(rng.choice(runs.index.values, n, replace=False))]

T = sel["livetime_s"].sum()
sel = sel.assign(weight=1.0 / T)
sel.to_csv(args.out)
print(f"runs kept: {len(sel)} of {len(runs)} matched")
print(f"events: {sel.n_events.sum():,}   T = {T:,.1f} s   rate = {sel.n_events.sum()/T:.2f} Hz   weight = {1/T:.3e}")