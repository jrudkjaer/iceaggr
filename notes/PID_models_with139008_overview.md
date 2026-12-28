---
title: PID models with 139008 – overview
created: 2026-12-16
tags: [icecube, pid, iceaggr, predictions]
---

# PID models with 139008 – overview

Four PID models (small/large × level 2/level 3), all trained with MuonGun **139008** included. All paths are relative to `/groups/icecube/julie/`. Predictions are in `iceaggr/predictions/`, and the number at the end of each filename is the Slurm job ID (log: `iceaggr/logs_julie/pid_infer_*_<jobid>.err`).

## Summary

| Model | Val acc | MC test events | MC test acc | Data events | Data set |
|---|---|---|---|---|---|
| Small · L2 | 0.972 | 69,923 | 0.975 | 4,074,755 | `burnsample_10pct` |
| Small · L3 | 0.974 | 72,273 | 0.974 | 1,478,900 | `burnsample_100pct_level3` |
| Large · L2 | 0.982 | 694,210 | 0.984 | 4,074,755 | `burnsample_10pct` |
| Large · L3 | 0.984 | 603,781 | 0.984 | 1,478,900 | `burnsample_100pct_level3` |

---

## Small · level 2

- **Checkpoint:** `iceaggr/checkpoints/pid-prepared-small-splitinice-with139008/best.pt` (epoch 5, val acc 0.972)
- **MC predictions:** `iceaggr/predictions/pid_predictions_test_small_level2train_level2data_with139008_1394241.parquet`
- **Data predictions:** `iceaggr/predictions/pid_predictions_data_small_level2train_level2data_with139008_1394846.parquet`
- **Prepared MC:** `oscNext_prepared/20261215-113930_job1392949_small_Split_level2_with139008`
- **Prepared data:** `oscNext_prepared/burnsample_10pct` (run list `oscNext_prepared/run_lists/data_runs_10pct.csv`, 728 runs)

## Small · level 3

- **Checkpoint:** `iceaggr/checkpoints/pid-prepared-small-splitinice-with139008-level3/best.pt` (epoch 5, val acc 0.974)
- **MC predictions:** `iceaggr/predictions/pid_predictions_test_small_level3train_level3data_with139008_1398236.parquet`
- **Data predictions:** `iceaggr/predictions/pid_predictions_data_small_level3train_level3data_with139008_1398785.parquet`
- **Prepared MC:** `oscNext_prepared/20261215-120403_job1393495_small_Split_level3_with139008`
- **Prepared data:** `oscNext_prepared/burnsample_100pct_level3` (run list `oscNext_prepared/run_lists/data_runs_100pct.csv`, 7,279 runs)

## Large · level 2

- **Checkpoint:** `iceaggr/checkpoints/pid-prepared-large-splitinice-with139008/best.pt` (epoch 5, val acc 0.982)
- **MC predictions:** `iceaggr/predictions/pid_predictions_test_large_level2train_level2data_with139008_1422171.parquet`
- **Data predictions:** `iceaggr/predictions/pid_predictions_data_large_level2train_level2data_with139008_1422161.parquet`
- **Prepared MC:** `oscNext_prepared/20261215-115448_job1393434_large_Split_level2_with139008`
- **Prepared data:** `oscNext_prepared/burnsample_10pct` (run list `oscNext_prepared/run_lists/data_runs_10pct.csv`, 728 runs)

## Large · level 3

- **Checkpoint:** `iceaggr/checkpoints/pid-prepared-large-splitinice-with139008-level3/best.pt` (epoch 5, val acc 0.984)
- **MC predictions:** `iceaggr/predictions/pid_predictions_test_large_level3train_level3data_with139008_1422226.parquet`
- **Data predictions:** `iceaggr/predictions/pid_predictions_data_large_level3train_level3data_with139008_1422343.parquet`
- **Prepared MC:** `oscNext_prepared/20261215-115719_job1393459_large_Split_level3_with139008`
- **Prepared data:** `oscNext_prepared/burnsample_100pct_level3` (run list `oscNext_prepared/run_lists/data_runs_100pct.csv`, 7,279 runs)

---

## Original (raw) sources

**MC:** `oscNext_level3_v0200_pass2_data/`
- `genie/121122`, `genie/121291`, `genie/141154`, `genie/141292`, `genie/161232`, `genie/161293`
- `muongun/130000`, `muongun/139008`
- `noise/888003`
- Pulses: `SplitInIcePulses`, seed 42, split 0.8/0.1/0.1
- 139008 is split 0.9/0.1/0 → **only in train/val, never in the MC test predictions**
- Level-3 sets built with `--require-l3` (removes almost all noise events)
- Small: 100k noise, 300k 130000, 100k 139008, 80k/20k per GENIE set · Large: ×10

**Data:** `data/niels_2026/ic86_2011_2022_burnsample/`, filtered with the run lists above.

---

> [!warning] Level 2 and level 3 data predictions are on different runs
> Level-2 models ran on the **10 %** burnsample (728 runs), level-3 models on the **100 %** burnsample (7,279 runs). `oscNext_prepared/burnsample_10pct_level3` (147,343 events) exists but none of these models were run on it. For an L2 vs L3 comparison on the same runs, use that set or make a 100 % level-2 sample.

> [!note] How this was reconstructed
> The prediction files store no dataset metadata. The checkpoint and MC `prepared_dir` come from each checkpoint's `config.yaml` and the inference logs. The real-data set is inferred from event counts, which match `settings.json` exactly (4,074,755 and 1,478,900). MC test counts match the prepared sets' `summary.txt` exactly.

> [!note] Renamed files
> Jobs 1394241 and 1422171 were written under different names than the current ones (see their logs), so they were renamed afterwards. The job ID still links each file to its log.
