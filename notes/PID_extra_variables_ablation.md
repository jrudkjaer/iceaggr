---
title: PID extra input variables – ablation (width, awtd, rde)
created: 2026-12-29
tags: [icecube, pid, iceaggr, ablation]
---

# PID extra input variables – ablation (width, awtd, rde)

Do three extra pulse/DOM variables improve the PID transformer? Trained 2026-12-28 on the small level-2 set. All paths are relative to `/groups/icecube/julie/`. See also [[PID_models_with139008_overview]].

> [!summary] Conclusion
> - **`rde`: small, consistent improvement** (loss −1.8 %, accuracy +0.08 points, better in 3/3 seeds). Promising, not proven.
> - **`awtd`: no clear effect.**
> - **`width`: worse** in 3/3 seeds. Drop it.
> - **All three together: slightly worse** than none.
> - For neutrinos the `rde` gain comes mainly from high energies; no gain seen below 10 GeV.

## Setup

| | |
|---|---|
| Runs | 5 setups × 3 seeds (0, 1, 2) = 15, all finished |
| Training | 5 epochs, 3.2 M parameters; only the extra variables and the seed differ |
| Data | `oscNext_prepared_new/small_Split_level2_with139008_extracols` |
| Evaluation | 69,826 validation events, **without** muongun 139008 (29,802 are neutrinos) |

| Variable | Per | Meaning |
|---|---|---|
| `width` | pulse | pulse width in ns; differs between MC and data |
| `awtd` | pulse | 1 = pulse from the ATWD digitiser (HLC hits only) |
| `rde` | DOM | relative DOM efficiency: 1.0 standard, 1.35 high-QE DeepCore DOM |

## Overall result

Change relative to the baseline without extra variables, mean ± standard deviation over the 3 seeds (compared seed by seed).

| Added variable | Loss (baseline 0.06416) | Seeds better | Accuracy in points (baseline 97.89 %) | Seeds better |
|---|---|---|---|---|
| `rde` | **−0.00115 ± 0.00053** | 3/3 | **+0.077 ± 0.034** | 3/3 |
| `awtd` | +0.00028 ± 0.00073 | 1/3 | −0.011 ± 0.051 | 2/3 |
| `width` | +0.00267 ± 0.00048 | 0/3 | −0.072 ± 0.043 | 0/3 |
| all three | +0.00131 ± 0.00078 | 0/3 | −0.014 ± 0.004 | 0/3 |

- The `rde` accuracy gain is about 54 events out of 69,826. Paired t-test: p ≈ 0.06, before accounting for having tested four setups.
- `rde` is fixed per DOM and the model already gets the DOM positions, so it adds no truly new information. It may make high-QE DOMs easier to recognise.

## Neutrinos

### Efficiency at fixed background

Share of neutrinos kept when the cut lets through a fixed fraction of the simulated noise + muon events. Every simulated event counts equally. Changes in points, seeds better in brackets.

| Background let through | Baseline | `rde` | `awtd` | `width` | all three |
|---|---|---|---|---|---|
| 1 % (~400 events) | 96.29 % | **+0.13** (3/3) | −0.05 (1/3) | −0.33 (0/3) | −0.19 (0/3) |
| 0.3 % (~120 events) | 90.51 % | +0.31 (2/3) | +0.20 (2/3) | −0.64 (0/3) | −0.29 (1/3) |
| 0.1 % (~40 events) | 83.04 % | **+0.95** (3/3) | −0.13 (2/3) | −0.85 (1/3) | −0.68 (1/3) |

At a fixed background **rate in Hz** (with event weights) `rde` is inconclusive: +1.0 points (3/3) at 0.01 Hz, −0.3 points (1/3) at 0.03 Hz.

### Neutrino accuracy

Share of true neutrinos classified as neutrino, all flavours and energies.

| | Baseline | `rde` | `awtd` | `width` | all three |
|---|---|---|---|---|---|
| All neutrinos | 97.21 % | **+0.13** (3/3) | +0.03 (2/3) | −0.07 (0/3) | 0.00 (1/3) |

### Where `rde` helps

| Neutrinos | Baseline | Change with `rde` (points) | Seeds better |
|---|---|---|---|
| νe | 98.13 % | +0.08 | 3/3 |
| νμ | 95.54 % | +0.15 | 2/3 |
| ντ | 97.98 % | +0.16 | 3/3 |
| below 10 GeV | 96.85 % | −0.02 | 2/3 |
| 10–30 GeV | 98.45 % | +0.07 | 2/3 |
| 30–100 GeV | 97.28 % | +0.14 | 3/3 |
| above 100 GeV | 96.30 % | **+0.28** | 3/3 |

- Missed neutrinos are mostly called muon (1.84 %) rather than noise (0.95 %). νμ is the hardest flavour.
- `rde` lowers neutrino → muon from 1.84 % to 1.71 % (3/3 seeds). Neutrino → noise does not change.
- An oscillation analysis relies mostly on low energies, so `rde` may bring little there.

## Which variables does the model use?

Each variable shuffled in the models trained with all three. Bigger loss increase = the model relies on it more.

| Shuffled | Loss increase | Accuracy change (points) |
|---|---|---|
| all extras | 0.4294 | −17.84 |
| `width` | 0.2994 | −13.38 |
| auxiliary (HLC/SLC) | 0.0734 | −3.07 |
| `awtd` | 0.0546 | −2.17 |
| `rde` | 0.0138 | −0.50 |
| `width`, same HLC status | 0.0109 | −0.44 |
| `awtd`, same HLC status | 0.0042 | −0.17 |
| charge | 0.0020 | −0.06 |

> [!note] Relying on a variable is not the same as gaining from it
> The model leans on `width` most, yet gets worse with it. `width` largely repeats the HLC/SLC information: shuffled only among pulses with the same HLC status, it matters about 27 times less.

## How far to trust this

> [!warning] Background rates from the small set are too noisy
> At 80 % neutrino efficiency the noise rate rests on only 4–10 MC events per run, and the muon rate on 26–40. Do not judge a variable on these. Example: `awtd` lowers the muon rate at 90 % efficiency by about 10 % in 3/3 seeds, but that is about 114 events against 116, and its noise rate is worse in 3/3.

- Only 3 seeds and many comparisons: single rows can be chance.
- The best checkpoint was chosen on (nearly) the same validation events. The test set has not been used.
- All 15 runs had their best validation loss in the last epoch, so longer training may still help.

## Next steps

Rule set beforehand: a variable *probably helps* if it is better in 3/3 seeds and its mean gain is clearly larger than the spread over seeds. Only `rde` passes (gain about 2× the spread).

- [ ] Prepare the large level-2 set with extra columns, 139008 kept out of test (submitted 2026-12-29, see `slurm/pid_rde_large/README.md`)
- [ ] Train baseline and `rde` on it, 3 seeds each (submitted 2026-12-29)
- [ ] Compare on validation without 139008, at all neutrino energies (automatic, result in [[PID_rde_large_results]])
- [ ] If `rde` holds up: compare MC and data with the chosen model
- [ ] Last: run the test set once
- [ ] If `rde` does not hold up: keep `extra_columns: []`, or try `input_mode: linear`

> [!warning] Maintenance
> The GPU nodes are reserved from 2027-01-04 20:15. Jobs must finish before then.

## Files

- **Summary and per-run numbers:** `iceaggr/predictions/pid_ablation/summary.txt`, `runs.csv`
- **Checkpoints:** `iceaggr/checkpoints/pid-ablation-<setup>-seed<n>/best.pt` (setups `A_none`, `B_width`, `C_awtd`, `D_rde`, `E_all`)
- **Configs:** `iceaggr/configs/pid_ablation/`
- **Scripts:** `iceaggr/scripts/pid_ablation/` (`make_configs.py`, `evaluate.py`, `summarize.py`)
- **Slurm jobs:** training 1925170, summary 1925171, neutrino re-scoring 1965990

> [!note] Where the neutrino numbers come from
> The flavour, energy and fixed-background numbers are not in `summary.txt`. They come from re-scoring the 15 checkpoints on 2026-12-29 (job 1965990), which reproduced the losses and accuracies in `runs.csv`. Neutrino accuracy differs in the last digit from `runs.csv` (+0.13 instead of +0.12 points for `rde`) because of rounding in the GPU calculation.
