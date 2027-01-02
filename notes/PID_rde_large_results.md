---
title: PID rde on the large set – results
created: 2026-12-29
tags: [icecube, pid, iceaggr, ablation]
---

# PID rde on the large set – results

Automatic output of `iceaggr/scripts/pid_rde_large/summarize.py`. Background: [[PID_extra_variables_ablation]].

> [!warning] `rde`: does NOT pass the rule
> Rule: lower loss in every seed, and mean gain more than 2× the standard deviation over seeds.
> Loss change -0.00050 ± 0.00032 over seeds, better in 3/3, paired t-test p = 0.114. Uncertainty from the finite number of validation events: ± 0.00008.

695,662 validation events without 139008, of which 294,176 neutrinos. Changes are `rde` minus baseline for the same seed, mean ± standard deviation over seeds. Percentages change in points.

## `rde`: overall

| | Baseline | Change | Seeds better |
|---|---|---|---|
| Loss | 0.04953 | -0.000500 ± 0.000321 | 3/3 |
| Accuracy | 98.38 % | +0.022 ± 0.016 | 3/3 |
| Muon accuracy | 98.94 % | +0.010 ± 0.024 | 2/3 |
| Noise accuracy | 98.26 % | +0.017 ± 0.015 | 2/3 |
| Neutrino called muon | 1.32 % | -0.038 ± 0.007 | 3/3 |
| Neutrino called noise | 0.84 % | +0.002 ± 0.006 | 1/3 |

## `rde`: neutrino accuracy, all energies

True neutrinos classified as neutrino. Every MC event counts equally.

| | Events | Baseline | Change | Seeds better |
|---|---|---|---|---|
| all neutrinos | 294,176 | 97.84 % | +0.036 ± 0.012 | 3/3 |
| νe | 94,163 | 98.58 % | +0.028 ± 0.024 | 3/3 |
| νμ | 99,784 | 96.53 % | +0.049 ± 0.022 | 3/3 |
| ντ | 100,229 | 98.46 % | +0.030 ± 0.030 | 2/3 |
| 0–5 GeV | 27,447 | 95.86 % | -0.006 ± 0.032 | 1/3 |
| 5–10 GeV | 32,051 | 98.24 % | -0.009 ± 0.027 | 1/3 |
| 10–30 GeV | 73,148 | 98.65 % | +0.011 ± 0.046 | 2/3 |
| 30–100 GeV | 80,372 | 97.93 % | +0.036 ± 0.033 | 3/3 |
| 100–300 GeV | 46,808 | 96.90 % | +0.129 ± 0.010 | 3/3 |
| 300–1000 GeV | 24,619 | 98.12 % | +0.035 ± 0.047 | 2/3 |
| above 1000 GeV | 9,731 | 99.27 % | +0.038 ± 0.021 | 3/3 |

## `rde`: neutrino efficiency at fixed background

Neutrinos kept when the cut lets through a fixed fraction of the MC noise + muon events.

### 1 % of the background (4,015 events)

| | Events | Baseline | Change | Seeds better |
|---|---|---|---|---|
| all neutrinos | 294,176 | 97.65 % | +0.046 ± 0.044 | 3/3 |
| νe | 94,163 | 98.42 % | +0.028 ± 0.054 | 2/3 |
| νμ | 99,784 | 96.27 % | +0.064 ± 0.034 | 3/3 |
| ντ | 100,229 | 98.30 % | +0.044 ± 0.050 | 3/3 |
| 0–5 GeV | 27,447 | 95.54 % | +0.011 ± 0.061 | 1/3 |
| 5–10 GeV | 32,051 | 98.05 % | +0.011 ± 0.046 | 2/3 |
| 10–30 GeV | 73,148 | 98.47 % | +0.024 ± 0.060 | 2/3 |
| 30–100 GeV | 80,372 | 97.72 % | +0.049 ± 0.071 | 3/3 |
| 100–300 GeV | 46,808 | 96.69 % | +0.118 ± 0.020 | 3/3 |
| 300–1000 GeV | 24,619 | 97.99 % | +0.041 ± 0.032 | 3/3 |
| above 1000 GeV | 9,731 | 99.23 % | +0.051 ± 0.027 | 3/3 |

### 0.3 % of the background (1,204 events)

| | Events | Baseline | Change | Seeds better |
|---|---|---|---|---|
| all neutrinos | 294,176 | 94.10 % | +0.113 ± 0.114 | 2/3 |
| νe | 94,163 | 95.28 % | +0.114 ± 0.084 | 3/3 |
| νμ | 99,784 | 91.89 % | +0.116 ± 0.120 | 2/3 |
| ντ | 100,229 | 95.19 % | +0.108 ± 0.146 | 2/3 |
| 0–5 GeV | 27,447 | 91.54 % | -0.012 ± 0.078 | 2/3 |
| 5–10 GeV | 32,051 | 95.33 % | -0.005 ± 0.083 | 1/3 |
| 10–30 GeV | 73,148 | 95.53 % | +0.108 ± 0.076 | 3/3 |
| 30–100 GeV | 80,372 | 92.95 % | +0.197 ± 0.207 | 2/3 |
| 100–300 GeV | 46,808 | 92.55 % | +0.168 ± 0.229 | 2/3 |
| 300–1000 GeV | 24,619 | 96.05 % | +0.058 ± 0.162 | 2/3 |
| above 1000 GeV | 9,731 | 98.43 % | +0.065 ± 0.122 | 1/3 |

### 0.1 % of the background (401 events)

| | Events | Baseline | Change | Seeds better |
|---|---|---|---|---|
| all neutrinos | 294,176 | 88.45 % | +0.637 ± 0.432 | 3/3 |
| νe | 94,163 | 89.94 % | +0.613 ± 0.438 | 3/3 |
| νμ | 99,784 | 85.69 % | +0.714 ± 0.458 | 3/3 |
| ντ | 100,229 | 89.81 % | +0.584 ± 0.400 | 3/3 |
| 0–5 GeV | 27,447 | 86.56 % | +0.497 ± 0.426 | 3/3 |
| 5–10 GeV | 32,051 | 91.39 % | +0.337 ± 0.333 | 3/3 |
| 10–30 GeV | 73,148 | 90.20 % | +0.537 ± 0.334 | 3/3 |
| 30–100 GeV | 80,372 | 84.79 % | +0.960 ± 0.468 | 3/3 |
| 100–300 GeV | 46,808 | 86.60 % | +0.788 ± 0.701 | 3/3 |
| 300–1000 GeV | 24,619 | 93.45 % | +0.325 ± 0.432 | 2/3 |
| above 1000 GeV | 9,731 | 97.53 % | +0.178 ± 0.077 | 3/3 |

### 0.03 % of the background (120 events)

| | Events | Baseline | Change | Seeds better |
|---|---|---|---|---|
| all neutrinos | 294,176 | 81.51 % | -0.144 ± 0.363 | 1/3 |
| νe | 94,163 | 83.15 % | -0.171 ± 0.349 | 1/3 |
| νμ | 99,784 | 78.53 % | -0.104 ± 0.389 | 1/3 |
| ντ | 100,229 | 82.93 % | -0.159 ± 0.356 | 1/3 |
| 0–5 GeV | 27,447 | 79.92 % | +0.244 ± 0.345 | 2/3 |
| 5–10 GeV | 32,051 | 86.33 % | -0.257 ± 0.390 | 1/3 |
| 10–30 GeV | 73,148 | 83.24 % | -0.534 ± 0.063 | 0/3 |
| 30–100 GeV | 80,372 | 75.28 % | -0.116 ± 0.401 | 1/3 |
| 100–300 GeV | 46,808 | 79.51 % | +0.102 ± 0.881 | 1/3 |
| 300–1000 GeV | 24,619 | 90.24 % | +0.065 ± 0.398 | 1/3 |
| above 1000 GeV | 9,731 | 96.15 % | +0.116 ± 0.072 | 3/3 |

## `rde`: weighted efficiency at a fixed background rate

All neutrinos, with event weights. Few MC events means a noisy row.

| Background rate | Background MC events | Baseline | Change | Seeds better |
|---|---|---|---|---|
| 0.003 Hz | 184 | 81.86 % | -1.340 ± 1.043 | 0/3 |
| 0.01 Hz | 497 | 87.56 % | +0.557 ± 0.155 | 3/3 |
| 0.03 Hz | 1,430 | 93.32 % | +0.105 ± 0.305 | 2/3 |
| 0.1 Hz | 3,826 | 96.64 % | +0.034 ± 0.017 | 3/3 |

## Not done automatically

- [ ] Compare data and MC with the chosen model
- [ ] Run the test set once, at the very end

Per-run numbers: `predictions/pid_rde_large/runs.csv`. Written 2026-12-29 19:19.
