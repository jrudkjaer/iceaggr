"""Write the configs of the extra-variable ablation: 5 setups x 3 seeds -> configs/pid_ablation/.

Everything except extra_columns, seed and run_name is copied from configs/pid_prepared_small.yaml.
    python scripts/pid_ablation/make_configs.py
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SETUPS = {"A_none": [], "B_width": ["width"], "C_awtd": ["awtd"], "D_rde": ["rde"], "E_all": ["width", "awtd", "rde"]}
SEEDS = (0, 1, 2)

out = ROOT / "configs" / "pid_ablation"
out.mkdir(exist_ok=True)
for setup, extra in SETUPS.items():
    for seed in SEEDS:
        c = yaml.safe_load((ROOT / "configs" / "pid_prepared_small.yaml").read_text())
        c["run_name"] = f"pid-ablation-{setup}-seed{seed}"
        c["training"]["seed"] = seed
        c["data"]["extra_columns"] = extra
        c["wandb"]["tags"] = ["pid", "ablation"]
        (out / f"{setup}_seed{seed}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
print(f"wrote {len(SETUPS) * len(SEEDS)} configs to {out}")
