"""Write the configs of the rde confirmation on the LARGE level-2 set: 2 setups x 3 seeds -> configs/pid_rde_large/.

Everything except run_name, seed, prepared_dir, extra_columns and the wandb tags is copied from configs/pid_prepared_large.yaml.
    python scripts/pid_rde_large/make_configs.py
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PREPARED = "/groups/icecube/julie/oscNext_prepared_new/large_Split_level2_with139008_extracols"
SETUPS = {"baseline": [], "rde": ["rde"]}

out = ROOT / "configs" / "pid_rde_large"
out.mkdir(exist_ok=True)
for setup, extra in SETUPS.items():
    for seed in (0, 1, 2):
        c = yaml.safe_load((ROOT / "configs" / "pid_prepared_large.yaml").read_text())
        c["run_name"] = f"pid-rde-large-{setup}-seed{seed}"
        c["training"]["seed"] = seed
        c["data"]["prepared_dir"] = PREPARED
        c["data"]["extra_columns"] = extra
        c["wandb"]["tags"] = ["pid", "rde-large"]
        (out / f"{setup}_seed{seed}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
print(f"wrote 6 configs to {out}")
