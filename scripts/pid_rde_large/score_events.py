"""Save the three class logits of every validation event WITHOUT muongun 139008 (the test set is never read).

    python scripts/pid_rde_large/score_events.py --checkpoint checkpoints/<run>/best.pt --output <file>.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pid_ablation"))
from evaluate import load_events, run_model  # noqa: E402
from train_pid import create_dataloader, create_model, extra_columns_of  # noqa: E402

from iceaggr.data import GeometryLoader  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--max-events", type=int, default=None, help="only for a quick test")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
config = ckpt["config"]
ds, meta = load_events(config["data"]["prepared_dir"], extra_columns_of(config), args.max_events)
model = create_model(config, device)
model.load_state_dict(ckpt["model"])
model.eval()
loader = create_dataloader(ds, GeometryLoader(config["data"]["geometry_path"]), config, shuffle=False)
use_amp = bool(config["training"].get("use_amp", False)) and device == "cuda"
logits, _, ids = run_model(model, loader, device, use_amp)
if not np.array_equal(ids, meta["event_id"].to_numpy()):
    raise RuntimeError("events came back in a different order")
out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_suffix(".tmp")
pd.DataFrame({"event_id": ids, **{n: logits[:, i].numpy() for i, n in enumerate(("noise", "muon", "neutrino"))}}
             ).to_parquet(tmp, index=False)
tmp.rename(out)                                       # a half-written file never looks finished
print(f"wrote {len(ids):,} events to {out}")
