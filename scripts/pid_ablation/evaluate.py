"""Evaluate one PID checkpoint on the validation events, WITHOUT muongun 139008.

139008 is used for training and for the validation during training only. Here its events are removed before the
model runs, so they are in none of the numbers.

    python scripts/pid_ablation/evaluate.py --checkpoint checkpoints/<run>/best.pt --output <file>.json [--permute]

--permute also shuffles one input variable at a time (between the pulses of a batch; rde between the DOMs) and
reports how much worse the model gets: which variables the model USES. "(same HLC)" shuffles only among pulses with
the same auxiliary value: what the variable adds beyond HLC/SLC.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_pid import create_dataloader, create_model, extra_columns_of  # noqa: E402

from iceaggr.data import GeometryLoader  # noqa: E402
from iceaggr.data.prepared_pid_dataset import PreparedPIDDataset  # noqa: E402
from iceaggr.data.pulse_columns import EXTRA_COLUMNS, STANDARD_COLUMNS  # noqa: E402
from iceaggr.models.pid_evaluation import load_prepared_summary, rescale_weights_by_dataset  # noqa: E402
from iceaggr.utils import get_logger  # noqa: E402

logger = get_logger(__name__)
EXCLUDED = 139008
EFFICIENCIES = (0.8, 0.9)


def load_events(prepared_dir, extra, max_events):
    """Validation dataset and its meta table, both without EXCLUDED."""
    ds = PreparedPIDDataset(prepared_dir, "val", num_classes=3, extra_columns=extra)
    files = sorted(Path(prepared_dir, "val_meta").glob("*.parquet"))
    meta = pd.concat([pd.read_parquet(f, columns=["event_id", "dataset", "label", "class_weight"]) for f in files],
                     ignore_index=True)
    if not np.array_equal(meta["event_id"].to_numpy(), np.asarray(ds.event_id)):
        raise RuntimeError("meta table and dataset are not in the same order")
    keep = np.flatnonzero(meta["dataset"].to_numpy() != EXCLUDED)[:max_events]
    for name in ("event_id", "batch_id", "first", "last", "label"):
        setattr(ds, name, getattr(ds, name)[keep])
    meta = meta.iloc[keep].reset_index(drop=True)
    if (meta["dataset"] == EXCLUDED).any() or len(ds) != len(meta):
        raise RuntimeError(f"removing {EXCLUDED} failed")
    return ds, meta


class PermutingCollate:
    """Shuffle some columns of pulse_features inside each batch, then call the normal collator."""

    def __init__(self, collate, columns, scopes, within_hlc=False):
        self.collate, self.columns, self.scopes, self.within_hlc = collate, columns, scopes, within_hlc

    def __call__(self, batch):
        n = [len(e["pulse_features"]) for e in batch]
        x = torch.cat([e["pulse_features"] for e in batch]).clone()
        original = x.clone()
        rng = np.random.default_rng(int(batch[0]["event_id"]) % 2**32)       # same shuffle in every run
        for col, scope in zip(self.columns, self.scopes):
            v = original[:, col].numpy()
            if scope == "dom":                                               # one value per DOM of an event
                key = np.repeat(np.arange(len(n)), n) * 100_000 + original[:, 2].numpy().astype(np.int64)
                _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
                new = rng.permutation(v[first])[inverse]
            elif self.within_hlc:
                new = v.copy()
                for a in (0, 1):
                    i = np.flatnonzero(original[:, 3].numpy() == a)
                    new[i] = v[rng.permutation(i)]
            else:
                new = rng.permutation(v)
            x[:, col] = torch.from_numpy(new)
        return self.collate([{**e, "pulse_features": p} for e, p in zip(batch, torch.split(x, n))])


@torch.no_grad()
def run_model(model, loader, device, use_amp):
    logits, targets, ids = [], [], []
    for b in loader:
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
            out = model(b["dom_vectors"].to(device), b["padding_mask"].to(device))["logits"]
        logits.append(out.float().cpu())
        targets.append(b["targets"])
        ids.append(b["event_ids"] if "event_ids" in b else b["event_id"])
    return torch.cat(logits), torch.cat(targets), torch.cat(ids).numpy()


def metrics(logits, targets, meta, summary):
    """Loss, accuracy and the background rate (class weights, Hz) left at fixed weighted neutrino efficiency."""
    y = targets.numpy()
    pred = logits.argmax(1).numpy()
    m = {"loss": F.cross_entropy(logits, targets).item(), "accuracy": float((pred == y).mean())}
    for c, name in enumerate(("noise", "muon", "neutrino")):
        m[f"acc_{name}"] = float((pred[y == c] == c).mean())
    w, _ = rescale_weights_by_dataset(meta["class_weight"].to_numpy(), meta["dataset"].to_numpy(), summary)
    if not np.isfinite(w).all():
        raise RuntimeError("non-finite class weights")
    score = (logits[:, 2] - torch.logsumexp(logits[:, :2], dim=1)).double().numpy()      # = the neutrino logit
    order = np.argsort(-score[y == 2])
    cum = np.cumsum(w[y == 2][order])
    for eff in EFFICIENCIES:
        cut = score[y == 2][order][min(np.searchsorted(cum, eff * cum[-1]), len(cum) - 1)]
        for c, name in ((0, "noise"), (1, "muon")):
            left = (y == c) & (score >= cut)
            m[f"{name}_rate_eff{int(eff * 100)}"] = float(w[left].sum())
            m[f"{name}_n_eff{int(eff * 100)}"] = int(left.sum())            # MC events behind that rate
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True, help="json file with the metrics")
    ap.add_argument("--permute", action="store_true")
    ap.add_argument("--max-events", type=int, default=None, help="only for a quick test")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    extra = extra_columns_of(config)
    prepared_dir = config["data"]["prepared_dir"]
    ds, meta = load_events(prepared_dir, extra, args.max_events)
    summary = load_prepared_summary(f"{prepared_dir}/summary.csv")
    logger.info(f"{args.checkpoint}: {len(ds):,} validation events without {EXCLUDED}, on {device}")

    model = create_model(config, device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    geometry = GeometryLoader(config["data"]["geometry_path"])
    config["data"]["num_workers"] = min(int(config["data"].get("num_workers", 0)), 4)
    use_amp = bool(config["training"].get("use_amp", False)) and device == "cuda"

    def evaluate(columns=(), within_hlc=False):
        loader = create_dataloader(ds, geometry, config, shuffle=False)
        if columns:
            names = STANDARD_COLUMNS + extra
            scopes = [EXTRA_COLUMNS[c].scope if c in EXTRA_COLUMNS else "pulse" for c in columns]
            loader.collate_fn = PermutingCollate(loader.collate_fn, [names.index(c) for c in columns], scopes, within_hlc)
        logits, targets, ids = run_model(model, loader, device, use_amp)
        if not np.array_equal(ids, meta["event_id"].to_numpy()):
            raise RuntimeError("events came back in a different order")
        return metrics(logits, targets, meta, summary)

    result = {"checkpoint": args.checkpoint, "run_name": config["run_name"], "extra_columns": list(extra),
              "seed": config["training"].get("seed"), "excluded_dataset": EXCLUDED, "n_events": len(ds),
              "metrics": evaluate()}
    if args.permute:
        tests = {c: ((c,), False) for c in ("charge", "auxiliary") + extra}       # charge, auxiliary: for scale
        tests.update({f"{c} (same HLC)": ((c,), True) for c in extra if EXTRA_COLUMNS[c].scope == "pulse"})
        if len(extra) > 1:
            tests["all extras"] = (extra, False)
        result["permuted"] = {name: evaluate(*t) for name, t in tests.items()}

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    base = result["metrics"]
    logger.info(f"loss {base['loss']:.4f} | accuracy {base['accuracy']:.4f}")
    for name, m in result.get("permuted", {}).items():
        logger.info(f"shuffled {name:18s} loss {m['loss'] - base['loss']:+.4f} | "
                    f"accuracy {100 * (m['accuracy'] - base['accuracy']):+.2f} points")
    logger.info(f"Wrote {out}")


if __name__ == "__main__":
    main()
