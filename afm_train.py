"""
afm_train.py — Training loop for the Hybrid Music AFM.

Usage:
    python afm_train.py --experiment baseline_all
    python afm_train.py --experiment no_lyric --embed_dim 32

Experiments are defined in configs.py. The selected experiment name is
saved into the checkpoint so the analysis script can reconstruct the
exact field set later.
"""

import os
import sys
import argparse
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from afm_data  import build_datasets, make_train_loader, make_eval_loader
from afm_model import HybridAFM
from configs   import get_experiment, list_experiments


# ===========================================================================
# CONFIG  (non-experiment-specific defaults)
# ===========================================================================

BASE       = Path(os.environ.get("AFM_BASE", Path(__file__).resolve().parent))
DATA_DIR   = BASE / "data"
OUTPUT_DIR = BASE / "output"

DEFAULTS = dict(
    history_path   = str(DATA_DIR / "userid_trackid_count.tsv"),
    checkpoint_dir = str(OUTPUT_DIR / "checkpoints"),

    neg_ratio             = 4,
    val_ratio             = 0.10,
    test_ratio            = 0.10,
    random_seed           = 42,
    min_count             = 2,
    min_user_interactions = 50,

    embed_dim         = 32,
    attn_size         = 32,
    attn_dropout      = 0.0,
    output_dropout    = 0.2,
    projector_hidden  = 64,
    use_collaborative = False,

    lr           = 1e-3,
    weight_decay = 1e-6,

    batch_size = 1024,
    epochs     = 50,
    patience   = 3,
)


# ===========================================================================
# Helpers
# ===========================================================================

def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[train] GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[train] Device: {device}")
    return device


def compute_auc(model, loader, device) -> float:
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for cat_x, cont_x, y in loader:
            preds = model(cat_x.to(device), cont_x.to(device)).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(y.numpy())
    p, l = np.concatenate(all_preds), np.concatenate(all_labels)
    return 0.5 if len(np.unique(l)) < 2 else roc_auc_score(l, p)


def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss, n_batches = 0.0, 0
    for cat_x, cont_x, y in loader:
        cat_x, cont_x, y = cat_x.to(device), cont_x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(cat_x, cont_x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1
    return total_loss / max(n_batches, 1)


# ===========================================================================
# Main
# ===========================================================================

def train(cfg: dict):
    torch.manual_seed(cfg["random_seed"])
    np.random.seed(cfg["random_seed"])

    experiment_name = cfg["experiment"]
    field_specs     = get_experiment(experiment_name)
    print(f"\n[train] Experiment: {experiment_name}")
    print(f"[train] Fields ({len(field_specs)}):")
    for s in field_specs:
        extra = f"dim={s.dim}" if hasattr(s, 'dim') else (
            f"derived_from={s.derived_from}" if getattr(s, 'derived_from', None)
            else "file-backed"
        )
        print(f"  - {s.name:<14} ({s.kind:<11} {extra})")

    print("\n[train] Loading data...")
    (train_ds, val_ds, _test_ds,
     field_dims, _cont_matrices, _cat_per_song,
     _encoders, spec_order) = build_datasets(
        history_path          = cfg["history_path"],
        field_specs           = field_specs,
        neg_ratio             = cfg["neg_ratio"],
        val_ratio             = cfg["val_ratio"],
        test_ratio            = cfg["test_ratio"],
        random_seed           = cfg["random_seed"],
        min_count             = cfg["min_count"],
        min_user_interactions = cfg["min_user_interactions"],
    )

    device       = get_device()
    train_loader = make_train_loader(train_ds, cfg["batch_size"], device=device)
    val_loader   = make_eval_loader(val_ds,    cfg["batch_size"], device=device)
    print(f"[train] Train: {len(train_ds):,}  Val: {len(val_ds):,}  "
          f"Effective train batch: {cfg['batch_size'] * (1 + cfg['neg_ratio'])}")

    model = HybridAFM(
        field_dims       = field_dims,
        field_specs      = spec_order,
        embed_dim        = cfg["embed_dim"],
        attn_size        = cfg["attn_size"],
        dropouts          = (cfg["attn_dropout"], cfg["output_dropout"]),
        projector_hidden  = cfg["projector_hidden"],
        use_collaborative = cfg["use_collaborative"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] Parameters: {n_params:,}")
    print(f"[train] Pairs ({model.num_pairs()}): {model.pair_names()}\n")

    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.BCELoss()

    ckpt_dir  = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Checkpoint filename includes experiment name so multiple experiments
    # don't overwrite each other.
    best_ckpt = ckpt_dir / f"best_model_{experiment_name}.pt"

    best_val_auc  = -1.0
    patience_left = cfg["patience"]

    print(f"{'Epoch':>5}  {'Train Loss':>11}  {'Val AUC':>9}  {'Time':>7}")
    print("-" * 42)

    for epoch in range(1, cfg["epochs"] + 1):
        t0         = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_auc    = compute_auc(model, val_loader, device)
        elapsed    = time.time() - t0
        marker     = " ✓" if val_auc > best_val_auc else ""
        print(f"{epoch:>5}  {train_loss:>11.6f}  {val_auc:>9.5f}  {elapsed:>6.1f}s{marker}")

        if val_auc > best_val_auc:
            best_val_auc  = val_auc
            patience_left = cfg["patience"]
            torch.save({
                "epoch":           epoch,
                "model_state":     model.state_dict(),
                "field_dims":      field_dims,
                "experiment":      experiment_name,
                "cfg":             cfg,
                "val_auc":         val_auc,
                "pair_names":      model.pair_names(),
            }, best_ckpt)
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"\n[train] Early stopping after {epoch} epochs.")
                break

    print(f"\n[train] Best val AUC: {best_val_auc:.5f}")
    print(f"[train] Checkpoint: {best_ckpt}")
    return best_ckpt


# ===========================================================================
# Argparse
# ===========================================================================

def parse_args() -> dict:
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Train the Hybrid Music AFM on a named experiment.",
    )
    p.add_argument("--experiment", required=True,
                   help=f"Name of experiment in configs.EXPERIMENTS. "
                        f"Available: {list_experiments()}")
    p.add_argument("--history_path",   default=DEFAULTS["history_path"])
    p.add_argument("--checkpoint_dir", default=DEFAULTS["checkpoint_dir"])
    p.add_argument("--neg_ratio",         type=int,   default=DEFAULTS["neg_ratio"])
    p.add_argument("--val_ratio",         type=float, default=DEFAULTS["val_ratio"])
    p.add_argument("--test_ratio",        type=float, default=DEFAULTS["test_ratio"])
    p.add_argument("--random_seed",       type=int,   default=DEFAULTS["random_seed"])
    p.add_argument("--min_count",         type=int,   default=DEFAULTS["min_count"],
                   help="Drop (user, song) rows with play count below this. "
                        "Set to 1 to keep everything.")
    p.add_argument("--min_user_interactions", type=int,
                   default=DEFAULTS["min_user_interactions"],
                   help="Drop users with fewer than this many distinct "
                        "interactions (after min_count filtering). 0 disables.")
    p.add_argument("--embed_dim",         type=int,   default=DEFAULTS["embed_dim"])
    p.add_argument("--attn_size",         type=int,   default=DEFAULTS["attn_size"])
    p.add_argument("--attn_dropout",      type=float, default=DEFAULTS["attn_dropout"])
    p.add_argument("--output_dropout",    type=float, default=DEFAULTS["output_dropout"])
    p.add_argument("--projector_hidden",  type=int,   default=DEFAULTS["projector_hidden"])
    p.add_argument("--use_collaborative", action="store_true",
                   default=DEFAULTS["use_collaborative"],
                   help="Add an explicit (user, song) dot-product term to the "
                        "logit. Off by default so attention reflects content "
                        "only (no collaborative-filtering leakage).")
    p.add_argument("--lr",                type=float, default=DEFAULTS["lr"])
    p.add_argument("--weight_decay",      type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--batch_size",        type=int,   default=DEFAULTS["batch_size"])
    p.add_argument("--epochs",            type=int,   default=DEFAULTS["epochs"])
    p.add_argument("--patience",          type=int,   default=DEFAULTS["patience"])

    args = p.parse_args()
    cfg  = dict(DEFAULTS)
    cfg.update(vars(args))
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    print("\n=== Hybrid Music AFM — Training ===")
    for k, v in cfg.items():
        print(f"  {k:<22} = {v}")
    print()
    train(cfg)
