"""
afm_analyze_attention.py — Standalone attention analysis for the Hybrid
Music AFM.

Loads a checkpoint, reconstructs the exact experiment's field set from
configs.py, runs a forward pass over all positive interactions, averages
attention per user, and writes user_feature_scores.csv.

The output columns adapt to whichever fields were used in the experiment:

  user_id, n_interactions,
  <field_1>_score, <field_2>_score, ...,
  dominant_content_feature

'dominant_content_feature' is the argmax over CONTINUOUS fields only.
If the experiment has no continuous fields, that column is omitted.
has_lyrics (if present) is reported as its own score column but excluded
from the dominant-feature argmax, because it answers a different question
(instrumental vs. lyrical preference) than the content-dimension question.
"""

import os
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch

from afm_data  import load_and_preprocess
from afm_model import HybridAFM
from configs   import (
    get_experiment, ContinuousFieldSpec, CategoricalFieldSpec
)


# ===========================================================================
# CONFIG
# ===========================================================================

BASE       = Path(os.environ.get("AFM_BASE", Path(__file__).resolve().parent))
DATA_DIR   = BASE / "data"
OUTPUT_DIR = BASE / "output"

DEFAULTS = dict(
    checkpoint       = str(OUTPUT_DIR / "checkpoints" / "best_model.pt"),
    history_path     = str(DATA_DIR / "userid_trackid_count.tsv"),
    output_dir       = str(OUTPUT_DIR / "results"),
    min_interactions = 100,
    batch_size       = 2048,
)


# ===========================================================================
# Helpers
# ===========================================================================

def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[analyze] GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[analyze] Device: {device}")
    return device


def load_checkpoint(path: str, device: torch.device):
    """
    Load checkpoint and resolve its experiment name → field_specs.
    Returns (model, cfg, field_specs, experiment_name).
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg  = ckpt["cfg"]

    experiment_name = ckpt.get("experiment")
    if experiment_name is None:
        raise ValueError(
            "Checkpoint has no 'experiment' key — was it trained with the "
            "refactored afm_train.py? Re-train, or pass --experiment manually."
        )
    field_specs = get_experiment(experiment_name)
    print(f"[analyze] Experiment: {experiment_name}")
    print(f"[analyze] Fields ({len(field_specs)}): "
          f"{[s.name for s in field_specs]}")

    model = HybridAFM(
        field_dims       = ckpt["field_dims"],
        field_specs      = field_specs,
        embed_dim        = cfg["embed_dim"],
        attn_size        = cfg["attn_size"],
        dropouts          = (cfg["attn_dropout"], cfg["output_dropout"]),
        projector_hidden  = cfg["projector_hidden"],
        use_collaborative = cfg.get("use_collaborative", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[analyze] Loaded epoch {ckpt['epoch']} checkpoint "
          f"(val AUC = {ckpt['val_auc']:.5f})")
    print(f"[analyze] Pair names: {ckpt.get('pair_names')}")
    return model, cfg, field_specs, experiment_name


# ===========================================================================
# Memory-efficient attention collection
# ===========================================================================

def collect_attention_efficient(
    model: HybridAFM,
    cat_interactions: np.ndarray,   # (N, 2 + n_cat_fields)
    cont_matrices:    dict,         # name → (n_songs, dim)
    cont_field_order: list,         # order of continuous fields in cont_x
    batch_size:       int,
    device:           torch.device,
) -> np.ndarray:
    import psutil
    import time

    n_interactions = len(cat_interactions)
    if cont_field_order:
        max_dim = max(cont_matrices[f].shape[1] for f in cont_field_order)
        n_cont  = len(cont_field_order)
    else:
        max_dim = 1
        n_cont  = 0

    # Honour the requested batch size. Earlier versions capped this at 512
    # defensively, but with the per-row attention output being tiny (~5
    # floats), there's no reason to. Larger batches → much faster runs.
    effective_batch_size = batch_size
    print(f"[analyze] Using batch size: {effective_batch_size}")

    all_attn = []
    t0       = time.time()

    # Progress reporting: print at evenly-spaced milestones (every ~5%)
    # rather than relying on modulo arithmetic over batch indices.
    print_every_n = max(1, n_interactions // 20)
    next_print_at = print_every_n

    # Memory check: print less often, only when we cross another
    # report-multiple — this is a sanity diagnostic, not the progress signal.
    mem_check_at  = print_every_n * 4

    processed = 0
    for start_idx in range(0, n_interactions, effective_batch_size):
        end_idx           = min(start_idx + effective_batch_size, n_interactions)
        batch_cat         = cat_interactions[start_idx:end_idx]
        batch_size_actual = len(batch_cat)

        # cont_x for just this batch
        if n_cont > 0:
            batch_cont   = np.zeros((batch_size_actual, n_cont, max_dim),
                                    dtype=np.float32)
            song_indices = batch_cat[:, 1]
            for i, field in enumerate(cont_field_order):
                mat = cont_matrices[field]
                batch_cont[:, i, :mat.shape[1]] = mat[song_indices]
        else:
            batch_cont = np.zeros((batch_size_actual, 0, 1), dtype=np.float32)

        cat_t  = torch.tensor(batch_cat,  dtype=torch.long).to(device)
        cont_t = torch.tensor(batch_cont, dtype=torch.float32).to(device)

        with torch.no_grad():
            attn = model.get_attention_weights(cat_t, cont_t)
            all_attn.append(attn.cpu().numpy())

        del cat_t, cont_t, batch_cont
        if device.type == "cuda":
            torch.cuda.empty_cache()
        # Don't gc.collect() every batch — it's expensive and unnecessary
        # when memory pressure is low.

        processed = end_idx

        if processed >= next_print_at or processed == n_interactions:
            elapsed = time.time() - t0
            pct     = 100 * processed / n_interactions
            rate    = processed / max(elapsed, 1e-6)
            eta     = (n_interactions - processed) / max(rate, 1e-6)
            mem_str = ""
            if processed >= mem_check_at:
                mem      = psutil.virtual_memory()
                mem_str  = (f"  mem {mem.used / (1024**3):.0f}/"
                            f"{mem.total / (1024**3):.0f}GB")
            print(f"[analyze] {processed:>12,} / {n_interactions:,}  "
                  f"({pct:5.1f}%)   {rate:>10,.0f} it/s   "
                  f"ETA {eta:>5.0f}s{mem_str}")
            next_print_at += print_every_n

    return np.concatenate(all_attn, axis=0)


# ===========================================================================
# Per-user feature scores
# ===========================================================================

def compute_feature_scores(
    user_indices:            np.ndarray,
    attn_matrix:             np.ndarray,
    field_specs:             list,
    encoders:                dict,
    user_interaction_counts: pd.Series,
    min_interactions:        int,
) -> pd.DataFrame:
    """Adapts output columns to the experiment's actual field set."""

    pair_names = [f"(user, {s.name})" for s in field_specs]

    attn_df             = pd.DataFrame(attn_matrix, columns=pair_names)
    attn_df["user_idx"] = user_indices
    profiles            = attn_df.groupby("user_idx")[pair_names].mean().reset_index()

    profiles["user_id"] = encoders["user"].inverse_transform(
        profiles["user_idx"].astype(int)
    )
    profiles["n_interactions"] = (
        profiles["user_id"].map(user_interaction_counts).fillna(0).astype(int)
    )

    before   = len(profiles)
    profiles = profiles[profiles["n_interactions"] >= min_interactions].copy()
    print(f"[analyze] {len(profiles):,} / {before:,} users kept "
          f"(>= {min_interactions} interactions)")

    # Rename (user, X) → X_score
    score_cols_all = []
    content_score_cols = []   # continuous-only, for dominant-feature argmax
    for spec in field_specs:
        pair_col  = f"(user, {spec.name})"
        score_col = f"{spec.name}_score"
        profiles[score_col] = profiles[pair_col]
        score_cols_all.append(score_col)
        if isinstance(spec, ContinuousFieldSpec):
            content_score_cols.append(score_col)

    out_cols = ["user_id", "n_interactions"] + score_cols_all

    if content_score_cols:
        profiles["dominant_content_feature"] = (
            profiles[content_score_cols]
            .idxmax(axis=1)
            .str.replace("_score", "", regex=False)
        )
        out_cols.append("dominant_content_feature")

    return profiles[out_cols].sort_values("user_id").reset_index(drop=True)


# ===========================================================================
# Main
# ===========================================================================

def analyze(args):
    device = get_device()
    model, ckpt_cfg, field_specs, experiment_name = load_checkpoint(
        args.checkpoint, device
    )

    print("\n[analyze] Loading data...")
    # Use the SAME filtering the model was trained with, otherwise we'd
    # run analysis over a different set of interactions/users.
    min_count             = ckpt_cfg.get("min_count", 2)
    min_user_interactions = ckpt_cfg.get("min_user_interactions", 0)
    print(f"[analyze] Using min_count={min_count}, "
          f"min_user_interactions={min_user_interactions} (from checkpoint)")

    (train_df, _val_df, _test_df,
     _field_dims, cont_matrices, _cat_per_song,
     encoders, spec_order) = load_and_preprocess(
        history_path          = args.history_path,
        field_specs           = field_specs,
        val_ratio             = 0.0,
        test_ratio            = 0.0,
        random_seed           = ckpt_cfg["random_seed"],
        min_count             = min_count,
        min_user_interactions = min_user_interactions,
    )

    # Report sizes
    total_size = 0.0
    for name, matrix in cont_matrices.items():
        size_gb = matrix.nbytes / (1024**3)
        print(f"[analyze] {name}: {matrix.shape} = {size_gb:.2f} GB")
        total_size += size_gb
    print(f"[analyze] Total continuous matrices: {total_size:.2f} GB")

    # Per-user interaction counts — derived directly from the filtered
    # dataframe so they exactly match what the model was trained on
    # (same min_count AND min_user_interactions filtering).
    print("[analyze] Counting per-user interaction totals...")
    user_idx_counts = train_df.groupby('user_idx').size()
    user_ids        = encoders['user'].inverse_transform(user_idx_counts.index.astype(int))
    user_interaction_counts = pd.Series(
        user_idx_counts.values, index=user_ids
    )

    # Build categorical interaction array (columns match dataset convention:
    # user_idx, song_idx, then one column per CategoricalFieldSpec in order).
    cat_names = [s.name for s in spec_order
                 if isinstance(s, CategoricalFieldSpec)]
    cat_cols  = ['user_idx', 'song_idx'] + [f'{n}_idx' for n in cat_names]
    cat_arr   = train_df[cat_cols].values.astype(np.int64)

    # Optional per-user subsample. The per-user MEAN attention vector
    # converges quickly with sample size — going from 100 → 1000
    # interactions per user roughly halves the noise on the mean, which
    # for the dominant-feature classification is far below other sources
    # of variance. Subsampling here lets us run analysis 10x+ faster on
    # large datasets without changing the conclusions.
    if args.max_per_user > 0:
        n_before = len(cat_arr)
        rng      = np.random.default_rng(ckpt_cfg["random_seed"])
        # Build a permutation that lets us cap each user's rows to
        # max_per_user without a slow Python loop.
        user_col   = cat_arr[:, 0]
        order      = np.argsort(user_col, kind='stable')
        sorted_cat = cat_arr[order]
        sorted_u   = sorted_cat[:, 0]
        # Boundaries between consecutive users in the sorted array
        change     = np.empty(len(sorted_u), dtype=bool)
        change[0]  = True
        change[1:] = sorted_u[1:] != sorted_u[:-1]
        starts     = np.flatnonzero(change)
        ends       = np.append(starts[1:], len(sorted_u))

        keep_mask = np.zeros(len(sorted_u), dtype=bool)
        for s, e in zip(starts, ends):
            n = e - s
            if n <= args.max_per_user:
                keep_mask[s:e] = True
            else:
                pick = rng.choice(n, size=args.max_per_user, replace=False)
                keep_mask[s + pick] = True

        cat_arr = sorted_cat[keep_mask]
        print(f"[analyze] Subsampled to <= {args.max_per_user} interactions "
              f"per user: {len(cat_arr):,} / {n_before:,} rows "
              f"({100 * len(cat_arr) / n_before:.1f}%)")

    cont_field_order = [s.name for s in spec_order
                        if isinstance(s, ContinuousFieldSpec)]

    print(f"[analyze] {len(train_df):,} positive interactions to process")
    print(f"[analyze] Categorical array: {cat_arr.shape} = "
          f"{cat_arr.nbytes / (1024**2):.1f} MB")

    print("\n[analyze] Collecting attention weights...")
    attn_matrix = collect_attention_efficient(
        model            = model,
        cat_interactions = cat_arr,
        cont_matrices    = cont_matrices,
        cont_field_order = cont_field_order,
        batch_size       = args.batch_size,
        device           = device,
    )

    print("\n[analyze] Computing per-user feature scores...")
    feature_scores = compute_feature_scores(
        user_indices            = cat_arr[:, 0],
        attn_matrix             = attn_matrix,
        field_specs             = spec_order,
        encoders                = encoders,
        user_interaction_counts = user_interaction_counts,
        min_interactions        = args.min_interactions,
    )

    out_dir  = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Per-experiment filename so comparisons don't overwrite each other
    out_path = out_dir / f"user_feature_scores_{experiment_name}.csv"
    feature_scores.to_csv(out_path, index=False)
    print(f"\n[analyze] {len(feature_scores):,} user profiles → {out_path}")

    # Summary
    if "dominant_content_feature" in feature_scores.columns:
        print("\n[analyze] Dominant content feature breakdown:")
        for feat, count in feature_scores["dominant_content_feature"].value_counts().items():
            pct = 100 * count / len(feature_scores)
            print(f"  {feat:<15} {count:>7,} users  ({pct:.1f}%)")

    score_cols = [c for c in feature_scores.columns if c.endswith("_score")]
    print("\n[analyze] Mean attention scores across users:")
    for col in score_cols:
        print(f"  {col:<25} {feature_scores[col].mean():.4f}")

    print("\n[analyze] Sample rows:")
    print(feature_scores.head(10).to_string(index=False))


# ===========================================================================
# Argparse
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint",       default=DEFAULTS["checkpoint"])
    p.add_argument("--history_path",     default=DEFAULTS["history_path"])
    p.add_argument("--output_dir",       default=DEFAULTS["output_dir"])
    p.add_argument("--min_interactions", type=int, default=DEFAULTS["min_interactions"])
    p.add_argument("--batch_size",       type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--max_per_user",     type=int, default=200,
                   help="Cap per-user interactions used for attention "
                        "averaging. The per-user mean attention vector "
                        "converges quickly so 100-200 is usually plenty. "
                        "0 disables subsampling (slow on large datasets).")
    return p.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
