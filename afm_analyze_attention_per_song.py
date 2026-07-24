"""
afm_analyze_attention_per_song.py

Compute song-level mean attention scores. Identical to
afm_analyze_attention.py except aggregation is per song_idx instead
of per user_idx.

For each (user, song) positive interaction, the model produces an
attention vector. We average these vectors across all users who
listened to each song and report the result as the song's "attracted
listening style".

INTERPRETATION CAVEAT
---------------------
Per-song mean attention is a property of "this song + its listener
community", not an intrinsic property of the song. A song with high
lyric_score is one whose listeners are predominantly lyric-attentive
users. Frame results accordingly.

Output: per_song_feature_scores_<experiment>.csv with columns
    song_id, n_listeners, lyric_score, audio_score, ...

Usage:
    python afm_analyze_attention_per_song.py \\
        --checkpoint  /path/to/best_model.pt \\
        --batch_size  8192
"""

import os
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch

from afm_data                 import load_and_preprocess
from afm_model                import HybridAFM
from configs                  import (
    get_experiment, ContinuousFieldSpec, CategoricalFieldSpec
)
# Reuse the helpers from the user-level analysis script
from afm_analyze_attention    import (
    get_device, load_checkpoint, collect_attention_efficient,
)


BASE       = Path(os.environ.get("AFM_BASE", Path(__file__).resolve().parent))
DATA_DIR   = BASE / "data"
OUTPUT_DIR = BASE / "output"

DEFAULTS = dict(
    checkpoint     = str(OUTPUT_DIR / "checkpoints" / "best_model.pt"),
    history_path   = str(DATA_DIR / "userid_trackid_count.tsv"),
    output_dir     = str(OUTPUT_DIR / "results"),
    min_listeners  = 10,    # drop songs with too few listeners (noisy means)
    batch_size     = 8192,
)


def compute_song_scores(
    song_indices:   np.ndarray,
    attn_matrix:    np.ndarray,
    field_specs:    list,
    encoders:       dict,
    min_listeners:  int,
) -> pd.DataFrame:
    """Group attention vectors by song_idx and compute means."""
    pair_names = [f"(user, {s.name})" for s in field_specs]

    attn_df             = pd.DataFrame(attn_matrix, columns=pair_names)
    attn_df["song_idx"] = song_indices
    profiles            = attn_df.groupby("song_idx")[pair_names].mean().reset_index()

    profiles["song_id"]     = encoders["song"].inverse_transform(
        profiles["song_idx"].astype(int)
    )
    profiles["n_listeners"] = (attn_df.groupby("song_idx").size()
                                      .reindex(profiles["song_idx"]).values)

    n_before = len(profiles)
    profiles = profiles[profiles["n_listeners"] >= min_listeners].copy()
    print(f"[analyze-song] {len(profiles):,} / {n_before:,} songs kept "
          f"(>= {min_listeners} listeners)")

    # Rename (user, X) → X_score to match user-level CSV columns
    score_cols_all     = []
    content_score_cols = []
    for spec in field_specs:
        pair_col            = f"(user, {spec.name})"
        score_col           = f"{spec.name}_score"
        profiles[score_col] = profiles[pair_col]
        score_cols_all.append(score_col)
        if isinstance(spec, ContinuousFieldSpec):
            content_score_cols.append(score_col)

    out_cols = ["song_id", "n_listeners"] + score_cols_all
    if content_score_cols:
        profiles["dominant_content_feature"] = (
            profiles[content_score_cols].idxmax(axis=1)
                                        .str.replace("_score", "", regex=False)
        )
        out_cols.append("dominant_content_feature")

    return profiles[out_cols].sort_values("song_id").reset_index(drop=True)


def main(args):
    device = get_device()
    model, ckpt_cfg, field_specs, experiment_name = load_checkpoint(
        args.checkpoint, device,
    )

    print("\n[analyze-song] Loading data...")
    min_count             = ckpt_cfg.get("min_count", 2)
    min_user_interactions = ckpt_cfg.get("min_user_interactions", 0)
    print(f"[analyze-song] Using min_count={min_count}, "
          f"min_user_interactions={min_user_interactions} (from checkpoint)")

    # We pass val/test=0 here because all positives go through analysis,
    # same as in the user-level script.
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

    cat_names = [s.name for s in spec_order
                 if isinstance(s, CategoricalFieldSpec)]
    cat_cols  = ['user_idx', 'song_idx'] + [f'{n}_idx' for n in cat_names]
    cat_arr   = train_df[cat_cols].values.astype(np.int64)

    cont_field_order = [s.name for s in spec_order
                        if isinstance(s, ContinuousFieldSpec)]

    print(f"[analyze-song] {len(train_df):,} positive interactions to process")

    print("\n[analyze-song] Collecting attention weights...")
    attn_matrix = collect_attention_efficient(
        model            = model,
        cat_interactions = cat_arr,
        cont_matrices    = cont_matrices,
        cont_field_order = cont_field_order,
        batch_size       = args.batch_size,
        device           = device,
    )

    print("\n[analyze-song] Computing per-song feature scores...")
    song_scores = compute_song_scores(
        song_indices   = cat_arr[:, 1],   # column 1 is song_idx
        attn_matrix    = attn_matrix,
        field_specs    = spec_order,
        encoders       = encoders,
        min_listeners  = args.min_listeners,
    )

    out_dir  = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"per_song_feature_scores_{experiment_name}.csv"
    song_scores.to_csv(out_path, index=False)
    print(f"\n[analyze-song] {len(song_scores):,} song profiles → {out_path}")

    if "dominant_content_feature" in song_scores.columns:
        print("\n[analyze-song] Dominant content feature breakdown:")
        for feat, n in song_scores["dominant_content_feature"].value_counts().items():
            pct = 100 * n / len(song_scores)
            print(f"  {feat:<15} {n:>7,} songs  ({pct:.1f}%)")

    score_cols = [c for c in song_scores.columns if c.endswith("_score")]
    print("\n[analyze-song] Mean of song-level scores:")
    for col in score_cols:
        print(f"  {col:<25} {song_scores[col].mean():.4f}")
    print("\n[analyze-song] (Note: this is the mean of per-song means; weight "
          "differs from per-interaction mean.)")

    print("\n[analyze-song] Sample rows:")
    print(song_scores.head(10).to_string(index=False))


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint",     default=DEFAULTS["checkpoint"])
    p.add_argument("--history_path",   default=DEFAULTS["history_path"])
    p.add_argument("--output_dir",     default=DEFAULTS["output_dir"])
    p.add_argument("--min_listeners",  type=int, default=DEFAULTS["min_listeners"],
                   help="Drop songs with fewer than this many listeners. "
                        "Per-song means with very few listeners are noisy.")
    p.add_argument("--batch_size",     type=int, default=DEFAULTS["batch_size"])
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
