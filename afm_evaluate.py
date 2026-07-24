"""
afm_evaluate.py — Compute ranking metrics on the held-out test set.

For each test-user, scores every song in the catalog (excluding songs the
user already saw in train+val), ranks, and computes HitRate, Recall, and
NDCG at K. Also reports an AUC sanity check against random negatives so
you can compare apples-to-apples with the val AUC saved in the checkpoint.

Usage:
    python afm_evaluate.py \
        --checkpoint /path/to/best_model_<experiment>.pt

Notes
-----
- Reconstructs the exact same train/val/test split the checkpoint was
  trained on, by reusing the saved random_seed and config.
- "Train-seen" songs are excluded from each user's candidate pool. This
  is the standard convention — leaving them in lets the model trivially
  recall what it already memorised.
- Test-positive masking: when a user has multiple test positives, scoring
  is done with all of them as separate target queries against the same
  candidate pool. Recall@K averages per-user.
"""

import os
import sys
import argparse
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from afm_data  import build_datasets
from afm_model import HybridAFM
from configs   import get_experiment


# ===========================================================================
# Defaults
# ===========================================================================

BASE       = Path(os.environ.get("AFM_BASE", Path(__file__).resolve().parent))
DATA_DIR   = BASE / "data"
OUTPUT_DIR = BASE / "output"

DEFAULTS = dict(
    checkpoint   = str(OUTPUT_DIR / "checkpoints" / "best_model.pt"),
    history_path = str(DATA_DIR / "userid_trackid_count.tsv"),
    output_dir   = str(OUTPUT_DIR / "results"),
    k            = 50,
    score_batch  = 4096,    # candidate-songs batch size when scoring one user
    user_batch   = 1,        # number of test users to score in parallel
                             # (1 = one user at a time; safe for memory)
    max_users    = 0,        # cap on test users for a quick run; 0 = all
)


# ===========================================================================
# Helpers
# ===========================================================================

def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[eval] GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[eval] Device: {device}")
    return device


def load_checkpoint(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg  = ckpt["cfg"]
    experiment_name = ckpt.get("experiment")
    if experiment_name is None:
        raise ValueError("Checkpoint has no 'experiment' key.")
    field_specs = get_experiment(experiment_name)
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
    print(f"[eval] Experiment:    {experiment_name}")
    print(f"[eval] Checkpoint:    epoch {ckpt['epoch']}, val AUC = {ckpt['val_auc']:.5f}")
    return model, cfg, field_specs, experiment_name, ckpt.get("epoch", "n/a")


# ===========================================================================
# Sanity AUC against random negatives (matches training-time eval)
# ===========================================================================

def compute_auc_random_negatives(
    model, test_df, cont_arr, cat_per_song_stack,
    n_songs, user_seen, neg_ratio, device, seed,
):
    """Rebuild a small 'positives + N random negatives' set the same way
    training did, and report AUC. This is the apples-to-apples
    comparison with the checkpoint's val_auc."""
    rng    = np.random.default_rng(seed)
    n_cat  = cat_per_song_stack.shape[1]
    pos    = test_df[['user_idx', 'song_idx']].values.astype(np.int64)
    n_pos  = len(pos)

    rows  = [np.column_stack([pos, cat_per_song_stack[pos[:, 1]]])]
    labels = [np.ones(n_pos, dtype=np.float32)]
    for _ in range(neg_ratio):
        neg_songs = np.empty(n_pos, dtype=np.int64)
        for i in range(n_pos):
            seen = user_seen.get(int(pos[i, 0]), set())
            attempts = 0
            while True:
                s = int(rng.integers(0, n_songs))
                attempts += 1
                if s not in seen or attempts > 50:
                    break
            neg_songs[i] = s
        neg_rows = np.column_stack([
            pos[:, 0],
            neg_songs,
            cat_per_song_stack[neg_songs],
        ]).astype(np.int64)
        rows.append(neg_rows)
        labels.append(np.zeros(n_pos, dtype=np.float32))

    samples = np.concatenate(rows,   axis=0)
    targets = np.concatenate(labels, axis=0)

    # Score in batches
    preds = []
    bs = 8192
    with torch.no_grad():
        for s in range(0, len(samples), bs):
            batch_cat  = torch.tensor(samples[s:s+bs], dtype=torch.long).to(device)
            batch_song = batch_cat[:, 1].cpu().numpy()
            batch_cont = torch.tensor(cont_arr[batch_song], dtype=torch.float32).to(device)
            preds.append(model(batch_cat, batch_cont).cpu().numpy())
    preds = np.concatenate(preds)
    return roc_auc_score(targets, preds)


# ===========================================================================
# Full-corpus ranking metrics
# ===========================================================================

def score_user_against_catalog(
    model, user_idx, cont_arr, cat_per_song_stack, n_songs,
    score_batch, device,
):
    """Score one user against every song. Returns scores array of shape (n_songs,)."""
    n_cat   = cat_per_song_stack.shape[1]
    scores  = np.empty(n_songs, dtype=np.float32)

    with torch.no_grad():
        for s in range(0, n_songs, score_batch):
            e = min(s + score_batch, n_songs)
            n = e - s

            # cat_x: [user_idx, song_idx, cat_field_1, cat_field_2, ...]
            cat_block = np.empty((n, 2 + n_cat), dtype=np.int64)
            cat_block[:, 0] = user_idx
            cat_block[:, 1] = np.arange(s, e)
            if n_cat > 0:
                cat_block[:, 2:] = cat_per_song_stack[s:e]

            cat_t  = torch.tensor(cat_block,        dtype=torch.long).to(device)
            cont_t = torch.tensor(cont_arr[s:e],    dtype=torch.float32).to(device)
            scores[s:e] = model(cat_t, cont_t).cpu().numpy()
    return scores


def compute_ranking_metrics(
    model, test_df, cont_arr, cat_per_song_stack, n_songs,
    user_seen_train_val, K, score_batch, device, max_users=0,
):
    """For each test user, score every catalog song, mask train+val seen,
    then compute HR@K, Recall@K, NDCG@K against the user's test positives.

    Returns dict with mean metrics and number of users evaluated."""
    # Group test positives by user
    user_positives = test_df.groupby('user_idx')['song_idx'].apply(set).to_dict()
    user_list      = list(user_positives.keys())
    if max_users > 0:
        user_list = user_list[:max_users]
    n_users = len(user_list)
    print(f"[eval] Scoring {n_users:,} test users against catalog of "
          f"{n_songs:,} songs each (K={K})")

    hr_sum, recall_sum, ndcg_sum = 0.0, 0.0, 0.0
    skipped = 0
    t0 = time.time()
    log_every = max(1, n_users // 20)

    # Pre-compute the IDCG denominator for each possible number of positives
    # at K — IDCG with M positives and cutoff K is sum_{i=0}^{min(M,K)-1} 1/log2(i+2)
    idcg_table = np.zeros(K + 1)
    for m in range(1, K + 1):
        idcg_table[m] = (1.0 / np.log2(np.arange(2, m + 2))).sum()

    for u_count, user_idx in enumerate(user_list):
        positives = user_positives[user_idx]                # set of song_idx
        seen      = user_seen_train_val.get(user_idx, set())

        scores = score_user_against_catalog(
            model, user_idx, cont_arr, cat_per_song_stack, n_songs,
            score_batch, device,
        )

        # Mask out songs the user has already seen in train+val by setting
        # their score to -infinity so they can never appear in top-K.
        # NB: do NOT mask test positives — those are the ground truth!
        seen_to_mask = seen - positives
        if seen_to_mask:
            scores[list(seen_to_mask)] = -np.inf

        # Songs that are nothing-to-this-user (neither positive nor seen)
        # plus the user's test positives are the candidate pool.
        n_positives = len(positives)
        if n_positives == 0:
            skipped += 1
            continue

        # Top-K by score
        if K >= n_songs:
            topk = np.argsort(-scores)
        else:
            topk = np.argpartition(-scores, K)[:K]
            topk = topk[np.argsort(-scores[topk])]

        # Hits at rank
        topk_set = set(topk.tolist())
        n_hits   = len(positives & topk_set)
        hr       = 1.0 if n_hits > 0 else 0.0
        recall   = n_hits / n_positives

        # NDCG: DCG over hits in top-K, divided by IDCG (best case for this user)
        gains = np.array([
            1.0 if int(s) in positives else 0.0
            for s in topk
        ])
        if gains.sum() > 0:
            discounts = 1.0 / np.log2(np.arange(2, K + 2))
            dcg       = (gains * discounts).sum()
            idcg      = idcg_table[min(n_positives, K)]
            ndcg      = dcg / idcg if idcg > 0 else 0.0
        else:
            ndcg = 0.0

        hr_sum     += hr
        recall_sum += recall
        ndcg_sum   += ndcg

        if (u_count + 1) % log_every == 0 or u_count == 0:
            elapsed = time.time() - t0
            rate    = (u_count + 1) / max(elapsed, 1e-6)
            eta     = (n_users - u_count - 1) / max(rate, 1e-6)
            print(f"[eval]   {u_count + 1:>6,} / {n_users:,} users   "
                  f"({rate:.1f} users/s, ETA {eta:.0f}s)   "
                  f"running HR@{K}={hr_sum / (u_count + 1):.4f}  "
                  f"Recall@{K}={recall_sum / (u_count + 1):.4f}")

    n_eval = n_users - skipped
    return {
        f"HitRate@{K}": hr_sum     / max(n_eval, 1),
        f"Recall@{K}":  recall_sum / max(n_eval, 1),
        f"NDCG@{K}":    ndcg_sum   / max(n_eval, 1),
        "n_users_evaluated": n_eval,
        "n_users_skipped":   skipped,
    }


# ===========================================================================
# Main
# ===========================================================================

def evaluate(args):
    device = get_device()
    model, ckpt_cfg, field_specs, experiment_name, ckpt_epoch = load_checkpoint(
        args.checkpoint, device,
    )

    # Reconstruct exact same split via saved seed + filtering thresholds
    print("\n[eval] Rebuilding train/val/test split from checkpoint config...")
    (train_ds, val_ds, test_ds,
     field_dims, _cont_matrices, _cat_per_song,
     _encoders, spec_order) = build_datasets(
        history_path          = args.history_path,
        field_specs           = field_specs,
        neg_ratio             = ckpt_cfg["neg_ratio"],
        val_ratio             = ckpt_cfg["val_ratio"],
        test_ratio            = ckpt_cfg["test_ratio"],
        random_seed           = ckpt_cfg["random_seed"],
        min_count             = ckpt_cfg.get("min_count", 2),
        min_user_interactions = ckpt_cfg.get("min_user_interactions", 0),
    )
    print(f"[eval] Train: {len(train_ds):,}  "
          f"Val: {len(val_ds):,}  "
          f"Test: {len(test_ds):,}")

    # Pull the per-song lookup tables straight off the dataset (same arrays
    # the model used during training).
    cont_arr           = train_ds.cont_arr
    cat_per_song_stack = train_ds.cat_per_song_stack
    n_songs            = field_dims['song']

    # Build train+val "seen" index — everything the user has interacted
    # with in non-test data. Test positives are NOT in here; they're what
    # we want to recover.
    print("[eval] Building train+val seen-song index...")
    train_positives_df = train_ds.positives  # (N, 2 + n_cat) array
    val_positives_df   = val_ds.samples[val_ds.labels == 1.0]  # only positives
    user_seen_train_val = {}
    for arr in (train_positives_df, val_positives_df):
        for u, s in arr[:, :2]:
            user_seen_train_val.setdefault(int(u), set()).add(int(s))

    # Reconstruct test_df with the columns we need
    cat_cols = ['user_idx', 'song_idx']
    test_positives_arr = test_ds.samples[test_ds.labels == 1.0]
    test_df = pd.DataFrame({
        'user_idx': test_positives_arr[:, 0],
        'song_idx': test_positives_arr[:, 1],
    })
    print(f"[eval] Test positives: {len(test_df):,} "
          f"across {test_df['user_idx'].nunique():,} users")

    # ------------------------------------------------------------------
    # 1. Sanity AUC against random negatives
    # ------------------------------------------------------------------
    print("\n[eval] Computing AUC against random negatives "
          "(matches training-time eval)...")
    full_user_seen = dict(user_seen_train_val)
    for u, s in test_positives_arr[:, :2]:
        full_user_seen.setdefault(int(u), set()).add(int(s))

    auc = compute_auc_random_negatives(
        model               = model,
        test_df             = test_df,
        cont_arr            = cont_arr,
        cat_per_song_stack  = cat_per_song_stack,
        n_songs             = n_songs,
        user_seen           = full_user_seen,
        neg_ratio           = ckpt_cfg["neg_ratio"],
        device              = device,
        seed                = ckpt_cfg["random_seed"] + 100,
    )
    print(f"[eval] Test AUC (vs. {ckpt_cfg['neg_ratio']} random negs): {auc:.5f}")
    print(f"[eval]   compare with checkpoint val_auc: see above")

    # ------------------------------------------------------------------
    # 2. Full-corpus ranking metrics
    # ------------------------------------------------------------------
    print("\n[eval] Computing full-corpus ranking metrics...")
    metrics = compute_ranking_metrics(
        model                = model,
        test_df              = test_df,
        cont_arr             = cont_arr,
        cat_per_song_stack   = cat_per_song_stack,
        n_songs              = n_songs,
        user_seen_train_val  = user_seen_train_val,
        K                    = args.k,
        score_batch          = args.score_batch,
        device               = device,
        max_users            = args.max_users,
    )

    # ------------------------------------------------------------------
    # 3. Report
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"  Test results  ({experiment_name})")
    print("=" * 60)
    print(f"  AUC (vs. {ckpt_cfg['neg_ratio']} random negs):  {auc:.5f}")
    K = args.k
    print(f"  HitRate@{K}:   {metrics[f'HitRate@{K}']:.5f}")
    print(f"  Recall@{K}:    {metrics[f'Recall@{K}']:.5f}")
    print(f"  NDCG@{K}:      {metrics[f'NDCG@{K}']:.5f}")
    print(f"  Users evaluated: {metrics['n_users_evaluated']:,}  "
          f"(skipped: {metrics['n_users_skipped']})")
    print("=" * 60)

    # Save to CSV
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"test_metrics_{experiment_name}.csv"
    pd.DataFrame([{
        "experiment":           experiment_name,
        "epoch":                ckpt_epoch,
        "auc_random_negs":      auc,
        f"HitRate@{K}":         metrics[f"HitRate@{K}"],
        f"Recall@{K}":          metrics[f"Recall@{K}"],
        f"NDCG@{K}":            metrics[f"NDCG@{K}"],
        "n_users_evaluated":    metrics["n_users_evaluated"],
        "K":                    K,
    }]).to_csv(out_path, index=False)
    print(f"\n[eval] Wrote {out_path}")


# ===========================================================================
# Argparse
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint",   default=DEFAULTS["checkpoint"])
    p.add_argument("--history_path", default=DEFAULTS["history_path"])
    p.add_argument("--output_dir",   default=DEFAULTS["output_dir"])
    p.add_argument("--k",            type=int, default=DEFAULTS["k"])
    p.add_argument("--score_batch",  type=int, default=DEFAULTS["score_batch"],
                   help="Candidate-songs batch size when scoring one user against catalog.")
    p.add_argument("--max_users",    type=int, default=DEFAULTS["max_users"],
                   help="Cap test users for a quick smoke run. 0 = all.")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
