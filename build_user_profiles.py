"""
build_user_profiles.py

Compute per-user listening descriptors and merge them with attention
profiles, producing one CSV with one row per user containing both
*how* the user's attention is distributed (lyric/audio/popularity/...)
and *what* the user actually listens to (genres, eras, diversity).

Input
-----
  --scores_csv      user_feature_scores_<experiment>.csv  (from afm_analyze_attention.py)
  --history_tsv     userid_trackid_count.tsv
  --features_csv    song_genre_epoch_topic.csv
  --popularity_npy  popularity.npy + popularity.ids.npy   (optional)

Output
------
  user_profiles_with_attention.csv

Columns:
  user_id, n_interactions, ...attention scores from input csv...,
  total_listens,
  genre_entropy, dominant_genre, n_genres_80pct,
  era_entropy,   dominant_era,
  mean_popularity_bin, std_popularity_bin,
  genre_frac_<name>, ...,   # one column per distinct genre
  era_frac_<value>, ...     # one column per distinct era
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def shannon_entropy(p: np.ndarray) -> float:
    """Shannon entropy of a probability distribution. 0 if degenerate."""
    p = p[p > 0]
    if len(p) == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())


def n_items_covering(p: np.ndarray, threshold: float = 0.80) -> int:
    """Smallest number of categories whose cumulative fraction reaches threshold."""
    if len(p) == 0:
        return 0
    sorted_desc = np.sort(p)[::-1]
    cum         = np.cumsum(sorted_desc)
    return int(np.searchsorted(cum, threshold) + 1)


def main(args):
    # ------------------------------------------------------------------
    # 1. Load song-level features (genre, epoch)
    # ------------------------------------------------------------------
    print(f"[profiles] Loading song features from {args.features_csv}")
    feats = pd.read_csv(args.features_csv)
    feats.columns = feats.columns.str.strip()

    # Identify columns case-insensitively
    cols_lower = {c.lower(): c for c in feats.columns}
    id_col    = cols_lower.get('song_id') or cols_lower.get('id')
    genre_col = cols_lower.get('genre')
    epoch_col = cols_lower.get('epoch')
    lyrical_topic_col = cols_lower.get('topic_name')

    if id_col is None or genre_col is None:
        raise ValueError(
            f"Need song_id and genre columns in {args.features_csv}. "
            f"Got: {list(feats.columns)}"
        )

    feats = feats.rename(columns={id_col: 'song_id', genre_col: 'genre'})
    feats['song_id'] = feats['song_id'].astype(str).str.strip()
    feats['genre']   = feats['genre'].astype(str).str.strip()
    if epoch_col is not None:
        feats = feats.rename(columns={epoch_col: 'epoch'})
        feats['epoch'] = feats['epoch'].astype(str).str.strip()
    if lyrical_topic_col is not None:
        feats = feats.rename(columns={lyrical_topic_col: 'topic_name'})
        feats['topic_name'] = feats['topic_name'].astype(str).str.strip()

    keep = (['song_id', 'genre']
            + (['topic_name'] if lyrical_topic_col else [])
            + (['epoch']      if epoch_col        else []))
    feats = feats[keep].drop_duplicates('song_id')
    print(f"[profiles] {len(feats):,} songs with features. "
          f"{feats['genre'].nunique()} distinct genres, "
          f"{feats['topic_name'].nunique() if lyrical_topic_col else 'no'} distinct lyrical topics, "
          f"{feats['epoch'].nunique() if epoch_col else 'no'} distinct eras"
          )

    # ------------------------------------------------------------------
    # 2. (optional) Popularity per song from .npy
    # ------------------------------------------------------------------
    pop_lookup = None
    if args.popularity_npy:
        print(f"[profiles] Loading popularity from {args.popularity_npy}")
        pop_bins = np.load(args.popularity_npy)
        pop_ids  = np.load(args.popularity_npy.replace('.npy', '.ids.npy'),
                           allow_pickle=False).astype(str)
        pop_lookup = pd.Series(pop_bins, index=pop_ids, name='popularity_bin')
        print(f"[profiles] {len(pop_lookup):,} songs with popularity, "
              f"{pop_bins.max() + 1} bins")

    # ------------------------------------------------------------------
    # 3. Stream listening history → aggregate per user
    # ------------------------------------------------------------------
    print(f"\n[profiles] Streaming history from {args.history_tsv}")
    print(f"[profiles] (min_count={args.min_count}; rows below this are skipped)")

    # song_id → genre / epoch / topic lookup
    feats_idx = feats.set_index('song_id')
    genre_of  = feats_idx['genre']
    epoch_of  = feats_idx['epoch']      if 'epoch'      in feats_idx.columns else None
    topic_of  = feats_idx['topic_name'] if 'topic_name' in feats_idx.columns else None

    # user → {genre: count}, {era: count}, {topic: count}, [pop_bin, ...], total_listens
    from collections import defaultdict
    user_genre_counts = defaultdict(lambda: defaultdict(int))
    user_era_counts   = defaultdict(lambda: defaultdict(int))
    user_topic_counts = defaultdict(lambda: defaultdict(int))
    user_pop_sum      = defaultdict(float)
    user_pop_sumsq    = defaultdict(float)
    user_pop_n        = defaultdict(int)
    user_total        = defaultdict(int)

    n_lines        = 0
    n_skipped_cnt  = 0
    n_skipped_song = 0
    n_skipped_pop  = 0

    with open(args.history_tsv, 'r') as f:
        next(f)  # header
        for line in f:
            n_lines += 1
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            user, song, count_str = parts[0], parts[1], parts[2]
            try:
                c = int(count_str)
            except ValueError:
                continue
            if c < args.min_count:
                n_skipped_cnt += 1
                continue

            user_total[user] += 1

            try:
                g = genre_of.loc[song]
            except KeyError:
                n_skipped_song += 1
                continue
            user_genre_counts[user][g] += 1

            if epoch_of is not None:
                try:
                    e = epoch_of.loc[song]
                    user_era_counts[user][e] += 1
                except KeyError:
                    pass

            if topic_of is not None:
                try:
                    t = topic_of.loc[song]
                    if pd.notna(t):
                        user_topic_counts[user][t] += 1
                except KeyError:
                    pass

            if pop_lookup is not None:
                if song in pop_lookup.index:
                    pb = float(pop_lookup.loc[song])
                    user_pop_sum[user]   += pb
                    user_pop_sumsq[user] += pb * pb
                    user_pop_n[user]     += 1
                else:
                    n_skipped_pop += 1

            if n_lines % 5_000_000 == 0:
                print(f"[profiles]   {n_lines:>12,} rows processed, "
                      f"{len(user_total):,} users so far")

    print(f"\n[profiles] Done streaming. {n_lines:,} rows total")
    print(f"[profiles]   skipped {n_skipped_cnt:,} for count < {args.min_count}")
    print(f"[profiles]   skipped {n_skipped_song:,} for unknown song (no genre)")
    if pop_lookup is not None:
        print(f"[profiles]   {n_skipped_pop:,} kept-rows had no popularity record")

    # ------------------------------------------------------------------
    # 4. Build per-user genre / era distributions
    # ------------------------------------------------------------------
    print("\n[profiles] Building per-user distributions...")
    all_genres = sorted({g for d in user_genre_counts.values() for g in d.keys()})
    all_eras   = sorted({e for d in user_era_counts.values()  for e in d.keys()})
    all_topics = sorted({t for d in user_topic_counts.values() for t in d.keys()})
    print(f"[profiles] {len(all_genres)} genres, {len(all_eras)} eras, "
          f"{len(all_topics)} topics")

    rows = []
    for user, total in user_total.items():
        gc = user_genre_counts.get(user, {})
        if not gc:
            continue
        gp_total       = sum(gc.values())
        genre_p        = {g: gc.get(g, 0) / gp_total for g in all_genres}
        genre_p_arr    = np.array(list(genre_p.values()))
        ent_g          = shannon_entropy(genre_p_arr)
        dom_genre      = max(gc, key=gc.get)
        cover_80       = n_items_covering(genre_p_arr, 0.80)

        ec = user_era_counts.get(user, {})
        if ec:
            ep_total = sum(ec.values())
            era_p    = {e: ec.get(e, 0) / ep_total for e in all_eras}
            ent_e    = shannon_entropy(np.array(list(era_p.values())))
            dom_era  = max(ec, key=ec.get)
        else:
            era_p   = {e: 0.0 for e in all_eras}
            ent_e   = np.nan
            dom_era = None

        # Topic statistics. With many topics (40+) "dominant_topic" is
        # noisier than dominant_genre, so we also report dom_topic_frac
        # so consumers can filter on coverage if needed.
        tc = user_topic_counts.get(user, {})
        if tc:
            tp_total          = sum(tc.values())
            topic_p           = {t: tc.get(t, 0) / tp_total for t in all_topics}
            ent_t             = shannon_entropy(np.array(list(topic_p.values())))
            dom_topic         = max(tc, key=tc.get)
            dom_topic_frac    = tc[dom_topic] / tp_total
            n_topics_80pct    = n_items_covering(np.array(list(topic_p.values())), 0.80)
        else:
            topic_p        = {t: 0.0 for t in all_topics}
            ent_t          = np.nan
            dom_topic      = None
            dom_topic_frac = np.nan
            n_topics_80pct = 0

        if pop_lookup is not None and user_pop_n.get(user, 0) > 0:
            n_pop          = user_pop_n[user]
            mean_pop       = user_pop_sum[user] / n_pop
            var_pop        = max(user_pop_sumsq[user] / n_pop - mean_pop ** 2, 0.0)
            std_pop        = float(np.sqrt(var_pop))
        else:
            mean_pop = np.nan
            std_pop  = np.nan

        row = dict(
            user_id              = user,
            total_listens        = total,
            genre_entropy        = ent_g,
            dominant_genre       = dom_genre,
            n_genres_80pct       = cover_80,
            era_entropy          = ent_e,
            dominant_era         = dom_era,
            topic_entropy        = ent_t,
            dominant_topic       = dom_topic,
            dominant_topic_frac  = dom_topic_frac,
            n_topics_80pct       = n_topics_80pct,
            mean_popularity_bin  = mean_pop,
            std_popularity_bin   = std_pop,
        )
        for g, p in genre_p.items():
            row[f'genre_frac_{g}'] = p
        for e, p in era_p.items():
            row[f'era_frac_{e}'] = p
        for t, p in topic_p.items():
            row[f'topic_frac_{t}'] = p
        rows.append(row)

    profiles = pd.DataFrame(rows)
    print(f"[profiles] Built {len(profiles):,} user profiles")

    # ------------------------------------------------------------------
    # 5. Merge with attention scores
    # ------------------------------------------------------------------
    print(f"\n[profiles] Merging with attention scores from {args.scores_csv}")
    scores = pd.read_csv(args.scores_csv)
    print(f"[profiles] {len(scores):,} users with attention profiles")

    # Coerce user_id dtype on both sides — the scores CSV may have read
    # numeric IDs as int64, while the streaming loop kept them as strings.
    scores['user_id']   = scores['user_id'].astype(str)
    profiles['user_id'] = profiles['user_id'].astype(str)

    merged = scores.merge(profiles, on='user_id', how='inner')
    print(f"[profiles] {len(merged):,} users in joined table")

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)
    print(f"\n[profiles] Wrote {out} "
          f"({len(merged):,} rows × {len(merged.columns)} columns)")

    # ------------------------------------------------------------------
    # 6. Summary readouts
    # ------------------------------------------------------------------
    print("\n=== Quick summary: mean attention by dominant genre ===")
    score_cols = [c for c in scores.columns if c.endswith('_score')]
    if score_cols:
        by_genre = (merged
                    .groupby('dominant_genre')[score_cols]
                    .mean()
                    .round(4))
        # Sort by largest user count
        sizes    = merged.groupby('dominant_genre').size()
        by_genre = by_genre.assign(n_users=sizes).sort_values('n_users', ascending=False)
        print(by_genre.to_string())

    if 'dominant_era' in merged.columns and merged['dominant_era'].notna().any():
        print("\n=== Quick summary: mean attention by dominant era ===")
        by_era = (merged
                  .groupby('dominant_era')[score_cols]
                  .mean()
                  .round(4))
        sizes  = merged.groupby('dominant_era').size()
        by_era = by_era.assign(n_users=sizes).sort_values('n_users', ascending=False)
        print(by_era.to_string())

    # ------------------------------------------------------------------
    # Topic readouts. Because we have many topics (40+) and per-user
    # concentration is generally low, dominant_topic is noisier than
    # dominant_genre. We report it but lead with topic_entropy and
    # its correlation with the attention scores.
    # ------------------------------------------------------------------
    if 'topic_entropy' in merged.columns and merged['topic_entropy'].notna().any():
        print("\n=== Topic entropy stats ===")
        print(merged['topic_entropy'].describe().round(4).to_string())
        print("\nDominant-topic coverage (fraction of listens on user's top topic):")
        print(merged['dominant_topic_frac'].describe().round(4).to_string())

        print("\n=== Spearman correlation: topic_entropy vs attention scores ===")
        # Hypothesis: low topic entropy (concentrated lyrical content) →
        # higher lyric attention, because lyrics carry distinctive signal.
        for col in score_cols:
            ok = merged[['topic_entropy', col]].dropna()
            if len(ok) > 10:
                rho = ok['topic_entropy'].corr(ok[col], method='spearman')
                print(f"  {col:<24}  ρ = {rho:+.4f}  (n={len(ok):,})")

        # Same with genre_entropy and mean_popularity_bin for context
        print("\n=== Spearman correlation: genre_entropy vs attention scores ===")
        for col in score_cols:
            ok = merged[['genre_entropy', col]].dropna()
            if len(ok) > 10:
                rho = ok['genre_entropy'].corr(ok[col], method='spearman')
                print(f"  {col:<24}  ρ = {rho:+.4f}  (n={len(ok):,})")

        if 'mean_popularity_bin' in merged.columns:
            print("\n=== Spearman correlation: mean_popularity_bin vs attention scores ===")
            for col in score_cols:
                ok = merged[['mean_popularity_bin', col]].dropna()
                if len(ok) > 10:
                    rho = ok['mean_popularity_bin'].corr(ok[col], method='spearman')
                    print(f"  {col:<24}  ρ = {rho:+.4f}  (n={len(ok):,})")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--scores_csv",     required=True,
                   help="user_feature_scores_<experiment>.csv from analysis script")
    p.add_argument("--history_tsv",    required=True,
                   help="userid_trackid_count.tsv")
    p.add_argument("--features_csv",   required=True,
                   help="song-level CSV with song_id, genre, optionally epoch")
    p.add_argument("--popularity_npy", default=None,
                   help="(optional) popularity.npy from compute_popularity_from_history.py")
    p.add_argument("--min_count",      type=int, default=2,
                   help="match the min_count used during training")
    p.add_argument("--out_csv",        default="user_profiles_with_attention.csv")
    main(p.parse_args())
