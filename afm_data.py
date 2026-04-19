"""
afm_data.py — Dataset and preprocessing for the Hybrid Music AFM,
driven by an experiment's list of FieldSpec objects.

Loading is done from .npy files (plus sibling <name>.ids.npy). Each
spec either loads its own feature file or is derived at runtime from
another field's vector (e.g. has_lyrics from lyric).

Listening history format: tab-separated with columns  user  song  timestamp.

Train negatives are sampled online (fresh each epoch). Val/test negatives
are frozen at construction time so early-stopping signal is stable.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from typing import Dict, List, Tuple

from configs import (
    FieldSpec, ContinuousFieldSpec, CategoricalFieldSpec
)


# ===========================================================================
# .npy loaders
# ===========================================================================

def _load_npy_with_ids(npy_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a feature .npy and its sibling <name>.ids.npy.

    Returns (ids, features) where ids.shape[0] == features.shape[0].
    """
    features = np.load(npy_path)
    ids_path = npy_path.replace(".npy", ".ids.npy")
    if not Path(ids_path).exists():
        raise FileNotFoundError(
            f"Expected sibling IDs file {ids_path} for feature file {npy_path}"
        )
    ids = np.load(ids_path, allow_pickle=False)
    if len(ids) != features.shape[0]:
        raise ValueError(
            f"{npy_path}: features has {features.shape[0]} rows but "
            f"{ids_path} has {len(ids)} IDs"
        )
    # Normalise IDs to str for matching against the encoded song_id column.
    ids = np.asarray(ids).astype(str)
    return ids, features


def _align_to_songs(
    ids: np.ndarray,
    feats: np.ndarray,
    song_id_list: list,
    field_name: str,
) -> np.ndarray:
    """
    Reorder `feats` (shape (n_ids, ...)) into rows aligned with
    `song_id_list`. Songs with no feature row become all-zero.
    """
    id_to_row = {sid: i for i, sid in enumerate(ids)}

    if feats.ndim == 1:
        out = np.zeros((len(song_id_list),), dtype=feats.dtype)
    else:
        out = np.zeros((len(song_id_list), *feats.shape[1:]), dtype=feats.dtype)

    missing = 0
    for i, sid in enumerate(song_id_list):
        row = id_to_row.get(str(sid))
        if row is None:
            missing += 1
            continue
        out[i] = feats[row]

    if missing > 0:
        print(f"[data] {field_name}: {missing} / {len(song_id_list)} songs "
              f"missing features → zero-filled")
    return out


# ===========================================================================
# Per-spec loading
# ===========================================================================

def _load_continuous_spec(
    spec: ContinuousFieldSpec,
    song_id_list: list,
) -> np.ndarray:
    """Return a (n_songs, spec.dim) float32 matrix aligned to song_id_list."""
    ids, feats = _load_npy_with_ids(spec.path)
    if feats.ndim != 2:
        raise ValueError(
            f"{spec.name}: expected 2-D .npy, got shape {feats.shape}"
        )
    if feats.shape[1] != spec.dim:
        raise ValueError(
            f"{spec.name}: spec.dim={spec.dim} but .npy has {feats.shape[1]} "
            f"columns"
        )
    matrix = _align_to_songs(ids, feats.astype(np.float32, copy=False),
                             song_id_list, spec.name)
    return matrix


def _load_categorical_spec(
    spec: CategoricalFieldSpec,
    song_id_list: list,
    already_loaded_cont: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, int]:
    """
    Return (per_song_idx_array, cardinality) for a categorical spec.

    per_song_idx_array[i] is the integer category ID of the i-th song in
    song_id_list; cardinality is the number of distinct categories (so the
    nn.Embedding can be sized num_embeddings=cardinality).
    """
    if spec.derived_from is not None:
        if spec.derived_from not in already_loaded_cont:
            raise ValueError(
                f"Field {spec.name!r} is derived from {spec.derived_from!r}, "
                f"but {spec.derived_from!r} is not in this experiment's "
                f"continuous fields. Either add it, or supply {spec.name!r} "
                f"as its own .npy."
            )
        # Only case we support: has_lyrics ← (lyric vector is non-zero)
        if spec.name != "has_lyrics" or spec.derived_from != "lyric":
            raise NotImplementedError(
                f"Derived field {spec.name!r} ← {spec.derived_from!r} "
                f"not supported (only has_lyrics ← lyric)."
            )
        lyric_mat = already_loaded_cont["lyric"]
        norms     = np.linalg.norm(lyric_mat, axis=1)
        idxs      = (norms > 0).astype(np.int64)
        n_instr   = int((idxs == 0).sum())
        print(f"[data] has_lyrics (derived from lyric): "
              f"{n_instr:,} / {len(song_id_list):,} songs instrumental")
        return idxs, 2

    # File-backed categorical
    ids, feats = _load_npy_with_ids(spec.path)
    if feats.ndim != 1:
        raise ValueError(
            f"{spec.name}: categorical .npy should be 1-D, got shape "
            f"{feats.shape}"
        )
    per_song = _align_to_songs(ids, feats.astype(np.int64, copy=False),
                               song_id_list, spec.name)
    # Re-encode into a contiguous range in case the source file skips IDs.
    le       = LabelEncoder().fit(per_song)
    per_song = le.transform(per_song).astype(np.int64)
    card     = len(le.classes_)
    print(f"[data] {spec.name}: {card} distinct categories")
    return per_song, card


# ===========================================================================
# Core preprocessing driven by field_specs
# ===========================================================================

def load_and_preprocess(
    history_path:          str,
    field_specs:           List[FieldSpec],
    val_ratio:             float = 0.10,
    test_ratio:            float = 0.10,
    random_seed:           int   = 42,
    min_count:             int   = 2,
    min_user_interactions: int   = 0,
):
    """
    Expects a tab-separated listening history with 3 columns:
        user   track_id   count
    Interactions with count < min_count are dropped (default: drop count=1
    accidental plays). Songs not present in any continuous feature file are
    also dropped. Users with fewer than min_user_interactions distinct songs
    (after count / feature filtering) are dropped entirely — their attention
    profiles would be too noisy to interpret. Set min_user_interactions=0
    to disable this filter.

    Split is random (not temporal) — the new dataset has no timestamps.

    Returns
    -------
    train_df, val_df, test_df : pd.DataFrame
        Columns: user_idx, song_idx, <cat_field_1>_idx, <cat_field_2>_idx, ...
        (one column per categorical FieldSpec, in spec order).
    field_dims : dict
        Cardinalities. Always contains 'user' and 'song'; plus one entry
        per CategoricalFieldSpec.
    cont_matrices : dict[str, np.ndarray]
        One (n_songs, dim) float32 matrix per ContinuousFieldSpec.
    cat_per_song : dict[str, np.ndarray]
        One (n_songs,) int64 array per CategoricalFieldSpec, so negative
        samplers can look up the category of a randomly drawn song.
    encoders : dict[str, LabelEncoder]
        user / song label encoders (for inverse_transform at analysis time).
    spec_order : list[FieldSpec]
        Echoed back so downstream code doesn't have to re-resolve.
    """
    rng = np.random.default_rng(random_seed)

    # ------------------------------------------------------------------
    # 1. Gather the set of song IDs present across feature files.
    #    We'll drop history rows whose song isn't in this set, and use
    #    this set as the song vocabulary.
    # ------------------------------------------------------------------
    print("[data] Collecting known song IDs from feature files...")
    known_song_ids = None  # intersect across continuous files
    for spec in field_specs:
        if isinstance(spec, ContinuousFieldSpec):
            ids, _ = _load_npy_with_ids(spec.path)
            ids_set = set(ids.astype(str))
            if known_song_ids is None:
                known_song_ids = ids_set
            else:
                known_song_ids &= ids_set
    # Categoricals from .npy also constrain the vocabulary
    for spec in field_specs:
        if isinstance(spec, CategoricalFieldSpec) and spec.path is not None:
            ids, _ = _load_npy_with_ids(spec.path)
            ids_set = set(ids.astype(str))
            if known_song_ids is None:
                known_song_ids = ids_set
            else:
                known_song_ids &= ids_set

    if known_song_ids is None or len(known_song_ids) == 0:
        raise ValueError(
            "No known song IDs found across feature files. Check paths."
        )
    print(f"[data] {len(known_song_ids):,} songs have features "
          f"(intersection across all configured feature files)")

    # ------------------------------------------------------------------
    # 2. Load listening history  (user \t track_id \t count)
    # ------------------------------------------------------------------
    print("[data] Loading listening history (user, track_id, count)...")
    history = pd.read_csv(
        history_path, sep='\t', engine='python',
        names=['user', 'song', 'count'], header=0,
    )
    history['song']  = history['song'].astype(str)
    history['count'] = pd.to_numeric(history['count'], errors='coerce').fillna(0).astype(int)
    n_raw = len(history)
    print(f"[data] {n_raw:,} raw rows, "
          f"{history['user'].nunique():,} users, "
          f"{history['song'].nunique():,} songs")

    # ------------------------------------------------------------------
    # 3. Apply min_count filter
    # ------------------------------------------------------------------
    if min_count > 1:
        before = len(history)
        history = history[history['count'] >= min_count].copy()
        print(f"[data] min_count >= {min_count}: "
              f"{len(history):,} / {before:,} rows kept "
              f"({100 * len(history) / max(before, 1):.1f}%)")

    # ------------------------------------------------------------------
    # 4. Drop interactions whose song has no features
    # ------------------------------------------------------------------
    before = len(history)
    history = history[history['song'].isin(known_song_ids)].copy()
    dropped = before - len(history)
    if dropped > 0:
        print(f"[data] Dropped {dropped:,} rows ({100 * dropped / max(before, 1):.1f}%) "
              f"with no feature coverage")

    # ------------------------------------------------------------------
    # 5. Deduplicate — one row per (user, song). Sum counts in case
    #    the source file has duplicates; we don't use the summed count
    #    downstream, but keeping the highest/sum is cleaner.
    # ------------------------------------------------------------------
    before = len(history)
    data   = (history
              .groupby(['user', 'song'], as_index=False)['count']
              .sum())
    if before != len(data):
        print(f"[data] Dedup: {len(data):,} unique (user, song) pairs "
              f"from {before:,} rows")
    else:
        print(f"[data] {len(data):,} unique (user, song) interactions")

    if len(data) == 0:
        raise ValueError("No interactions left after filtering. "
                         "Check min_count and feature file coverage.")

    # ------------------------------------------------------------------
    # 5b. Drop low-activity users. Their per-user attention profiles are
    #     too noisy to interpret, and they don't learn much useful user
    #     embedding either.
    # ------------------------------------------------------------------
    if min_user_interactions > 0:
        user_sizes = data.groupby('user').size()
        keep_users = set(user_sizes[user_sizes >= min_user_interactions].index)
        before_u   = data['user'].nunique()
        before_n   = len(data)
        data       = data[data['user'].isin(keep_users)].copy()
        print(f"[data] min_user_interactions >= {min_user_interactions}: "
              f"{data['user'].nunique():,} / {before_u:,} users kept, "
              f"{len(data):,} / {before_n:,} rows remain")
        if len(data) == 0:
            raise ValueError(
                "No interactions left after user-activity filter. "
                "Lower min_user_interactions."
            )

    # ------------------------------------------------------------------
    # 6. Encode user + song
    # ------------------------------------------------------------------
    encoders = {}
    for col in ['user', 'song']:
        le = LabelEncoder().fit(data[col].astype(str))
        encoders[col] = le
        data[col + '_idx'] = le.transform(data[col].astype(str))

    n_users      = len(encoders['user'].classes_)
    n_songs      = len(encoders['song'].classes_)
    song_id_list = list(encoders['song'].classes_)

    # ------------------------------------------------------------------
    # 7. Build continuous feature matrices aligned to song vocabulary
    # ------------------------------------------------------------------
    cont_matrices: Dict[str, np.ndarray] = {}
    for spec in field_specs:
        if isinstance(spec, ContinuousFieldSpec):
            print(f"[data] Loading continuous field: {spec.name}  "
                  f"({spec.dim}-dim)")
            cont_matrices[spec.name] = _load_continuous_spec(spec, song_id_list)

    # ------------------------------------------------------------------
    # 8. Build categorical per-song indices (file-backed or derived)
    # ------------------------------------------------------------------
    cat_per_song: Dict[str, np.ndarray] = {}
    cat_cardinalities: Dict[str, int]   = {}
    for spec in field_specs:
        if isinstance(spec, CategoricalFieldSpec):
            if spec.derived_from is None:
                print(f"[data] Loading categorical field: {spec.name}")
            else:
                print(f"[data] Deriving categorical field: {spec.name} "
                      f"← {spec.derived_from}")
            per_song, card            = _load_categorical_spec(
                spec, song_id_list, cont_matrices
            )
            cat_per_song[spec.name]    = per_song
            cat_cardinalities[spec.name] = card

    # ------------------------------------------------------------------
    # 9. Attach per-song categorical indices onto the interaction df
    # ------------------------------------------------------------------
    for cat_name, per_song in cat_per_song.items():
        data[f'{cat_name}_idx'] = per_song[data['song_idx'].values]

    # ------------------------------------------------------------------
    # 10. field_dims dict — {user, song, <cat>...}
    # ------------------------------------------------------------------
    field_dims = {'user': n_users, 'song': n_songs, **cat_cardinalities}
    print(f"[data] field_dims = {field_dims}")
    print(f"[data] continuous dims = "
          f"{ {k: v.shape[1] for k, v in cont_matrices.items()} }")

    # ------------------------------------------------------------------
    # 7. Random split
    # ------------------------------------------------------------------
    n           = len(data)
    n_test      = int(n * test_ratio)
    n_val       = int(n * val_ratio)
    perm        = rng.permutation(n)
    test_idx    = perm[:n_test]
    val_idx     = perm[n_test : n_test + n_val]
    train_idx   = perm[n_test + n_val:]

    keep_cols = ['user_idx', 'song_idx'] + [f'{s.name}_idx'
                                            for s in field_specs
                                            if isinstance(s, CategoricalFieldSpec)]
    data_reset = data.reset_index(drop=True)
    train_df   = data_reset.iloc[train_idx][keep_cols].copy()
    val_df     = data_reset.iloc[val_idx][keep_cols].copy()
    test_df    = data_reset.iloc[test_idx][keep_cols].copy()
    print(f"[data] Split (random) — train: {len(train_df):,}  "
          f"val: {len(val_df):,}  test: {len(test_df):,}")

    return (train_df, val_df, test_df,
            field_dims, cont_matrices, cat_per_song,
            encoders, list(field_specs))


# ===========================================================================
# Datasets
# ===========================================================================

class _BaseMusicDataset(Dataset):
    """
    Shared machinery: stacks all continuous matrices into one
    (n_songs, n_cont_fields, max_cont_dim) tensor for O(1) lookup by
    song_idx. Also holds the per-song categorical lookup arrays so
    negative samples carry the correct category IDs.
    """

    def __init__(
        self,
        cont_matrices: Dict[str, np.ndarray],
        cat_per_song:  Dict[str, np.ndarray],
        field_specs:   List[FieldSpec],
        n_songs:       int,
    ):
        # Preserve order from spec list for continuous fields
        self.cont_field_order = [s.name for s in field_specs
                                 if isinstance(s, ContinuousFieldSpec)]
        self.cat_field_order  = [s.name for s in field_specs
                                 if isinstance(s, CategoricalFieldSpec)]

        if self.cont_field_order:
            cont_dims         = [cont_matrices[f].shape[1]
                                 for f in self.cont_field_order]
            self.max_cont_dim = max(cont_dims)
            self.cont_dims    = cont_dims
            cont_arr          = np.zeros(
                (n_songs, len(self.cont_field_order), self.max_cont_dim),
                dtype=np.float32,
            )
            for i, field in enumerate(self.cont_field_order):
                mat = cont_matrices[field]
                cont_arr[:, i, :mat.shape[1]] = mat
            self.cont_arr = cont_arr
        else:
            # No continuous fields at all — dataset still needs a tensor to
            # yield, but the model will ignore it. Use a dummy.
            self.max_cont_dim = 1
            self.cont_dims    = []
            self.cont_arr     = np.zeros((n_songs, 0, 1), dtype=np.float32)

        # Per-song categorical lookups, in spec order (after [user, song])
        self.cat_per_song_stack = np.stack(
            [cat_per_song[f] for f in self.cat_field_order], axis=1
        ) if self.cat_field_order else np.zeros((n_songs, 0), dtype=np.int64)


class MusicDataset(_BaseMusicDataset):
    """
    Training dataset with online negative sampling.

    __getitem__ returns:
        cat_x  : LongTensor  (1+neg, 2 + n_cat_fields)
                 columns: [user_idx, song_idx, <cat_field>_idx, ...]
        cont_x : FloatTensor (1+neg, n_cont_fields, max_cont_dim)
        y      : FloatTensor (1+neg,)
    """

    def __init__(
        self,
        df:            pd.DataFrame,
        cont_matrices: Dict[str, np.ndarray],
        cat_per_song:  Dict[str, np.ndarray],
        field_specs:   List[FieldSpec],
        user_seen:     dict,
        n_songs:       int,
        neg_ratio:     int = 4,
        random_seed:   int = 42,
    ):
        super().__init__(cont_matrices, cat_per_song, field_specs, n_songs)
        cat_cols        = ['user_idx', 'song_idx'] + [f'{n}_idx'
                                                      for n in self.cat_field_order]
        self.positives  = df[cat_cols].values.astype(np.int64)
        self.neg_ratio  = neg_ratio
        self.user_seen  = user_seen
        self.n_songs    = n_songs
        self.rng        = np.random.default_rng(random_seed)

    def __len__(self) -> int:
        return len(self.positives)

    def __getitem__(self, idx):
        pos      = self.positives[idx]
        user_idx = int(pos[0])
        seen     = self.user_seen.get(user_idx, set())

        rows, labels = [pos], [1.0]
        attempts     = 0

        while len(rows) < 1 + self.neg_ratio:
            neg_song = int(self.rng.integers(0, self.n_songs))
            attempts += 1
            if neg_song not in seen or attempts > 50:
                # Row: [user, neg_song, <cat_idx_1>, <cat_idx_2>, ...]
                row = np.empty(2 + len(self.cat_field_order), dtype=np.int64)
                row[0] = user_idx
                row[1] = neg_song
                if self.cat_field_order:
                    row[2:] = self.cat_per_song_stack[neg_song]
                rows.append(row)
                labels.append(0.0)
                attempts = 0

        song_indices = [int(r[1]) for r in rows]
        cat_x        = torch.tensor(np.array(rows),              dtype=torch.long)
        cont_x       = torch.tensor(self.cont_arr[song_indices], dtype=torch.float32)
        y            = torch.tensor(np.array(labels),            dtype=torch.float32)
        return cat_x, cont_x, y


class FixedNegativeMusicDataset(_BaseMusicDataset):
    """Negatives sampled once at construction; frozen for stable eval."""

    def __init__(
        self,
        df:            pd.DataFrame,
        cont_matrices: Dict[str, np.ndarray],
        cat_per_song:  Dict[str, np.ndarray],
        field_specs:   List[FieldSpec],
        user_seen:     dict,
        n_songs:       int,
        neg_ratio:     int = 4,
        random_seed:   int = 42,
    ):
        super().__init__(cont_matrices, cat_per_song, field_specs, n_songs)
        rng       = np.random.default_rng(random_seed)
        cat_cols  = ['user_idx', 'song_idx'] + [f'{n}_idx'
                                                for n in self.cat_field_order]
        pos       = df[cat_cols].values.astype(np.int64)
        n_pos     = len(pos)
        n_cat_fld = len(self.cat_field_order)

        rows   = [pos]
        labels = [np.ones(n_pos, dtype=np.float32)]

        for _ in range(neg_ratio):
            neg = np.empty_like(pos)
            for i in range(n_pos):
                user_idx = int(pos[i, 0])
                seen     = user_seen.get(user_idx, set())
                attempts = 0
                while True:
                    s = int(rng.integers(0, n_songs))
                    attempts += 1
                    if s not in seen or attempts > 50:
                        break
                neg[i, 0] = user_idx
                neg[i, 1] = s
                if n_cat_fld:
                    neg[i, 2:] = self.cat_per_song_stack[s]
            rows.append(neg)
            labels.append(np.zeros(n_pos, dtype=np.float32))

        self.samples = np.concatenate(rows,   axis=0)
        self.labels  = np.concatenate(labels, axis=0)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx):
        row      = self.samples[idx]
        song_idx = int(row[1])
        cat_x    = torch.tensor(row,                     dtype=torch.long)
        cont_x   = torch.tensor(self.cont_arr[song_idx], dtype=torch.float32)
        y        = torch.tensor(float(self.labels[idx]), dtype=torch.float32)
        return cat_x, cont_x, y


# ===========================================================================
# Collate
# ===========================================================================

def train_collate_fn(batch):
    cat_x  = torch.cat([b[0] for b in batch], dim=0)
    cont_x = torch.cat([b[1] for b in batch], dim=0)
    y      = torch.cat([b[2] for b in batch], dim=0)
    return cat_x, cont_x, y


def eval_collate_fn(batch):
    cat_x  = torch.stack([b[0] for b in batch], dim=0)
    cont_x = torch.stack([b[1] for b in batch], dim=0)
    y      = torch.stack([b[2] for b in batch], dim=0)
    return cat_x, cont_x, y


# ===========================================================================
# Factory
# ===========================================================================

def build_datasets(
    history_path:          str,
    field_specs:           List[FieldSpec],
    neg_ratio:             int   = 4,
    val_ratio:             float = 0.10,
    test_ratio:            float = 0.10,
    random_seed:           int   = 42,
    min_count:             int   = 2,
    min_user_interactions: int   = 0,
):
    (train_df, val_df, test_df,
     field_dims, cont_matrices, cat_per_song,
     encoders, spec_order) = load_and_preprocess(
        history_path          = history_path,
        field_specs           = field_specs,
        val_ratio             = val_ratio,
        test_ratio            = test_ratio,
        random_seed           = random_seed,
        min_count             = min_count,
        min_user_interactions = min_user_interactions,
    )

    n_songs = field_dims['song']

    print("[data] Building per-user seen-song index...")
    all_df    = pd.concat([train_df, val_df, test_df])
    user_seen = all_df.groupby('user_idx')['song_idx'].apply(set).to_dict()

    common = dict(
        cont_matrices = cont_matrices,
        cat_per_song  = cat_per_song,
        field_specs   = spec_order,
        user_seen     = user_seen,
        n_songs       = n_songs,
        neg_ratio     = neg_ratio,
    )
    train_ds = MusicDataset(              df=train_df, random_seed=random_seed,     **common)
    val_ds   = FixedNegativeMusicDataset( df=val_df,   random_seed=random_seed + 1, **common)
    test_ds  = FixedNegativeMusicDataset( df=test_df,  random_seed=random_seed + 2, **common)

    return (train_ds, val_ds, test_ds,
            field_dims, cont_matrices, cat_per_song,
            encoders, spec_order)


def make_train_loader(dataset, batch_size: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size         = batch_size,
        shuffle            = True,
        num_workers        = 4,
        pin_memory         = device.type == "cuda",
        persistent_workers = True,
        collate_fn         = train_collate_fn,
    )


def make_eval_loader(dataset, batch_size: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size         = batch_size,
        shuffle            = False,
        num_workers        = 4,
        pin_memory         = device.type == "cuda",
        persistent_workers = True,
        collate_fn         = eval_collate_fn,
    )
