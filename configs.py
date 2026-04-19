"""
configs.py — Experiment registry for the Hybrid Music AFM.

Define an experiment as an ordered list of FieldSpec objects. Two types:

  CategoricalFieldSpec  — looked up through an nn.Embedding.
      Backed by a .npy file of integer cluster / category IDs, plus a
      sibling .ids.npy of matching song_ids, OR derived at runtime from
      another field (currently only 'has_lyrics' is derived, from 'lyric').

  ContinuousFieldSpec   — projected through an MLP into embed_dim.
      Backed by a .npy file of float32 vectors (n_songs, dim), plus a
      sibling .ids.npy of matching song_ids.

Both spec types produce one attention pair per field: (user, <field>).

'user' and 'song' are NOT listed here — they are always present:
    user  — anchor of every attention pair (categorical embedding)
    song  — scalar bias only (FeaturesLinear), never embedded as a vector,
            so that collaborative-filtering signal cannot leak into
            attention scores.

To add a new experiment: add a new entry to EXPERIMENTS below.
To add a new feature file: drop the .npy + .ids.npy pair in FEATURES_DIR
and reference it in a spec.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union


# ===========================================================================
# Paths
# ===========================================================================

BASE         = Path("/path/to/your/hybrid_afm_music")
DATA_DIR     = BASE / "data"
FEATURES_DIR = DATA_DIR # where .npy files live


# ===========================================================================
# Field specs
# ===========================================================================

@dataclass
class ContinuousFieldSpec:
    """A continuous content feature backed by a .npy float matrix."""
    name: str                       # short field name, e.g. 'lyric'
    path: str                       # path to <name>.npy
    dim:  int                       # input dimensionality
    kind: str = "continuous"        # discriminator


@dataclass
class CategoricalFieldSpec:
    """A categorical field backed by a .npy integer vector, or derived."""
    name: str                       # short field name, e.g. 'genre'
    path: Optional[str] = None      # path to <name>.npy (int IDs)
                                    # None if derived=...
    derived_from: Optional[str] = None
                                    # if set, this field is derived at runtime
                                    # from another field. Only supported:
                                    # derived_from='lyric' → has_lyrics
    kind: str = "categorical"       # discriminator


FieldSpec = Union[ContinuousFieldSpec, CategoricalFieldSpec]


# ===========================================================================
# Shortcut builders — keep the registry below readable
# ===========================================================================

def _cont(name: str, filename: str, dim: int) -> ContinuousFieldSpec:
    return ContinuousFieldSpec(
        name = name,
        path = str(FEATURES_DIR / filename),
        dim  = dim,
    )


def _cat(name: str, filename: str) -> CategoricalFieldSpec:
    return CategoricalFieldSpec(
        name = name,
        path = str(FEATURES_DIR / filename),
    )


def _derived(name: str, derived_from: str) -> CategoricalFieldSpec:
    return CategoricalFieldSpec(
        name         = name,
        derived_from = derived_from,
    )


# ===========================================================================
# Experiment registry
# ===========================================================================
#
# Add new experiments here. Each value is an ordered list of FieldSpec
# objects. Attention pair order in the model will match this order:
#     [(user, field_0), (user, field_1), ...]
#
# ===========================================================================

EXPERIMENTS = {

    # ------------------------------------------------------------------
    # Original setup: has_lyrics + 4 continuous content features.
    # ------------------------------------------------------------------
    #"baseline_all": [
    #    _derived("has_lyrics", derived_from="lyric"),
    #    _cont("lyric",   "lyric.npy",   768),
    #    _cont("timbre",  "ivectors.npy",  200),
    #    _cont("rhythm",  "rhythm.npy",  273),
    #    _cont("harmony", "harmony.npy", 147),
    #],

    # ------------------------------------------------------------------
    # Drop lyric entirely — does timbre/rhythm/harmony redistribute
    # meaningfully, or does one of them just take lyric's place?
    # ------------------------------------------------------------------
    "no_lyric": [
        _cont("timbre",  "timbre.npy",  604),
        _cont("rhythm",  "rhythm.npy",  273),
        _cont("harmony", "harmony.npy", 147),
    ],
    "lyrics_timbre_harmony_rhythm_popularity": [
        _derived("has_lyrics", derived_from="lyric"),
        _cont("lyric",   "lyric.npy",   768),
        _cont("timbre",  "ivectors.npy",  200),
        _cont("rhythm",  "rhythm.npy",  273),
        _cont("harmony", "harmony.npy", 147),
        _cat("popularity", "popularity.npy")
    ],
    "lyrics_vs_audio": [
        _derived("has_lyrics", derived_from="lyric"),
        _cont("lyric",  "lyric.npy",  768),
        _cont("audio",  "muq_msd.npy",  1024),
        _cat("popularity", "popularity.npy")
    ],
    "lyrics_vs_audio_no_popularity": [
        _derived("has_lyrics", derived_from="lyric"),
        _cont("lyric",  "lyric.npy",  768),
        _cont("audio",  "muq_msd.npy",  1024)
    ],
    "lyrics_vs_audio_no_popularity_with_collaborative": [
        _derived("has_lyrics", derived_from="lyric"),
        _cont("lyric",  "lyric.npy",  768),
        _cont("audio",  "muq_msd.npy",  1024)
    ]

    
    

    # ------------------------------------------------------------------
    # Categorical-only content: cheap cluster labels instead of
    # continuous vectors. Comparable capacity across fields.
    # ------------------------------------------------------------------
    # "categorical_content": [
    #     _cat("genre",        "genre_cluster.npy"),
    #     _cat("epoch",        "epoch.npy"),
    #     _cat("lyrics_topic", "lyrics_topic_cluster.npy"),
    # ],

    # ------------------------------------------------------------------
    # Mixed: has_lyrics + continuous rhythm/timbre/harmony
    # (drops lyric, keeps the instrumental/vocal distinction).
    # ------------------------------------------------------------------
#    "no_lyric_with_has_lyrics": [
#        # Can't derive has_lyrics from 'lyric' if 'lyric' isn't loaded.
#        # Supply it as its own .npy in this case:
#        # _cat("has_lyrics", "has_lyrics.npy"),
#        _cont("timbre",  "timbre.npy",  604),
#        _cont("rhythm",  "rhythm.npy",  273),
#        _cont("harmony", "harmony.npy", 147),
#   ],
}


def get_experiment(name: str) -> List[FieldSpec]:
    if name not in EXPERIMENTS:
        raise KeyError(
            f"Unknown experiment {name!r}. "
            f"Available: {sorted(EXPERIMENTS.keys())}"
        )
    return EXPERIMENTS[name]


def list_experiments() -> List[str]:
    return sorted(EXPERIMENTS.keys())
