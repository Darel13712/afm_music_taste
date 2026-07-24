"""
afm_model.py — Hybrid AFM with categorical embedding lookup + continuous
projectors, built dynamically from an experiment's list of FieldSpec objects.

Design notes (preserved from the original prototype):

- 'user' is the anchor of every attention pair: every interaction is scored
  as a sum over (user, X) pair contributions, where X is each configured
  field.

- 'song' is NOT embedded as a vector — only a scalar bias in the linear
  term. This prevents collaborative-filtering signal leaking into attention.

- Continuous projectors end with a signed Linear (no final activation), so
  content embeddings are unbounded and can take either sign — matching
  learned categorical embeddings and letting products represent alignment
  or anti-alignment.

- If both 'has_lyrics' and 'lyric' are in the experiment, the lyric channel
  is masked to zero for instrumental songs, so the (user, lyric) attention
  score reflects lyrical content only when lyrics exist. If 'lyric' is not
  in the experiment, no masking happens (nothing to mask).

Attention pair order matches the order of field_specs:
    [(user, spec_0.name), (user, spec_1.name), ...]
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple

from configs import (
    FieldSpec, ContinuousFieldSpec, CategoricalFieldSpec
)


# ===========================================================================
# Linear / embedding layers
# ===========================================================================

class FeaturesLinear(nn.Module):
    """
    Wide part: scalar bias for each value of each categorical field, plus
    a global bias.

    Takes a list of field cardinalities in the same order as the columns of
    the input tensor. Any non-embedded fields (e.g. continuous, or derived)
    should be EXCLUDED when building this — we only wide-bias what's a
    categorical index column.
    """

    def __init__(self, linear_field_dims: List[int]):
        super().__init__()
        self.fc      = nn.Embedding(sum(linear_field_dims), 1)
        self.bias    = nn.Parameter(torch.zeros(1))
        self.offsets = np.array((0, *np.cumsum(linear_field_dims)[:-1]),
                                dtype=np.int64)
        nn.init.xavier_uniform_(self.fc.weight.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: LongTensor (batch, n_linear_fields)"""
        x = x + x.new_tensor(self.offsets).unsqueeze(0)
        return torch.sum(self.fc(x), dim=1) + self.bias


class ContinuousProjector(nn.Module):
    """
    Two-layer MLP that projects a raw continuous vector to embed_dim.
    Output is signed (no final activation).
    """

    def __init__(self, input_dim: int, embed_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        nn.init.xavier_uniform_(self.net[0].weight)
        nn.init.xavier_uniform_(self.net[3].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ===========================================================================
# Attention layer
# ===========================================================================

class UserPairAFMLayer(nn.Module):
    """
    Restricted AFM that computes attention over (user, X) pairs only.
    User embedding sits at index 0; remaining indices are pair fields.
    """

    def __init__(self, embed_dim: int, attn_size: int,
                 dropouts: Tuple[float, float], n_pair_fields: int):
        super().__init__()
        self.attention     = nn.Linear(embed_dim, attn_size)
        self.projection    = nn.Linear(attn_size, 1)
        self.fc            = nn.Linear(embed_dim, 1)
        self.dropouts      = dropouts
        self.n_pair_fields = n_pair_fields

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        """x: (batch, 1 + n_pair_fields, embed_dim)"""
        user_emb = x[:, 0:1, :]
        pair_emb = x[:, 1:, :]

        inner_product = user_emb * pair_emb

        attn = F.relu(self.attention(inner_product))
        attn = self.projection(attn)
        attn = F.softmax(attn, dim=1)
        if self.dropouts[0] > 0:
            attn = F.dropout(attn, p=self.dropouts[0], training=self.training)

        out = torch.sum(attn * inner_product, dim=1)
        out = F.dropout(out, p=self.dropouts[1], training=self.training)
        out = self.fc(out)

        if return_attn:
            return out, attn.squeeze(-1)
        return out


# ===========================================================================
# Full hybrid AFM model
# ===========================================================================

class HybridAFM(nn.Module):
    """
    Built dynamically from a list of FieldSpec objects.

    Attention pairs = [(user, spec_0), (user, spec_1), ...] in spec order.

    Linear (wide) side includes a scalar bias for every categorical-index
    column in the input — that's user + song + each CategoricalFieldSpec.

    Embedding (deep) side:
        - user                    → nn.Embedding  (the anchor)
        - each CategoricalSpec    → nn.Embedding
        - each ContinuousSpec     → ContinuousProjector

    song is excluded from the attention side by default, so collaborative
    signal cannot leak into the attention weights. Set use_collaborative=True
    to add an explicit (user, song) dot-product term to the logit — it feeds
    the prediction but never the attention pairs.
    """

    def __init__(
        self,
        field_dims:        Dict[str, int],    # keys: user, song, <cat_field>...
        field_specs:       List[FieldSpec],
        embed_dim:         int                  = 32,
        attn_size:         int                  = 32,
        dropouts:          Tuple[float, float]  = (0.0, 0.2),
        projector_hidden:  int                  = 64,
        use_collaborative: bool                 = False,
    ):
        super().__init__()
        self.embed_dim    = embed_dim
        self.field_specs  = list(field_specs)

        # ---- Linear side: user + song + each categorical spec ----------
        self.cat_spec_names = [s.name for s in field_specs
                               if isinstance(s, CategoricalFieldSpec)]
        linear_dims         = [field_dims['user'], field_dims['song']] + [
            field_dims[n] for n in self.cat_spec_names
        ]
        self.linear = FeaturesLinear(linear_dims)

        # ---- Embedding side: user anchor ---------------------------------
        self.user_embedding = nn.Embedding(field_dims['user'], embed_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight.data)

        # ---- Optional collaborative term: (user, song) dot product -------
        # Kept off the attention side on purpose; only added to the final
        # logit when enabled.
        self.use_collaborative = use_collaborative
        if self.use_collaborative:
            self.song_embedding = nn.Embedding(field_dims['song'], embed_dim)
            nn.init.xavier_uniform_(self.song_embedding.weight.data)

        # ---- Per-field embedding modules ---------------------------------
        # ModuleDict keyed by field name. Categorical → Embedding;
        # continuous → ContinuousProjector.
        self.field_embeddings = nn.ModuleDict()
        for spec in field_specs:
            if isinstance(spec, CategoricalFieldSpec):
                emb = nn.Embedding(field_dims[spec.name], embed_dim)
                nn.init.xavier_uniform_(emb.weight.data)
                self.field_embeddings[spec.name] = emb
            elif isinstance(spec, ContinuousFieldSpec):
                self.field_embeddings[spec.name] = ContinuousProjector(
                    spec.dim, embed_dim, projector_hidden
                )
            else:
                raise TypeError(f"Unknown spec type: {type(spec).__name__}")

        # ---- Attention ---------------------------------------------------
        n_pair_fields = len(field_specs)
        if n_pair_fields < 1:
            raise ValueError("Need at least one non-user/non-song field for "
                             "attention — pick fields in your experiment.")
        self.afm = UserPairAFMLayer(embed_dim, attn_size, dropouts,
                                    n_pair_fields)

        # ---- Pair name cache for analysis --------------------------------
        self._pair_names = [f"(user, {s.name})" for s in field_specs]

        # ---- Masking rule: only if both 'has_lyrics' and 'lyric' present -
        self._apply_lyric_mask = (
            any(s.name == 'has_lyrics' for s in field_specs)
            and any(s.name == 'lyric'  for s in field_specs)
        )

        # ---- Pre-compute helpers for the forward pass --------------------
        # Continuous fields: (name, position in cont_x axis=1, input_dim)
        self._cont_entries = []
        for i, spec in enumerate([s for s in field_specs
                                  if isinstance(s, ContinuousFieldSpec)]):
            self._cont_entries.append((spec.name, i, spec.dim))

        # Categorical fields: (name, position in cat_x columns after [u, s])
        self._cat_entries = []
        for i, name in enumerate(self.cat_spec_names):
            self._cat_entries.append((name, 2 + i))  # cat_x[:, 2+i]

    # ----------------------------------------------------------------------
    def _get_all_embeddings(
        self,
        cat_x:  torch.Tensor,   # (batch, 2 + n_cat_fields)  → user, song, cats
        cont_x: torch.Tensor,   # (batch, n_cont_fields, max_cont_dim)
    ) -> torch.Tensor:
        """Returns (batch, 1 + n_pair_fields, embed_dim) in spec order."""
        batch_size = cat_x.shape[0]
        user_idx   = cat_x[:, 0]
        user_emb   = self.user_embedding(user_idx).unsqueeze(1)

        # Gather categorical field embeddings (needed for masking reference)
        cat_embs_by_name: Dict[str, torch.Tensor] = {}
        for name, col in self._cat_entries:
            idxs = cat_x[:, col]
            cat_embs_by_name[name] = self.field_embeddings[name](idxs)

        # Gather continuous field embeddings
        cont_embs_by_name: Dict[str, torch.Tensor] = {}
        for name, pos, dim in self._cont_entries:
            raw = cont_x[:, pos, :dim]
            cont_embs_by_name[name] = self.field_embeddings[name](raw)

        # Optional: zero the lyric channel for instrumentals.
        if self._apply_lyric_mask:
            has_lyrics_idx = cat_x[:, 2 + self.cat_spec_names.index('has_lyrics')]
            mask = has_lyrics_idx.float().view(-1, 1)
            cont_embs_by_name['lyric'] = cont_embs_by_name['lyric'] * mask

        # Assemble in spec order
        pair_rows = []
        for spec in self.field_specs:
            if isinstance(spec, CategoricalFieldSpec):
                pair_rows.append(cat_embs_by_name[spec.name])
            else:
                pair_rows.append(cont_embs_by_name[spec.name])

        # Stack to (batch, n_pair, D) then prepend user
        pair_tensor = torch.stack(pair_rows, dim=1)
        return torch.cat([user_emb, pair_tensor], dim=1)

    # ----------------------------------------------------------------------
    def _linear_input(self, cat_x: torch.Tensor) -> torch.Tensor:
        """
        Rearrange cat_x into the column order expected by FeaturesLinear:
        [user, song, <cat_field>_1, <cat_field>_2, ...]  — which is already
        the storage order in cat_x, so this is an identity slice.
        """
        return cat_x  # already in the right order

    # ----------------------------------------------------------------------
    def forward(self, cat_x: torch.Tensor, cont_x: torch.Tensor) -> torch.Tensor:
        all_emb = self._get_all_embeddings(cat_x, cont_x)
        logit   = self.linear(self._linear_input(cat_x)) + self.afm(all_emb)

        if self.use_collaborative:
            user_emb_flat  = self.user_embedding(cat_x[:, 0])            # (B, D)
            song_emb       = self.song_embedding(cat_x[:, 1])           # (B, D)
            us_interaction = (user_emb_flat * song_emb).sum(dim=-1,
                                                            keepdim=True)  # (B, 1)
            logit = logit + us_interaction

        return torch.sigmoid(logit.squeeze(1))

    def get_attention_weights(self, cat_x: torch.Tensor,
                              cont_x: torch.Tensor) -> torch.Tensor:
        """Returns softmax attention (batch, n_pair_fields)."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            all_emb = self._get_all_embeddings(cat_x, cont_x)
            _, attn = self.afm(all_emb, return_attn=True)
        if was_training:
            self.train()
        return attn

    def pair_names(self) -> List[str]:
        return list(self._pair_names)

    def num_pairs(self) -> int:
        return len(self._pair_names)

    def field_order_info(self) -> dict:
        """Debug helper — report which cat cols / cont positions are which."""
        return {
            "cat_spec_names":  self.cat_spec_names,
            "cont_entries":    self._cont_entries,
            "cat_entries":     self._cat_entries,
            "apply_lyric_mask": self._apply_lyric_mask,
            "pair_names":      self._pair_names,
        }
