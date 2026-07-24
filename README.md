Code for the paper **Exploring Musical Taste: Analyzing User Content Preferences through Attention Mechanisms** (ISMIR 2026).

A Hybrid Attentional Factorization Machine (AFM) trained on **Music4All** listening history plus song content features. Each `(user, song)` interaction is scored through `(user, field)` attention pairs, so the learned attention weights reveal **which content dimensions a user (or a song's listener community) attends to** — lyrics, audio, timbre, rhythm, harmony, popularity.

`song` contributes only a scalar bias and never enters the attention softmax, so collaborative-filtering signal stays out of the attention weights. An optional `(user, song)` term can be switched on with `--use_collaborative` (off by default) for ablation.

## Repository layout

| File                                | Role                                                         |
| ----------------------------------- | ------------------------------------------------------------ |
| `configs.py`                        | Experiment registry — each experiment is an ordered list of content fields |
| `afm_data.py`                       | Data loading, filtering, negative sampling, train/val/test split |
| `afm_model.py`                      | The `HybridAFM` model                                        |
| `afm_train.py`                      | Training loop + checkpointing                                |
| `afm_evaluate.py`                   | Ranking metrics (HitRate / Recall / NDCG@K)                  |
| `afm_analyze_attention.py`          | Per-user mean attention profiles                             |
| `afm_analyze_attention_per_song.py` | Per-song mean attention profiles                             |
| `build_user_profiles.py`            | Joins attention scores with listening descriptors            |

## Data

Not included, override the root with `AFM_BASE`. Each content field is a `<name>.npy` matrix plus a matching `<name>.ids.npy` of song IDs; listening history is `userid_trackid_count.tsv` (`user`, `song`, `count`). See `configs.py` for the exact files and dimensions per experiment.

## Pipeline

```bash
python afm_train.py    --experiment lyrics_vs_audio_no_popularity
python afm_evaluate.py --checkpoint output/checkpoints/best_model_lyrics_vs_audio_no_popularity.pt
python afm_analyze_attention.py --checkpoint output/checkpoints/best_model_lyrics_vs_audio_no_popularity.pt
```

Checkpoints store their experiment and config, so evaluation and analysis reconstruct the exact setup automatically. Outputs are written to `output/results/` as CSVs.