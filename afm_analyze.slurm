#!/bin/bash
#SBATCH -J afm_analyze
#SBATCH --partition=gpu
#SBATCH --gres=gpu
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=0-4
#SBATCH --output=/path/to/your/hybrid_afm_music/logs/analyze_%j.out
#SBATCH --error=/path/to/your/hybrid_afm_music/logs/analyze_%j.err

module load python/3.10.10

REPO_PATH="/path/to/your/hybrid_afm_music"
source /path/to/your/venvs/envafm/bin/activate

export PYTHONPATH="$REPO_PATH:$PYTHONPATH"

python3 -u /path/to/your/hybrid_afm_music/afm_analyze_attention.py \
    --checkpoint      /path/to/your/hybrid_afm_music/output/checkpoints/best_model_lyrics_timbre_harmony_rhythm_popularity.pt \
    --min_interactions 100
    --max_per_user 400
deactivate
