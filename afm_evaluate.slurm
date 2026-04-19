#!/bin/bash
#SBATCH -J afm_evaluate
#SBATCH --partition=gpu
#SBATCH --gres=gpu
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=0-12
#SBATCH --output=/path/to/your/hybrid_afm_music/logs/evaluate_%j.out
#SBATCH --error=/path/to/your/hybrid_afm_music/logs/evaluate_%j.err

module load python/3.10.10

REPO_PATH="/path/to/your/hybrid_afm_music"
source /path/to/your/venvs/envafm/bin/activate

export PYTHONPATH="$REPO_PATH:$PYTHONPATH"

python3 -u /path/to/your/hybrid_afm_music/afm_evaluate.py \
    --checkpoint   /path/to/your/hybrid_afm_music/output/checkpoints/best_model_lyrics_vs_audio_no_popularity.pt  \
    --k            50 \
    --score_batch  8192 \
	--max_users 0

deactivate
