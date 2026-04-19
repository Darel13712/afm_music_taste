#!/bin/bash
#SBATCH -J afm_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=2-0
#SBATCH --output=/path/to/your/hybrid_afm_music/logs/train_%j.out
#SBATCH --error=/path/to/your/hybrid_afm_music/logs/train_%j.err

module load python/3.10.10

REPO_PATH="/path/to/your/hybrid_afm_music"
source /path/to/your/venvs/envafm/bin/activate
export PYTHONPATH="$REPO_PATH:$PYTHONPATH"
cd "$REPO_PATH"

python3 -u /path/to/your/hybrid_afm_music/afm_train.py \
    --embed_dim 16 \
    --attn_size 16 \
    --attn_dropout   0.0 \
    --output_dropout 0.2 \
    --lr        1e-3 \
    --batch_size 4096 \
    --epochs    50 \
    --patience  3 \
	--experiment lyrics_vs_audio_no_popularity_with_collaborative
deactivate