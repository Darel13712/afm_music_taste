#!/bin/bash
#SBATCH -J build_profiles
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0-2
#SBATCH --output=/path/to/your/hybrid_afm_music/logs/profiles_%j.out
#SBATCH --error=/path/to/your/hybrid_afm_music/logs/profiles_%j.err


module load python/3.10.10

REPO_PATH="/path/to/your/hybrid_afm_music"
source /path/to/your/venvs/envafm/bin/activate
export PYTHONPATH="$REPO_PATH:$PYTHONPATH"
cd "$REPO_PATH"

python3 -u /path/to/your/hybrid_afm_music/build_user_profiles.py \
    --scores_csv     /path/to/your/hybrid_afm_music/output/results/user_feature_scores_lyrics_vs_audio.csv \
    --history_tsv    /path/to/your/hybrid_afm_music/data/userid_trackid_count.tsv \
    --features_csv   /path/to/your/hybrid_afm_music/data/song_genre_epoch_topic.csv \
    --popularity_npy /path/to/your/hybrid_afm_music/data/popularity.npy \
    --min_count      2 \
    --out_csv        output/results/user_profiles_with_attention.csv	
	
deactivate