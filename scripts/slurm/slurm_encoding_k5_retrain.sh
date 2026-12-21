#!/bin/bash
#SBATCH --job-name=patbinn_k5_retrain
#SBATCH --output=patbinn_k5_retrain_%j.out
#SBATCH --error=patbinn_k5_retrain_%j.err
# Partition/account are intentionally not hardcoded so this runs on any cluster.
# Set them at submit time, e.g.:  SBATCH_PARTITION=gpu sbatch <script>
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#
# Retrain the k=5, 1024-bit baseline of the input-encoding comparison (fold 1,
# router and experts) under exactly the protocol of the k=4, k=6 and canonical
# runs of slurm_encoding_experiments.sh, so that all four rows of the encoding
# table are retrains. Appends one row, label k5_1024, to results/encoding_variants.csv.

set -euo pipefail
WORKDIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
IMAGE_SIF="$WORKDIR/patbinn.sif"
mkdir -p "$WORKDIR/checkpoints/encoding" "$WORKDIR/results" "$WORKDIR/data/vocab"

RUN() { apptainer exec --nv --bind "$WORKDIR":/workspace --pwd /workspace "$IMAGE_SIF" "$@"; }

RUN python3 src/run_encoding_experiment.py \
    --label k5_1024 --k 5 --max_kmers 1024 --fold 1 \
    --vocab_cache data/vocab/kmer_vocab_fold1_k5.json \
    --save_model checkpoints/encoding/k5_1024.pth \
    --out_csv results/encoding_variants.csv
