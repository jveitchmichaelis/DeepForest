#!/bin/bash
#SBATCH --job-name=dinov3-simplefpn-lidar
#SBATCH --nodes=1
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=16
#SBATCH --mem=512GB
#SBATCH --time=24:00:00
#SBATCH --gpus=4
#SBATCH --ntasks-per-node=4
#SBATCH --output=./slurm_logs/%x-%j.out
#SBATCH --error=./slurm_logs/%x-%j.err

# Lidar fold-0 pretrain on dinov3-simplefpn (10 epochs, frozen LVD ViT-L/16,
# AdamW + ViTDet SimpleFeaturePyramid + size_divisible=64) for direct comparison
# against steady_archway_4101.
#
# Usage from repository root:
#   mkdir -p slurm_logs
#   sbatch src/deepforest/scripts/HPC/dinov3_simplefpn_lidar_pretrain_b200.sbatch
#
# Extra args are forwarded as Hydra overrides, e.g.:
#   sbatch src/deepforest/scripts/HPC/dinov3_simplefpn_lidar_pretrain_b200.sbatch \
#     model.name=facebook/dinov3-vitl16-pretrain-sat493m
set -euo pipefail

source .venv/bin/activate

# DDP hangs at NCCL init on B200 nodes unless NVLS is disabled.
export NCCL_NVLS_ENABLE=0
export COMET_PROJECT="${COMET_PROJECT:-dinov3-lidar}"
export PL_GLOBAL_SEED="${PL_GLOBAL_SEED:-0}"

epochs="${EPOCHS:-10}"
lidar="${LIDAR_DIR:-/blue/ewhite/veitchmichaelisj/deeplidar/output}"
log_root="logs/$COMET_PROJECT"
mkdir -p "$log_root"

srun --kill-on-bad-exit=1 uv run deepforest --config-name=dinov3_pretrain train \
  --comet \
  --experiment-name "$SLURM_JOB_NAME" \
  --tag "${TAG:-simplefpn-lidar-fold0}" \
  --export-hf \
  "log_root=$log_root" \
  "train.csv_file=$lidar/folds/all_annotations_train_fold_0.csv" \
  "train.root_dir=$lidar" \
  "validation.csv_file=$lidar/folds/all_annotations_val_fold_0.csv" \
  "validation.root_dir=$lidar" \
  "train.epochs=$epochs" \
  "train.scheduler.params.T_max=$epochs" \
  "$@"
