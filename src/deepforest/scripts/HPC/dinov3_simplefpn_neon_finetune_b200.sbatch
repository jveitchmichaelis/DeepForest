#!/bin/bash
#SBATCH --job-name=dinov3-simplefpn-neon
#SBATCH --nodes=1
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=16
#SBATCH --mem=256GB
#SBATCH --time=01:00:00
#SBATCH --gpus=4
#SBATCH --ntasks-per-node=4
#SBATCH --output=./slurm_logs/%x-%j.out
#SBATCH --error=./slurm_logs/%x-%j.err

# NEON supervised finetune (20 epochs, unfrozen LVD ViT-L/16 + AdamW diff LR)
# starting from a lidar-pretrained dinov3-simplefpn Hugging Face export.
# Takes ~10-15 min on 4x B200.
#
# Usage from repository root:
#   # 1) Pass an explicit hf_model_last / hf_model directory:
#   sbatch --job-name=simplefpn-neon-from-frozen \
#     src/deepforest/scripts/HPC/dinov3_simplefpn_neon_finetune_b200.sbatch \
#     model.name=logs/dinov3-lidar/dinov3-simplefpn-lidar/hf_model_last
#
#   # 2) Or auto-pick newest hf_model_last under PRETRAIN_DIR (useful with --dependency=afterok:<jobid>):
#   PRETRAIN_DIR=logs/dinov3-lidar/dinov3-simplefpn-unfrozen \
#     sbatch --dependency=afterok:<JOBID> --job-name=simplefpn-neon-from-unfrozen \
#     src/deepforest/scripts/HPC/dinov3_simplefpn_neon_finetune_b200.sbatch
#
# Override seed via PL_GLOBAL_SEED=0|1|2, export via PRETRAIN_EXPORT=hf_model|hf_model_last.
set -euo pipefail

source .venv/bin/activate

# DDP hangs at NCCL init on B200 nodes unless NVLS is disabled.
export NCCL_NVLS_ENABLE=0
export COMET_PROJECT="${COMET_PROJECT:-dinov3-lidar}"
export PL_GLOBAL_SEED="${PL_GLOBAL_SEED:-0}"

epochs="${EPOCHS:-20}"
neon_csv_dir="${NEON_CSV_DIR:-/home/veitchmichaelisj/code/milliontrees_transformers/data/cv_splits}"
neon_images="${NEON_IMAGES:-/orange/ewhite/DeepForest/NEON_benchmark/images}"
log_root="logs/$COMET_PROJECT"
mkdir -p "$log_root"

if [[ -n "${PRETRAIN_DIR:-}" ]]; then
  export_name="${PRETRAIN_EXPORT:-hf_model_last}"
  hf_model=$(find "$PRETRAIN_DIR" -type d -name "$export_name" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
  if [[ -z "$hf_model" ]]; then
    echo "No $export_name folder found under $PRETRAIN_DIR" >&2
    exit 1
  fi
  echo "Fine-tuning from $hf_model"
  set -- "model.name=$hf_model" "$@"
fi

srun --kill-on-bad-exit=1 uv run deepforest --config-name=dinov3_pretrain train \
  --comet \
  --experiment-name "$SLURM_JOB_NAME" \
  --tag "${TAG:-simplefpn-neon-finetune}" \
  --export-hf \
  "log_root=$log_root" \
  "train.csv_file=$neon_csv_dir/train_cleaned.csv" \
  "train.root_dir=$neon_images" \
  "train.validate_coordinates=False" \
  "validation.csv_file=$neon_csv_dir/test_cleaned.csv" \
  "validation.root_dir=$neon_images" \
  "validation.validate_coordinates=False" \
  "train.freeze_backbone=False" \
  "train.lr=1e-4" \
  "train.backbone_lr=1e-5" \
  "train.epochs=$epochs" \
  "train.scheduler.params.T_max=$epochs" \
  "$@"
