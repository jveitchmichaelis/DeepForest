#!/bin/bash
#SBATCH --job-name=lvd-delayed-unfreeze
#SBATCH --nodes=1
#SBATCH --partition=hpg-b200
#SBATCH --cpus-per-task=16
#SBATCH --mem=512GB
#SBATCH --time=24:00:00
#SBATCH --gpus=4
#SBATCH --ntasks-per-node=4
#SBATCH --output=./slurm_logs/%x-%j.out
#SBATCH --error=./slurm_logs/%x-%j.err

# From the repository root with Comet configured:
#   mkdir -p slurm_logs
#   sbatch src/deepforest/scripts/HPC/dinov3_lvd_delayed_unfreeze_b200.sbatch
set -euo pipefail

source .venv/bin/activate

export COMET_PROJECT=dinov3-lidar
export NCCL_NVLS_ENABLE=0
export PL_GLOBAL_SEED="${PL_GLOBAL_SEED:-0}"

frozen_epochs=3
total_epochs=10
lidar=/blue/ewhite/veitchmichaelisj/deeplidar/output
run_name=$SLURM_JOB_NAME
frozen_name=${run_name}-frozen
log_root=logs/$COMET_PROJECT
run_dir=$log_root/$run_name
frozen_dir=$log_root/$frozen_name

if [[ ! "$run_name" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
  echo "Use a Slurm job name with letters, numbers, dots, underscores or hyphens, starting with a letter or number." >&2
  exit 2
fi

mkdir -p "$log_root"
mkdir "$run_dir"
if ! mkdir "$frozen_dir"; then
  rmdir "$run_dir"
  exit 1
fi
trap 'rmdir "$frozen_dir" "$run_dir" 2>/dev/null || true' EXIT

train=(
  srun --kill-on-bad-exit=1 uv run deepforest --config-name=dinov3-pretrain-lvd train
  --comet "--tag=${GROUP:-lidar-fold0}" "log_root=$log_root"
  "train.csv_file=$lidar/folds/all_annotations_train_fold_0.csv" "train.root_dir=$lidar"
  "validation.csv_file=$lidar/folds/all_annotations_val_fold_0.csv" "validation.root_dir=$lidar"
  "train.scheduler.params.T_max=$total_epochs"
)

"${train[@]}" --experiment-name "$frozen_name" \
  "train.epochs=$frozen_epochs" train.freeze_backbone=True

checkpoint=$frozen_dir/checkpoints/last.ckpt
if [[ ! -s "$checkpoint" ]]; then
  echo "Expected checkpoint at $checkpoint. Check the first phase's Comet logging and Slurm output." >&2
  exit 1
fi

# The resumed epoch limit counts both phases.
"${train[@]}" --experiment-name "$run_name" --resume "$checkpoint" --export-hf \
  "train.epochs=$total_epochs" train.freeze_backbone=False

export_dir=$run_dir/hf_model_last
if [[ ! -f "$export_dir/config.json" ]]; then
  echo "Expected the final Hugging Face export at $export_dir." >&2
  exit 1
fi
printf 'Exported final model to %s\n' "$export_dir"
