#!/bin/bash
#SBATCH --job-name=latent-bridge-v100-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=outputs/slurm_%j.out
#SBATCH --error=outputs/slurm_%j.err

set -euo pipefail

# Strict offline & headless EGL configuration for compute nodes without internet
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

# Portable path overrides (customize per cluster scratch/project filesystem)
export LATENT_BRIDGE_ROOT="${LATENT_BRIDGE_ROOT:-$PWD}"
export LATENT_BRIDGE_CACHE_ROOT="${LATENT_BRIDGE_CACHE_ROOT:-$LATENT_BRIDGE_ROOT/cache}"
export LATENT_BRIDGE_CHECKPOINT_ROOT="${LATENT_BRIDGE_CHECKPOINT_ROOT:-$LATENT_BRIDGE_ROOT/checkpoints}"
export LATENT_BRIDGE_OUTPUT_ROOT="${LATENT_BRIDGE_OUTPUT_ROOT:-$LATENT_BRIDGE_ROOT/outputs}"

cd "$LATENT_BRIDGE_ROOT"

# 1. Fail-closed preflight verification for V100 (sm_70)
python -m latent_bridge_bench.cli.check_environment --strict --profile v100_cluster

# 2. Run closed-loop LIBERO-Goal evaluation strictly offline
python -m latent_bridge_bench.cli.eval_libero \
  --experiment configs/experiments/libero_goal_10tasks.yaml \
  --hardware v100_cluster \
  --offline
