#!/bin/bash
#SBATCH --job-name=gr_bench_array
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-9              # 10 seeds in parallel
#SBATCH --output=hpc/logs/%x_%A_%a.out
#SBATCH --error=hpc/logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_ABDN_EMAIL@abdn.ac.uk

# Array job: each task runs with a different random seed
# Results are combined after all tasks complete

SEED=$((42 + SLURM_ARRAY_TASK_ID * 100))
OUTPUT_DIR="results_hpc/seed_${SEED}"

echo "Array task: $SLURM_ARRAY_TASK_ID  Seed: $SEED"

module load python/3.10.4
cd $SLURM_SUBMIT_DIR
source venv/bin/activate

mkdir -p $OUTPUT_DIR/plots $OUTPUT_DIR/tables

python hpc/run_hpc_benchmark.py \
    --n_episodes 50 \
    --n_training 10000 \
    --seed $SEED \
    --output_dir $OUTPUT_DIR

echo "Seed $SEED complete"