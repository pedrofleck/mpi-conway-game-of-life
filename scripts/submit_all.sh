#!/bin/bash
set -euo pipefail

mkdir -p results/raw results/logs

CASES="${CASES:-2048:500 4096:500 8192:500 16384:200}"
REPS="${REPS:-5}"
MPI_VERSIONS="${MPI_VERSIONS:-mpi_ai mpi_opt}"

echo "Submetendo experimentos na partição hype (CASES='$CASES', REPS=$REPS)..."

# Job 1: Baseline sequencial + MPI em 1 único nó (até 20 núcleos físicos)
sbatch \
    --job-name=gol_1node \
    --partition=hype \
    --nodes=1 \
    --ntasks-per-node=20 \
    --exclusive \
    --time=02:00:00 \
    --export=ALL,TAG=1node,VERSIONS="seq ${MPI_VERSIONS}",PROCS_LIST="1 2 4 8 16 20",CASES="$CASES",REPS="$REPS" \
    scripts/run_bench.slurm

# Job 2: MPI em 2 nós (até 40 núcleos físicos, 20 por nó)
sbatch \
    --job-name=gol_2nodes \
    --partition=hype \
    --nodes=2 \
    --ntasks-per-node=20 \
    --exclusive \
    --time=01:30:00 \
    --export=ALL,TAG=2nodes,VERSIONS="${MPI_VERSIONS}",PROCS_LIST="2 4 8 16 20 32 40",CASES="$CASES",REPS="$REPS" \
    scripts/run_bench.slurm

# Job 3: MPI em 4 nós (até 80 núcleos físicos, 20 por nó)
sbatch \
    --job-name=gol_4nodes \
    --partition=hype \
    --nodes=4 \
    --ntasks-per-node=20 \
    --exclusive \
    --time=01:30:00 \
    --export=ALL,TAG=4nodes,VERSIONS="${MPI_VERSIONS}",PROCS_LIST="4 8 16 32 64 80",CASES="$CASES",REPS="$REPS" \
    scripts/run_bench.slurm

echo "Jobs submetidos. Acompanhe a fila com: squeue -u $USER"