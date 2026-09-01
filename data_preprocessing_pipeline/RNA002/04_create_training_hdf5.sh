#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 <taiyaki_mapped_reads.hdf5> <output.hdf5> [seed]" >&2
    exit 2
fi

INPUT_HDF5=$1
OUTPUT_HDF5=$2
SEED=${3:-}
PIPELINE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

COMMAND=(
    python "$PIPELINE_DIR/create_training_hdf5.py"
    --rna RNA002
    --input "$INPUT_HDF5"
    --output "$OUTPUT_HDF5"
    --sequence-length 4096
    --random-start 1024
    --minimum-samples-per-base 20
    --maximum-samples-per-base 70
)
if [[ -n "$SEED" ]]; then
    COMMAND+=(--seed "$SEED")
fi

"${COMMAND[@]}"
