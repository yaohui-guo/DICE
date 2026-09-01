#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 5 ]]; then
    echo "Usage: $0 <guppy_basecaller> <input_fast5> <output_dir> [config] [num_callers]" >&2
    exit 2
fi

GUPPY_BIN=$1
INPUT_FAST5=$2
OUTPUT_DIR=$3
CONFIG=${4:-rna_r9.4.1_70bps_hac.cfg}
NUM_CALLERS=${5:-8}

if [[ ! -x "$GUPPY_BIN" ]]; then
    echo "Guppy executable not found: $GUPPY_BIN" >&2
    exit 1
fi
if [[ ! -d "$INPUT_FAST5" ]]; then
    echo "FAST5 directory not found: $INPUT_FAST5" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

"$GUPPY_BIN" \
    --input_path "$INPUT_FAST5" \
    --save_path "$OUTPUT_DIR" \
    --config "$CONFIG" \
    --recursive \
    --fast5_out \
    --num_callers "$NUM_CALLERS"
