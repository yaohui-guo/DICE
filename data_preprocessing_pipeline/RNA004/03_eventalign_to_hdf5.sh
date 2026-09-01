#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 <eventalign.txt> <pod5_input> <output.hdf5> [m6a_sites.tsv]" >&2
    exit 2
fi

EVENTALIGN=$1
POD5_INPUT=$2
OUTPUT_HDF5=$3
M6A_TABLE=${4:-}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

COMMAND=(
    python "$SCRIPT_DIR/eventalign_to_hdf5.py"
    --input "$EVENTALIGN"
    --pod5 "$POD5_INPUT"
    --output "$OUTPUT_HDF5"
)
if [[ -n "$M6A_TABLE" ]]; then
    COMMAND+=(--m6a-table "$M6A_TABLE")
fi

"${COMMAND[@]}"
