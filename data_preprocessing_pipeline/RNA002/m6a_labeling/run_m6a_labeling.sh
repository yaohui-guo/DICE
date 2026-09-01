#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "Usage: $0 <taiyaki_hdf5_or_directory> <transcript_reference.fasta>" >&2
    echo "          <m6a_sites.tsv> <output_directory> [threads]" >&2
    exit 2
fi

INPUT_HDF5=$1
TRANSCRIPT_REFERENCE=$2
M6A_TABLE=$3
OUTPUT_DIR=$4
THREADS=${5:-8}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if [[ ! -e "$INPUT_HDF5" ]]; then
    echo "Taiyaki HDF5 input not found: $INPUT_HDF5" >&2
    exit 1
fi
if [[ ! -f "$TRANSCRIPT_REFERENCE" ]]; then
    echo "Transcript reference not found: $TRANSCRIPT_REFERENCE" >&2
    exit 1
fi
if [[ ! -f "$M6A_TABLE" ]]; then
    echo "m6A table not found: $M6A_TABLE" >&2
    exit 1
fi
if [[ "$THREADS" -lt 1 ]]; then
    echo "Threads must be positive" >&2
    exit 1
fi
if ! command -v minimap2 >/dev/null 2>&1; then
    echo "Required command not found: minimap2" >&2
    exit 1
fi

if [[ -f "$INPUT_HDF5" ]]; then
    HDF5_FILES=("$INPUT_HDF5")
else
    mapfile -d '' -t HDF5_FILES < <(
        find "$INPUT_HDF5" -type f \
            \( -name '*.hdf5' -o -name '*.h5' \) -print0 | sort -z
    )
fi
if [[ ${#HDF5_FILES[@]} -eq 0 ]]; then
    echo "No HDF5 files found under: $INPUT_HDF5" >&2
    exit 1
fi

SHARD_ROOT="$OUTPUT_DIR/shards"
mkdir -p "$SHARD_ROOT"

for index in "${!HDF5_FILES[@]}"; do
    printf -v SHARD_ID '%05d' "$index"
    SHARD_DIR="$SHARD_ROOT/$SHARD_ID"
    FASTA="$SHARD_DIR/read_references.fasta"
    ALIGNMENT="$SHARD_DIR/transcript_alignment.sam"
    LABELED_HDF5="$SHARD_DIR/m_labeled_reads.hdf5"
    mkdir -p "$SHARD_DIR"

    echo "[$((index + 1))/${#HDF5_FILES[@]}] ${HDF5_FILES[$index]}"
    python "$SCRIPT_DIR/export_reference_fasta.py" \
        --input "${HDF5_FILES[$index]}" \
        --output "$FASTA" \
        --workers "$THREADS" \
        --reverse

    minimap2 \
        -ax map-ont \
        --for-only \
        --secondary=no \
        -t "$THREADS" \
        "$TRANSCRIPT_REFERENCE" \
        "$FASTA" \
        > "$ALIGNMENT"

    python "$SCRIPT_DIR/label_m6a_hdf5.py" \
        --input-hdf5 "${HDF5_FILES[$index]}" \
        --alignment "$ALIGNMENT" \
        --m6a-table "$M6A_TABLE" \
        --output "$LABELED_HDF5" \
        --query-is-reversed \
        --transcript-column 4 \
        --position-column 5 \
        --position-offset -1
done

FINAL_OUTPUT="$OUTPUT_DIR/rna002_m_labeled_reads.hdf5"
python "$SCRIPT_DIR/merge_labeled_hdf5.py" \
    --input "$SHARD_ROOT" \
    --output "$FINAL_OUTPUT"

echo "Saved merged RNA002 M-labeled reads: $FINAL_OUTPUT"
