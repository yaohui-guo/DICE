#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 || $# -gt 7 ]]; then
    echo "Usage: $0 <dorado> <model> <pod5_input> <reference_fasta> <output_dir> [threads] [device]" >&2
    exit 2
fi

DORADO=$1
MODEL=$2
POD5_INPUT=$3
REFERENCE=$4
OUTPUT_DIR=$5
THREADS=${6:-32}
DEVICE=${7:-cuda:all}

if [[ ! -x "$DORADO" ]]; then
    echo "Dorado executable not found: $DORADO" >&2
    exit 1
fi
if [[ ! -e "$POD5_INPUT" ]]; then
    echo "POD5 input not found: $POD5_INPUT" >&2
    exit 1
fi
if [[ ! -f "$REFERENCE" ]]; then
    echo "Reference FASTA not found: $REFERENCE" >&2
    exit 1
fi
for command in minimap2 samtools; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "Required command not found: $command" >&2
        exit 1
    fi
done

mkdir -p "$OUTPUT_DIR"
MOVES_BAM="$OUTPUT_DIR/basecalls_with_moves.bam"
ALIGNED_BAM="$OUTPUT_DIR/primary.sorted.bam"

if [[ -d "$POD5_INPUT" ]]; then
    if ! command -v pod5 >/dev/null 2>&1; then
        echo "Required command not found for directory input: pod5" >&2
        exit 1
    fi
    mapfile -d '' -t POD5_FILES < <(
        find "$POD5_INPUT" -type f -name '*.pod5' -print0 | sort -z
    )
    if [[ ${#POD5_FILES[@]} -eq 0 ]]; then
        echo "No POD5 files found under: $POD5_INPUT" >&2
        exit 1
    fi
    MERGED_POD5="$OUTPUT_DIR/merged.pod5"
    pod5 merge "${POD5_FILES[@]}" -o "$MERGED_POD5"
    POD5_FILE=$MERGED_POD5
else
    POD5_FILE=$POD5_INPUT
fi

"$DORADO" basecaller \
    --device "$DEVICE" \
    "$MODEL" \
    "$POD5_FILE" \
    --emit-moves \
    > "$MOVES_BAM"

if [[ ! -s "$MOVES_BAM" ]]; then
    echo "Dorado produced an empty BAM: $MOVES_BAM" >&2
    exit 1
fi

samtools fastq -T '*' "$MOVES_BAM" \
    | minimap2 \
        -ax map-ont \
        -m 30 \
        --secondary=no \
        -y \
        --MD \
        -t "$THREADS" \
        "$REFERENCE" - \
    | samtools view -h -F 2308 -q 10 - \
    | samtools sort -@ "$THREADS" -o "$ALIGNED_BAM"

samtools index "$ALIGNED_BAM"
FIRST_ALIGNMENT=$(samtools view "$ALIGNED_BAM" | head -n 1 || true)
if [[ "$FIRST_ALIGNMENT" != *"mv:B"* ]]; then
    echo "Move tags were not found in the aligned BAM" >&2
    exit 1
fi

echo "Saved Dorado BAM: $MOVES_BAM"
echo "Saved aligned BAM: $ALIGNED_BAM"
echo "POD5 used downstream: $POD5_FILE"
