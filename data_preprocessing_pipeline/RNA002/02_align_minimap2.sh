#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 <reference_fasta> <guppy_output_dir> <output_dir> [threads]" >&2
    exit 2
fi

REFERENCE=$1
GUPPY_OUTPUT=$2
OUTPUT_DIR=$3
THREADS=${4:-32}

if [[ ! -f "$REFERENCE" ]]; then
    echo "Reference FASTA not found: $REFERENCE" >&2
    exit 1
fi
if [[ ! -d "$GUPPY_OUTPUT/pass" ]]; then
    echo "Guppy pass directory not found: $GUPPY_OUTPUT/pass" >&2
    exit 1
fi
for command in minimap2 samtools; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "Required command not found: $command" >&2
        exit 1
    fi
done

mapfile -d '' -t FASTQ_FILES < <(
    find "$GUPPY_OUTPUT/pass" -type f -name '*.fastq' -print0 | sort -z
)
if [[ ${#FASTQ_FILES[@]} -eq 0 ]]; then
    echo "No FASTQ files found under: $GUPPY_OUTPUT/pass" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
SORTED_BAM="$OUTPUT_DIR/pass_basecalls.sorted.bam"

minimap2 \
    -I 16G \
    -x map-ont \
    -t "$THREADS" \
    -a \
    --secondary=no \
    "$REFERENCE" \
    "${FASTQ_FILES[@]}" \
    | samtools view -b - \
    | samtools sort -@ "$THREADS" -o "$SORTED_BAM"

samtools index "$SORTED_BAM"
samtools stats "$SORTED_BAM" > "$OUTPUT_DIR/pass_stats.txt"
samtools flagstat "$SORTED_BAM" > "$OUTPUT_DIR/pass_flagstat.txt"

echo "Saved aligned BAM: $SORTED_BAM"
