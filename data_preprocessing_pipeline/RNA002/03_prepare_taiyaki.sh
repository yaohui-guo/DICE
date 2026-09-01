#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 8 || $# -gt 9 ]]; then
    echo "Usage: $0 <generate_per_read_params.py> <get_refs_from_sam.py>" >&2
    echo "          <prepare_mapped_reads.py> <basecalled_fast5_dir>" >&2
    echo "          <reference_fasta> <aligned_bam> <taiyaki_model>" >&2
    echo "          <output_dir> [jobs]" >&2
    exit 2
fi

GENERATE_PARAMS=$1
GET_REFERENCES=$2
PREPARE_READS=$3
BASECALLED_FAST5=$4
REFERENCE=$5
ALIGNED_BAM=$6
TAIYAKI_MODEL=$7
OUTPUT_DIR=$8
JOBS=${9:-8}
MINIMUM_COVERAGE=0.8

for file in \
    "$GENERATE_PARAMS" \
    "$GET_REFERENCES" \
    "$PREPARE_READS" \
    "$REFERENCE" \
    "$ALIGNED_BAM" \
    "$TAIYAKI_MODEL"; do
    if [[ ! -f "$file" ]]; then
        echo "Required file not found: $file" >&2
        exit 1
    fi
done
for executable in "$GENERATE_PARAMS" "$GET_REFERENCES" "$PREPARE_READS"; do
    if [[ ! -x "$executable" ]]; then
        echo "Taiyaki command is not executable: $executable" >&2
        exit 1
    fi
done
if [[ ! -d "$BASECALLED_FAST5" ]]; then
    echo "Basecalled FAST5 directory not found: $BASECALLED_FAST5" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
PER_READ_PARAMS="$OUTPUT_DIR/per_read_params.tsv"
EXTRACTED_REFERENCES="$OUTPUT_DIR/extracted_references.fasta"
MAPPED_READS="$OUTPUT_DIR/taiyaki_mapped_reads.hdf5"

"$GENERATE_PARAMS" \
    --jobs "$JOBS" \
    "$BASECALLED_FAST5" \
    --output "$PER_READ_PARAMS"

"$GET_REFERENCES" \
    "$REFERENCE" \
    "$ALIGNED_BAM" \
    --min_coverage "$MINIMUM_COVERAGE" \
    --reverse \
    > "$EXTRACTED_REFERENCES"

"$PREPARE_READS" \
    --jobs "$JOBS" \
    "$BASECALLED_FAST5" \
    "$PER_READ_PARAMS" \
    "$MAPPED_READS" \
    "$TAIYAKI_MODEL" \
    "$EXTRACTED_REFERENCES"

echo "Saved Taiyaki mapped reads: $MAPPED_READS"
