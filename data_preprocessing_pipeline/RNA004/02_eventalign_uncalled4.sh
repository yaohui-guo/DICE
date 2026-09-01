#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "Usage: $0 <pod5_input> <aligned_bam> <reference_fasta> <eventalign.txt> [processes]" >&2
    exit 2
fi

POD5_INPUT=$1
ALIGNED_BAM=$2
REFERENCE=$3
EVENTALIGN_OUTPUT=$4
PROCESSES=${5:-8}

if [[ ! -e "$POD5_INPUT" ]]; then
    echo "POD5 input not found: $POD5_INPUT" >&2
    exit 1
fi
if [[ ! -f "$ALIGNED_BAM" ]]; then
    echo "Aligned BAM not found: $ALIGNED_BAM" >&2
    exit 1
fi
if [[ ! -f "$REFERENCE" ]]; then
    echo "Reference FASTA not found: $REFERENCE" >&2
    exit 1
fi
if ! command -v uncalled4 >/dev/null 2>&1; then
    echo "Required command not found: uncalled4" >&2
    exit 1
fi

mkdir -p "$(dirname "$EVENTALIGN_OUTPUT")"

uncalled4 align \
    --reads "$POD5_INPUT" \
    --bam-in "$ALIGNED_BAM" \
    --ref "$REFERENCE" \
    --pore-model rna004_130bps_9mer \
    --flowcell FLO-PRO004RA \
    --kit SQK-RNA004 \
    --eventalign-out "$EVENTALIGN_OUTPUT" \
    -p "$PROCESSES" \
    --rna \
    --min-aln-length 100 \
    --band-width 200 \
    --eventalign-flags "print-read-names,samples,signal-index"

echo "Saved event alignment: $EVENTALIGN_OUTPUT"
