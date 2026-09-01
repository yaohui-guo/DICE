"""Calculate mismatch rates from SAM alignments."""

import re
import sys

def calculate_mismatch_rate(sam_lines):
    total_aligned_length = 0
    total_mismatches = 0

    for line in sam_lines:
        if line.startswith('@'):  # Skip header lines
            continue
        parts = line.strip().split()
        cigar_string = parts[5]
        tags = parts[11:]

        # Extract NM tag (edit distance)
        nm_tag_value = next((int(tag.split(':')[2]) for tag in tags if tag.startswith('NM:i:')), None)
        if nm_tag_value is not None:
            # Parse CIGAR string using regular expressions
            matches = re.findall(r'(\d+)([MIDNSHPX=])', cigar_string)
            for length, operation in matches:
                length = int(length)
                if operation in ['M', 'I', 'D']:  # 'M' for match/mismatch, 'I' for insertion, 'D' for deletion
                    total_aligned_length += length
            total_mismatches += nm_tag_value

    if total_aligned_length == 0:
        return 0.0
    mismatch_rate = (total_mismatches / total_aligned_length) * 100
    return mismatch_rate

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python script.py <path_to_sam_file>")
        sys.exit(1)
    sam_file_path = sys.argv[1]
    try:
        with open(sam_file_path, 'r') as file:
            sam_lines = file.readlines()
        mismatch_rate = calculate_mismatch_rate(sam_lines)
        print(f"Mismatch Rate: {mismatch_rate:.2f}%")
    except Exception as e:
        print(f"An error occurred: {e}")
