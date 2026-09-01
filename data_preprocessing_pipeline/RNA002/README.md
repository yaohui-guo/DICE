# RNA002 preprocessing

The four numbered shell scripts in this directory implement the main RNA002
workflow from FAST5 input to a DICE training HDF5 file. RNA002 uses the
Taiyaki `shift_frompA` and `scale_frompA` values for the same median/MAD
normalization applied by the RNA004 workflow.

Run the following commands from the root of the downloaded DICE repository.

## Optional m6A labeling

Taiyaki mapped-read HDF5 files contain canonical reference labels. To create
RNA002 training reads with m6A labels, run the optional workflow after
`03_prepare_taiyaki.sh`:

This optional workflow requires Python 3.9 or later with `h5py`, `numpy`, and
`pysam`, together with a working `minimap2` executable.

```bash
data_preprocessing_pipeline/RNA002/m6a_labeling/run_m6a_labeling.sh \
    /path/to/taiyaki_mapped_reads.hdf5 \
    /path/to/transcript_reference.fasta \
    /path/to/high_confidence_m6a_sites.tsv \
    /path/to/m6a_labeling_output \
    32
```

The input may be one Taiyaki HDF5 file or a directory of HDF5 shards. The
workflow performs the following operations:

1. Convert each read's Taiyaki `Reference` array to FASTA and reverse the
   sequence without complementing it, restoring the transcript-reference
   orientation used by this workflow.
2. Align the read-reference FASTA to the transcriptome with forward-only
   minimap2 alignment.
3. Project high-confidence transcript m6A positions through the alignment to
   the original HDF5 reference indices.
4. Require both the aligned query base and the original HDF5 base to be A,
   then change the HDF5 code from `A=0` to `M=4`.
5. Keep reads containing at least one validated M site and merge all input
   shards into `rna002_m_labeled_reads.hdf5`.

By default, the m6A table is interpreted as tab-delimited with one header row,
the transcript identifier in column 4, and the transcript position in column
5. Columns are counted from one. A position offset of `-1` converts the
one-based table coordinate to the zero-based transcript coordinate used by
SAM. These settings are explicit options of `label_m6a_hdf5.py` if a different
table layout is used.

Create fixed-length training chunks from the labeled reads with:

```bash
data_preprocessing_pipeline/RNA002/04_create_training_hdf5.sh \
    /path/to/m6a_labeling_output/rna002_m_labeled_reads.hdf5 \
    /path/to/train_m.hdf5 \
    2026
```

The optional third argument, `2026`, is the random seed used for reproducible
read ordering and initial chunk offsets.

During chunk generation, reference codes are shifted by one for CTC, so
`M=4` becomes the final DICE training label `M=5`. This optional workflow does
not perform a train/validation split.
