# Training-data preprocessing

This directory contains the main preprocessing workflows used to create DICE
training HDF5 files. RNA002 and RNA004 are kept as separate pipelines because
they use different raw-data formats and alignment tools.

Run the commands below from the root of the downloaded DICE repository.

Both chemistries use the same median/MAD signal-normalization principle and
parameters. The implementations differ only in where the normalization
statistics are obtained: RNA002 reads the median and MAD values stored by
Taiyaki as `shift_frompA` and `scale_frompA`, whereas RNA004 calculates the
corresponding values directly from the POD5 signal during eventalign
conversion.

## RNA002

RNA002 preprocessing follows this sequence:

1. `data_preprocessing_pipeline/RNA002/01_basecall_guppy.sh`: FAST5
   basecalling with Guppy.
2. `data_preprocessing_pipeline/RNA002/02_align_minimap2.sh`: transcriptome
   alignment with minimap2.
3. `data_preprocessing_pipeline/RNA002/03_prepare_taiyaki.sh`: Taiyaki
   signal-to-reference mapping.
4. `data_preprocessing_pipeline/RNA002/04_create_training_hdf5.sh`:
   fixed-length DICE training chunks.

Run each script without arguments to print its usage. The final step applies
the median/MAD normalization using the RNA002 Taiyaki `shift_frompA` and
`scale_frompA` values. The optional high-confidence m6A labeling workflow is
documented in `data_preprocessing_pipeline/RNA002/README.md`.

## RNA004

RNA004 preprocessing follows this sequence:

1. `data_preprocessing_pipeline/RNA004/01_basecall_and_align.sh`: POD5
   basecalling with Dorado followed by minimap2 alignment while preserving move
   tags.
2. `data_preprocessing_pipeline/RNA004/02_eventalign_uncalled4.sh`: UNCALLED4
   event alignment.
3. `data_preprocessing_pipeline/RNA004/03_eventalign_to_hdf5.sh`: conversion to
   read-level HDF5, with an optional m6A-site table.
4. `data_preprocessing_pipeline/RNA004/04_create_training_hdf5.sh`:
   fixed-length DICE training chunks.

RNA004 applies the same median/MAD normalization during eventalign conversion
and is not normalized again during chunk generation.

The chunk generator writes one HDF5 file per run. Prepare training and
validation files in separate runs using the corresponding independent input
sets; it does not perform an implicit random split.
