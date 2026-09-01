# DICE m6A sites

This directory contains the m6A sites identified by DICE in HEK293T, HeLa,
and mESC direct RNA sequencing data generated with RNA002 or RNA004 chemistry.
Human sites use the GRCh38 primary assembly, and mouse sites use the GRCm38
primary assembly.

## Files


| Chemistry | Cell line | File                               | Sites  |
| --------- | --------- | ---------------------------------- | ------ |
| RNA002    | HEK293T   | `002/HEK293T_rna002_m6a_sites.tsv` | 4,820  |
| RNA002    | HeLa      | `002/HeLa_rna002_m6a_sites.tsv`    | 4,865  |
| RNA002    | mESC      | `002/mESC_rna002_m6a_sites.tsv`    | 5,908  |
| RNA004    | HEK293T   | `004/HEK293T_rna004_m6a_sites.tsv` | 13,810 |
| RNA004    | HeLa      | `004/HeLa_rna004_m6a_sites.tsv`    | 6,850  |
| RNA004    | mESC      | `004/mESC_rna004_m6a_sites.tsv`    | 5,942  |




## TSV format

Each tab-separated file has no header and contains the following five columns:


| Column | Field        | Description                                          |
| ------ | ------------ | ---------------------------------------------------- |
| 1      | `chrom`      | Reference chromosome                                 |
| 2      | `chromStart` | Zero-based, inclusive site start                     |
| 3      | `chromEnd`   | Zero-based, exclusive site end                       |
| 4      | `name`       | One-based site identifier in `chrom:position` format |
| 5      | `strand`     | Genomic strand (`+` or `-`)                          |


For example:

```text
chr1    1014146    1014147    chr1:1014147    +
```
