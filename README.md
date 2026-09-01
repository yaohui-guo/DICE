# DICE: A Dual-head Framework for Canonical Basecalling and Single-Molecule m6A Detection from Direct RNA Sequencing

DICE simultaneously performs canonical basecalling and high-accuracy single-molecule m6A detection from direct RNA sequencing signals.

### HeLa RNA002

![HeLa RNA002 ROC and AUPR comparison](Figure/rna002_hela_readlevel_roc_pr_comparison.png)

### HeLa RNA004

![HeLa RNA004 ROC and AUPR comparison](Figure/rna004_hela_readlevel_roc_pr_comparison.png)

## Installation

Python 3.9 is recommended.

### Download DICE

Clone the repository from GitHub and enter the repository root directory:

```bash
git clone https://github.com/yaohui-guo/DICE.git
cd DICE
```

All commands below assume that the current working directory is the downloaded
`DICE` directory. If DICE was downloaded to another location, replace
`/path/to/DICE` with its actual location. For example, the basecalling script
can also be run as `python /path/to/DICE/code/basecall.py` from another
directory.

### 1. Recommended installation

First create and activate a clean Conda environment:

```bash
conda create -n DICE python=3.9 pip -y
conda activate DICE
pip install --upgrade pip
```

Install a CUDA-enabled PyTorch build appropriate for the server, followed by
the basecalling packages:

```bash
pip install "torch>=2.6,<3"
pip install -r requirements.txt
```

The project uses compatible version ranges instead of requiring one exact
build. The supported ranges are:

| Package | Supported range |
|---|---:|
| Python | 3.9 |
| PyTorch | 2.6 or newer, below 3.0 |
| NumPy | 1.26 or newer, below 3.0 |
| h5py | 3.10 or newer, below 4.0 |
| POD5 | 0.3.35 or newer, below 0.4 |
| fast-ctc-decode | 0.3.5 or newer, below 0.4 |
| vbz-h5py-plugin | 1.0 or newer, below 2.0 |
| parasail (training) | 1.3 or newer, below 2.0 |
| TensorBoard (training) | 2.15 or newer, below 3.0 |
| Matplotlib (training) | 3.8 or newer, below 4.0 |

The packages below are only required for training and are not needed for
basecalling. Compatible version ranges are used instead of exact versions:

```bash
pip install \
  "parasail>=1.3,<2" "tensorboard>=2.15,<3" \
  "matplotlib>=3.8,<4"
```

For example, one successful installation resolved to parasail 1.3.4,
TensorBoard 2.21.0, and Matplotlib 3.9.4. Other versions within the ranges
above can also be used.

### 2. Optional one-command environment

As an alternative, the non-PyTorch prediction and training dependencies can be
created from `environment.yml`, followed by installation of a CUDA-enabled
PyTorch build appropriate for the server:

```bash
conda env create -f environment.yml
conda activate DICE
pip install "torch>=2.6,<3"
```

This is optional. Use the recommended step-by-step installation above if the
Conda environment solver or a package channel is unavailable on the server.

GPU execution is the default for both basecalling and training. Verify that the
current process can access an allocated GPU before running:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No visible GPU')"
```

`torch.cuda.is_available()` must print `True`. A CUDA-enabled PyTorch package
alone is not sufficient: on a cluster, run the check inside an allocated GPU
job. Use `--cpu` only when CPU execution is intentionally required.

## Basecalling

### 1. Run basecalling

Use `--rna RNA002` or `--rna RNA004` to select the corresponding RNA
chemistry.

```bash
python code/basecall.py \
  --rna RNA002 \
  --input /path/to/reads.fast5 \
  --output result.fasta \
  --m_threshold 0.5 \
  --batch_size 512 \
  --beam_size 10 \
  --max_beam_size 30 \
  --reverse \
  --fast
```

RNA004 works the same way and accepts POD5 or FAST5 input:

```bash
python code/basecall.py \
  --rna RNA004 \
  --input /path/to/reads.pod5 \
  --output result.fasta \
  --m_threshold 0.5 \
  --batch_size 512 \
  --beam_size 10 \
  --max_beam_size 30 \
  --reverse \
  --fast
```

Replace `/path/to/reads.fast5` or `/path/to/reads.pod5` with the path to the
user's own FAST5/POD5 file or directory. Relative output paths are written
under the current directory; an absolute output path may be used instead.

### 2. Output files

DICE produces two output files for each basecalling run:

1. **FASTA output**: the file specified by `--output`. It contains one decoded
   sequence for each read. Every decoded A site is evaluated by the m6A head.
   When its m6A probability is greater than `--m_threshold`, that A is written
   as `M` in the FASTA sequence. The default threshold is `0.5`.
2. **A-site probability output**: a tab-separated file containing the m6A
   probability for every evaluated A site in every read. By default, it is
   written next to the FASTA file as `<output_basename>.a_m_probs.tsv`. A custom
   path can be specified with `--a-m-probs-out`.

The probability file contains three columns:

```text
read_id    a_ordinal    m_prob
```

- `read_id`: read identifier.
- `a_ordinal`: one-based order of the evaluated A site within that read.
- `m_prob`: predicted probability that the A site is m6A.

For example, `--output result.fasta` produces:

```text
result.fasta
result.a_m_probs.tsv
```

### 3. Test with the bundled ModiDec data

We provide small ModiDec test datasets for RNA002 and RNA004. Use the commands
below to test DICE on the bundled data:

```bash
python code/basecall.py --rna RNA002 --modidec --output modidec_002.fasta --fast
python code/basecall.py --rna RNA004 --modidec --output modidec_004.fasta --fast
```

## Training

Training supports three stages:

1. Train the ACTG backbone and head; freeze the M branch.
2. Freeze ACTG and train the M branch.
3. Freeze the backbone and jointly train the ACTG and M heads.

Training reads prepared HDF5 datasets rather than raw POD5/FAST5 files. The
included `train/train.hdf5` and `train/val.hdf5` are small RNA002 datasets for
testing the retraining workflow. `--eval_dir` accepts either one validation
HDF5 file or a directory containing multiple validation HDF5 files.

After downloading the repository, change to the `DICE` directory. The
following example uses the included RNA002 datasets and `model/RNA_002.tar` to
test Stage 3 retraining:

```bash
cd /path/to/DICE

python code/train.py \
  --train_path train/train.hdf5 \
  --eval_dir train/val.hdf5 \
  --output_path retrain/RNA002 \
  --stage 3 \
  --restore model/RNA_002.tar \
  --start_epoch 0 \
  --epochs 6 \
  --batch_size 128 \
  --eval_batch_size 128 \
  --lr 0.000005 \
  --lr_gamma 0.95 \
  --eval_freq 2 \
  --num_workers 16 \
  --print_freq 5000 \
  --lambda_m 0.2 \
  --lambda_actg_stage3 1.0 \
  --m_pos_weight 9.0 \
  --anchor_loss focal \
  --anchor_focal_gamma 2.0 \
  --eval_M
```

In this example, `--start_epoch 0 --epochs 6` runs six additional epochs.
Validation and checkpoint saving occur every two epochs because
`--eval_freq 2` is used. Checkpoints are written under
`retrain/RNA002/weights/`, and the best checkpoint is
`retrain/RNA002/weights/best_model.pth.tar`.

Replace `/path/to/DICE` with the location where the repository was downloaded.
`--train_path`, `--eval_dir`, `--restore`, and `--output_path` may all be
replaced with the user's own paths. The directory given to `--output_path` is
created automatically.
