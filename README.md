# DANCER-Net

Official training code for DANCER-Net, a regression-conditioned domain
generalization network for cross-distance infrared spectral regression.

The repository contains the model and training framework only. Spectral data,
predictions, and checkpoints are not included.

## Model

DANCER-Net combines:

- adaptive instance normalization driven by a spectrum-level distance hint;
- a one-dimensional U-Net encoder-decoder with concurrent spatial and channel
  squeeze-and-excitation blocks;
- an Al2O3 regression head;
- a gradient-reversal domain classifier conditioned on the regression output.

The model has 13,252,808 trainable parameters.

## Installation

Python 3.9 and CUDA 11.7 were used for the archived experiments.

```bash
conda create -n dancer-net python=3.9 -y
conda activate dancer-net
pip install -r requirements.txt
```

See [`data/README.md`](data/README.md) for the expected CSV layout. No data is
tracked by this repository.

## Recommended evaluation

The default protocol correctly maps the inner split positions through the
outer training indices, so train and test sample IDs are disjoint:

```bash
python audit_split.py --data-dir /path/to/data --protocol leakage-free

python train.py \
  --data-dir /path/to/data \
  --target-distance 20 \
  --protocol leakage-free \
  --seed 42
```

Run the same command with `--target-distance 25` for the 25 mm target domain.
Each run writes its configuration, split audit, fold checkpoints, predictions,
and aggregate metrics under `outputs/`.

## Legacy manuscript reproduction

The original `MainRun_all_2.py` used inner-fold positions directly on the
complete shuffled table. At seed 42, this creates 174-208 overlapping
train/test sample IDs per fold. The `legacy` option is provided only to make
that historical behavior auditable:

```bash
python train.py \
  --data-dir /path/to/data \
  --target-distance 20 \
  --protocol legacy \
  --seed 42
```

The manuscript table reports R2 values of 0.9357 at 20 mm and 0.8947 at 25 mm.
A fresh deterministic run of this repository with seed 42 produced 0.935716
and 0.894744, respectively, which reproduce both reported values at four
decimal places. The metrics are computed from predictions and are not embedded
as constants in the training code. See
[`results/reference_metrics.json`](results/reference_metrics.json).

For command compatibility, `MainRun_all_2.py` translates the original
`--test_target` argument and selects `legacy` unless a protocol is specified:

```bash
python MainRun_all_2.py --test_target 25 --seed 42
```

## Evaluate existing fold checkpoints

Five checkpoints named `last_result0.pth` through `last_result4.pth` can be
evaluated without retraining:

```bash
python train.py \
  --data-dir /path/to/data \
  --target-distance 25 \
  --protocol legacy \
  --checkpoint-dir /path/to/checkpoints \
  --evaluate-only
```

## Tests

```bash
pytest -q
```

The tests check the public model parameter count, output shapes, and both
cross-validation index protocols.
