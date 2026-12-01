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

The reference runs used Python 3.10 and PyTorch 2.0.1 with CUDA 11.7.

```bash
conda create -n dancer-net python=3.10 -y
conda activate dancer-net
pip install -r requirements.txt
```

See [`data/README.md`](data/README.md) for the expected CSV layout. No data is
tracked by this repository.

## Sample-disjoint evaluation

Each of the five outer folds holds out physical sample IDs for testing. The
validation subset is selected from the outer training IDs. Training,
validation, and test IDs are mutually exclusive within each fold. Each source
sample contributes one spectrum from 5, 10, or 15 mm. The same held-out IDs
are evaluated separately at 20 mm and 25 mm.

```bash
python audit_split.py --data-dir /path/to/data

python train.py \
  --data-dir /path/to/data \
  --target-distance 20 \
  --seed 42
```

Run the same command with `--target-distance 25` for the 25 mm target domain.
Each run writes its configuration, split audit, fold checkpoints, predictions,
and aggregate metrics under `outputs/`.

## Evaluate existing fold checkpoints

Use a training output directory containing its `config.json` and five
checkpoints named `last_result0.pth` through `last_result4.pth`. Evaluation
checks that the training configuration used the sample-disjoint split and
matches the requested seed and preprocessing.

```bash
python train.py \
  --data-dir /path/to/data \
  --target-distance 25 \
  --checkpoint-dir /path/to/checkpoints \
  --evaluate-only
```

## Tests

```bash
pytest -q
```

The tests check the model parameter count and output shapes, the separation
of training, validation, and test IDs, and complete test coverage across five
folds.
