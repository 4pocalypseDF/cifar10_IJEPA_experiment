# Small I-JEPA Experiment on CIFAR-10

An educational, small-scale I-JEPA experiment on CIFAR-10.
This is not a reproduction of the full paper model.

## Setup

- Dataset: CIFAR-10, 32 × 32 images
- Encoder: 2-layer Transformer, 64-dimensional features
- Patches: 8 × 8 grid
- Pretraining: one 3 × 3 target block, EMA 0.998, 10,000 steps
- Evaluation: frozen target encoder and a trained linear classifier

## Result

| Method | Train accuracy | Test accuracy |
| --- | ---: | ---: |
| I-JEPA with fixed 2D positional encoding | 44.09% | 43.44% |

This is the result of one run. The encoder is frozen during linear evaluation.

## Run

Place the CIFAR-10 data in `data/`, then run:

```bash
python train_mps.py
python probe_eval.py
