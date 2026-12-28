# Small I-JEPA Experiment on CIFAR-10

An educational, small-scale I-JEPA experiment on CIFAR-10.
This is not a reproduction of the full paper model.

## Setup

- Dataset: CIFAR-10, 32 × 32 images
- Encoder: 2-layer Transformer, 64-dimensional features
- Patches: 8 × 8 grid
- Pretraining: two 3 × 3 target block, EMA 0.998, 10,000 steps
- Evaluation: frozen target encoder and a trained linear classifier

## Result

| Method | Train accuracy | Test accuracy |
| --- | ---: | ---: |
| Randomly initialized encoder | 40.29% | 39.99% |
| I-JEPA with fixed 2D positional encoding | 44.91% | 44.97% |

These are single-run results. The encoder is frozen during linear evaluation.


## Run

Place the CIFAR-10 data in `data/`, then run:

```bash
python train_mps.py
python probe_eval.py
python probe_random.py
