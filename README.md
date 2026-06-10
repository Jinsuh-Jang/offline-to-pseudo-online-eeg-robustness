# Offline-to-Pseudo-Online EEG Model Robustness

This repository provides a Braindecode-based research pipeline for evaluating deep learning models in EEG mental-task classification under both offline and pseudo-online settings.

The central question is:

> Which neural network architectures remain robust when moving from an offline Day 1 cross-validation setting to temporally separated pseudo-online EEG evaluation?

The code is organized as a reusable research package rather than a collection of one-off experiment scripts. It supports subject-wise training, pseudo-online day/session splits, Day 1 offline 10-fold cross-validation, early stopping, augmentation sweeps, structured JSON outputs, summary tables, and publication-style figures.

## Evaluation Protocols

### Pseudo-online Splits

| Split | Training data | Test data | Purpose |
|---|---|---|---|
| Split0 | Day 1 sessions 1/2/3 | Day 1 sessions 4/5 | Within-day pseudo-online |
| Split1 | Day 2 sessions 1/2/3 | Day 2 sessions 4/5 | Within-day pseudo-online |
| Split2 | Day 2 sessions 1/2/3 | Day 3 sessions 4/5 | Cross-day pseudo-online |
| Split3 | Day 3 sessions 1/2/3 | Day 3 sessions 6/7 | Later same-day pseudo-online |
| Split4 | Day 3 sessions 1/2/3 + Day 2 sessions 1/2/3 | Day 3 sessions 8/9 | Multi-day adaptation |

### Offline Control

`Day1CV` uses all Day 1 sessions 1/2/3/4/5 in a trial-level stratified 10-fold cross-validation setup.

Approximate fold ratio:

- Train: 81%
- Validation: 9%
- Test: 10%

This protocol is an offline comparison condition, not a pseudo-online protocol.

## Training Protocol

Default training configuration:

| Parameter | Value |
|---|---:|
| Max epochs | 500 |
| Early stopping patience | 100 |
| Minimum epochs | 1 |
| Validation ratio | 0.10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 32 |
| Best epoch | Minimum validation loss |

The pipeline records:

- Test accuracy
- Test loss
- Best epoch
- Best validation loss
- Train/validation/test sample counts
- Full training history
- Optional learning curves

## Installation

Run:

- `git clone <repo-url>`
- `cd offline-to-pseudo-online-eeg-robustness`
- `python -m venv .venv`
- `.venv\Scripts\activate` on Windows
- `pip install -e .`

Install PyTorch according to your CUDA version before installing Braindecode if needed.

## Data Layout

Preprocessed data are expected under:

- `data/preprocessed/{SUBJECT}/{DAY}Day/day_epochs.npz`

Each `.npz` file should contain at least:

- `epochs`
- `label_names`
- `session_ids`
- `channels`
- `target_fs`

Raw or large private EEG data should not be committed. Put local data under `data/`, which is ignored by git.

## Usage

Training from a config file:

- `python src/train.py --config configs/train.yaml`

Evaluation from a saved checkpoint:

- `python src/evaluate.py --checkpoint path/to/checkpoint.pt`

The checkpoint stores model metadata such as model name, split, subject, task, sampling frequency, and model kwargs. `evaluate.py` reconstructs the held-out test split from this metadata.

## Direct Module Usage

Run a pseudo-online split:

- `python -m eeg_benchmark.run_split --model FBLightConvNet18band --split Split1 --save-checkpoints`

Run Day 1 offline CV:

- `python -m eeg_benchmark.run_day1_cv --model EEGSimpleConv`

Use trial-wise exponential moving standardization:

- `python -m eeg_benchmark.run_split --model FBCNet --split Split2 --normalization trial_ema`

Run with augmentation:

- `python -m eeg_benchmark.run_split --model EEGSimpleConv --split Split1 --augmentation FTSurrogate`

Resume an interrupted run:

- `python -m eeg_benchmark.run_split --model IFNet --split Split3 --append-existing`

## Repository Structure

| Path | Purpose |
|---|---|
| `configs/` | Example experiment settings |
| `data/` | Local data location, ignored by git |
| `docs/` | Protocol and design notes |
| `results/` | Lightweight summary tables and figures |
| `scripts/` | Report and figure generation scripts |
| `src/eeg_benchmark/` | Reusable pipeline package |
| `tests/` | Lightweight checks for split and result logic |

## Leakage Prevention

Augmentation is intentionally limited to the training iterator:

| Data split | Path |
|---|---|
| Train | `AugmentedDataLoader` |
| Validation | predefined validation split without augmentation |
| Test | direct logits-based evaluation without augmentation |

The test set is evaluated using held-out `x_test` and `y_test`, not through the augmented training loader.

## Notes

This repository is designed for research reproducibility and portfolio review. It intentionally keeps large experiment artifacts, private EEG data, model checkpoints, and local paths out of version control.
