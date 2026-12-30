# The Resting Wrist as a Two-Axis Input Channel: analysis code

Analysis code for the paper

> Mohammed Nasif Zawad, AL Muqshith Mohammed Shifan, Kevin Christopher C. Chua, Heidar Davoudi, and Ali Neshati. 2027. The Resting Wrist as a Two-Axis Input Channel: Decoding Surface-Anchored Strokes from a Commodity Smartwatch IMU. In *Proceedings of the 2027 CHI Conference on Human Factors in Computing Systems (CHI '27)*. ACM. https://doi.org/10.1145/3856830.3876301

Sixteen participants rested the palm of the watch hand on a tablet and drew short strokes with the index finger of the same hand. The watch recorded its accelerometer and gyroscope at 100 Hz, and the tablet recorded the touch path as the reference. The code decodes stroke bearing, displacement and eight-way direction from the watch signals alone.

## Contents

| Folder | What it holds |
|---|---|
| `src/core/` | Shared modules: loading and screening of the recordings (`engine.py`), stroke segments and features (`pipeline.py`), the input cache, folds and checkpointing (`harness.py`), the three model families (`models_features.py`, `models_neural.py`, `models_rocket.py`), estimators and bootstrap intervals for the continuous decoders (`helpers.py`), and input/output locations (`paths.py`). |
| `src/analyses/` | One script per analysis. Each script's docstring names the section, table or figure it supports, its inputs and its outputs. |
| `src/figures/` | The scripts that draw Figures 5 to 8. |

This repository contains code only; no participant data are included. Section 5.5 of the paper shows that a single stroke identifies the person who made it, so the recordings are biometric data.

## Requirements

Python 3.10 with the packages in `requirements.txt` (the versions used for the paper). The neural models were trained on an Apple M2 Pro (PyTorch `mps` device); `--device cpu` also works, more slowly.

```
pip install -r requirements.txt
```

## Data layout

The code expects one folder per participant, named `P01` to `P16`, inside the folder given by the environment variable `RW_DATA`:

```
P01/
  ConnectGesture_iPad_<time>_Calibration.csv       calibration grid (nine dots)
  <preview folder>/                                 sessions with the trajectory preview
    ConnectGesture_<time>_<session>.csv             watch: accelerometer and gyroscope, 100 Hz
    ConnectGesture_iPad_<time>_<session>_Touch.csv  tablet: touch path, 60 Hz
  <no-preview folder>/                              sessions without the preview
```

The preview condition is read from the folder name (`preview` or `with` versus `without`). Results are written to `RW_OUT` (default `outputs/`). Both folders are listed in `.gitignore`.

Every recording is a CSV file with `#` comment lines at the top. The columns are:

- watch: `session_id, session_date, timestamp_ms, trial_index, from_dot, to_dot, from_dot_label, to_dot_label, direction, watch_hand, handedness, gesture_style, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, accel_magnitude, rotation_magnitude`
- tablet: the same first twelve columns, then `normalized_x, normalized_y, force, major_radius, phase`
- calibration: `dot, dot_label, center_x, center_y, radius, normalized_center_x, normalized_center_y, normalized_radius, canvas_width, canvas_height`

`timestamp_ms` counts from the onset of each trial on each device. Watch and tablet files of a session are paired by their order in time.

## Running

`run_all.sh` runs every step in order. The main steps and their run times on an M2 Pro:

| Step | Script | Time |
|---|---|---|
| Second-stage screening | `screen_strokes.py` | < 1 min |
| Input cache and folds | `train_models.py --stage cache` | < 1 min |
| Feature models (extra-trees, soft voting) | `train_models.py --stage features` | about 70 min |
| InceptionTime, five seeds | `train_models.py --stage neural --seeds 42,43,44,45,46` | about 11 h |
| Fine-tuning from the population prior | `train_models.py --stage personalize --seeds 42,43,44,45,46` | about 45 min |
| Validation-weighted blend | `personalize_blend.py` | < 1 min |
| Online personalization | `online_personalization.py` | about 25 min |
| Sparse-feedback replays (14 runs) | `sparse_feedback.py` | about 25 min each |
| Remaining analyses and figures | the rest of `run_all.sh` | about 3 h |

Training units are checkpointed, so an interrupted stage resumes where it stopped.

`online_sign_test.py` checks for the 4,130 strokes in our dataset. To run it on your own recordings, change that number on line 24.

## License

MIT; see `LICENSE`.
