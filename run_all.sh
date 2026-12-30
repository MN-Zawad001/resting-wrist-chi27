#!/usr/bin/env bash
# Runs every analysis in the order the outputs depend on each other.
# Set RW_DATA to the folder with the participant folders (P01 ... P16) first;
# results go to RW_OUT (default: outputs/ in this repository).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export RW_DATA="$(cd "${RW_DATA:-$ROOT/data}" && pwd)"
mkdir -p "${RW_OUT:-$ROOT/outputs}"
export RW_OUT="$(cd "${RW_OUT:-$ROOT/outputs}" && pwd)"
cd "$ROOT/src/analyses"

# screening must start from the stage-one strokes, so drop an earlier exclusion list
rm -f "$RW_OUT/screening/excluded_trials.csv"
python3 screen_strokes.py
python3 train_models.py --stage cache
python3 train_models.py --stage features
python3 train_models.py --stage neural --seeds 42,43,44,45,46
python3 train_models.py --stage personalize --seeds 42,43,44,45,46
python3 personalize_blend.py
python3 online_personalization.py
for c in full k2 k5 k10 p50 p20 p10 implicit90; do
    python3 sparse_feedback.py --condition "$c"
done
for c in k5 p20 k10; do
    for r in 1 2; do python3 sparse_feedback.py --condition "$c" --mask-rep "$r"; done
done
python3 sparse_feedback_summary.py

python3 stroke_kinematics.py
python3 bearing_timing_identity.py
python3 ablation_transfer.py
python3 prefix_accuracy.py
python3 readout_framings.py
python3 waypoints_rate_amplitude.py
python3 calibration_frames.py
python3 session_reliability.py
python3 preview_effect.py
python3 ablation_confusion.py
python3 path_shape.py
python3 recording_rates.py
python3 screening_sensitivity.py
python3 continuous_decoders.py
python3 geometry_displacement.py
python3 continuous_lopo.py
python3 endpoint_decomposition.py
python3 polar_decoder.py
python3 continuous_prefix.py
python3 pair_type_accuracy.py
python3 learning_effects.py
python3 commitment_share.py
python3 rotation_equivalence.py
python3 online_sign_test.py
python3 online_learning_curve.py

cd ../figures
python3 fig5_frames.py
python3 fig6_bearing_fidelity.py
python3 fig7_online.py
python3 fig8_commitment.py
