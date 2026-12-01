#!/bin/bash
set -euo pipefail
root="${ACT_REPO_ROOT:-$PWD}"
cd "$root"
py="${ACT_PYTHON:-$HOME/.conda/envs/act_te/bin/python}"
export MUJOCO_GL=egl PYTHONNOUSERSITE=1
export PYTHONPATH="${ACT_CODE_DIR:-$root/act}/detr${PYTHONPATH:+:$PYTHONPATH}"
: "${V3_TAG:?missing V3_TAG}"
checkpoint="${ACT_CHECKPOINT_ROOT:-$root/checkpoints}/cube_scripted_baseline_seed0"
for f in policy_best.ckpt dataset_stats.pkl; do test -s "$checkpoint/$f"; done
base="$root/outputs/results/v3_horizontal/$V3_TAG/pilot"
mkdir -p "$base"

run_pilot() {
  local label="$1"; local study="$2"; local mode="$3"; local pose="$4"
  shift 4
  local out="$base/${label}_${mode}_s0_p${pose}_${SLURM_JOB_ID}"
  echo "PILOT $label $study $mode $out"
  "$py" -u experiments/charbel/v3/v3_evaluate.py \
    --code-dir "${ACT_CODE_DIR:-$root/act}" --checkpoint-dir "$checkpoint" \
    --output-dir "$out" --model-seed 0 --pose-seed "$pose" \
    --rollouts 2 --study "$study" --mode "$mode" \
    --detector-threshold 12 --videos 0 "$@"
  test -s "$out/summary.json"
  "$py" - "$out" "$study" <<'PY'
import json, sys
from pathlib import Path
path=Path(sys.argv[1]); study=sys.argv[2]
cfg=json.loads((path/'config.json').read_text()); assert cfg['protocol_version']=='v3_horizontal_20261128'
rows=[json.loads(line) for line in (path/'episodes.jsonl').read_text().splitlines() if line]
assert len(rows)==2
for row in rows:
    if study != 'clean':
        assert row['teleport_step'] is not None
        assert abs(row['displacement_z_m']) < 1e-9
        if study in ('timing','magnitude'):
            assert abs(row['displacement_xy_m']-row['nominal_offset_m'])<1e-6
print('PILOT GEOMETRY VALIDATED:', path)
PY
}
run_pilot clean clean original 3000
run_pilot clean clean auto 3000
for mode in original newer auto reset; do run_pilot fixed fixed "$mode" 3000; done
for mag in .02 .05 .10; do run_pilot "mag${mag}" magnitude auto 6100 --magnitude-m "$mag"; done
for window in early middle late; do run_pilot "$window" timing auto 4100 --timing-window "$window"; done
# Distinct calibration pose seed, without changing detection threshold.
run_pilot calibration_clean clean auto 2000
run_pilot calibration_fixed fixed auto 2000
echo "V3 PILOT COMPLETE, ALL 14 CONFIGURATIONS PASSED"
