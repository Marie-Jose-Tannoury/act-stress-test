#!/bin/bash
set -euo pipefail
root="${ACT_REPO_ROOT:-$PWD}"
cd "$root"
py="${ACT_PYTHON:-$HOME/.conda/envs/act_te/bin/python}"
export MUJOCO_GL=egl PYTHONNOUSERSITE=1
export PYTHONPATH="${ACT_CODE_DIR:-$root/act}/detr${PYTHONPATH:+:$PYTHONPATH}"
: "${V3_STUDY:?export V3_STUDY=heldout|magnitude|timing|calibration}"
: "${V3_TAG:?missing V3_TAG}"
id=${SLURM_ARRAY_TASK_ID:?must submit as an array}
seed=0
pose=0
mode=''
variant=''
study=''
args=()
case "$V3_STUDY" in
  heldout)
    ((id >= 0 && id < 18)) || exit 2
    seed=$(( id / 6 ))
    case $(( id % 6 )) in
      0) study=clean; variant=clean; mode=original ;;
      1) study=clean; variant=clean; mode=auto ;;
      2) study=fixed; variant=fixed; mode=original ;;
      3) study=fixed; variant=fixed; mode=newer ;;
      4) study=fixed; variant=fixed; mode=auto ;;
      5) study=fixed; variant=fixed; mode=reset ;;
    esac
    pose=3000
    rollouts=50
    ;;
  magnitude|timing)
    ((id >= 0 && id < 9)) || exit 2
    seed=$(( id / 3 ))
    case $((id % 3)) in
      0) mode=original ;;
      1) mode=auto ;;
      2) mode=reset ;;
    esac
    study="$V3_STUDY"
    if [[ "$study" == magnitude ]]; then pose=6100; else pose=4100; fi
    rollouts=10
    ;;
  calibration)
    ((id >= 0 && id < 6)) || exit 2
    seed=$((id / 2))
    mode=auto
    case $((id % 2)) in
      0) study=clean; variant=clean ;;
      1) study=fixed; variant=fixed ;;
    esac
    pose=2000
    rollouts=10
    ;;
  *) echo "Unknown V3_STUDY=$V3_STUDY" >&2; exit 2 ;;
esac
checkpoint="${ACT_CHECKPOINT_ROOT:-$root/checkpoints}/cube_scripted_baseline_seed${seed}"
test -s "$checkpoint/policy_best.ckpt"
test -s "$checkpoint/dataset_stats.pkl"
result_root="$root/outputs/results/v3_horizontal/$V3_TAG/$V3_STUDY"
mkdir -p "$result_root"

run_one () {
  local label="$1"; shift
  local dest="$result_root/${label}_${mode}_s${seed}_p${pose}_${SLURM_ARRAY_JOB_ID}_${id}"
  echo "START $V3_STUDY $label mode=$mode seed=$seed out=$dest"
  "$py" -u experiments/charbel/v3/v3_evaluate.py \
    --code-dir "${ACT_CODE_DIR:-$root/act}" \
    --checkpoint-dir "$checkpoint" \
    --output-dir "$dest" \
    --model-seed "$seed" --pose-seed "$pose" \
    --rollouts "$rollouts" --study "$study" --mode "$mode" \
    --detector-threshold 12 --videos 0 "$@"
  test -s "$dest/summary.json"
  "$py" - "$dest" "$rollouts" "$study" <<'PY'
import json, math, sys
from pathlib import Path
run = Path(sys.argv[1]); count = int(sys.argv[2]); study = sys.argv[3]
cfg = json.loads((run/'config.json').read_text())
rows = [json.loads(s) for s in (run/'episodes.jsonl').read_text().splitlines() if s]
assert cfg['protocol_version']=='v3_horizontal_20261128'
assert len(rows) == count, (run,len(rows),count)
for r in rows:
    if study != 'clean':
        assert abs(r['displacement_z_m']) < 1e-9, r
        assert r['success_after_teleport'] in (True,False)
        if study in ('timing','magnitude'):
            assert abs(r['displacement_xy_m'] - r['nominal_offset_m']) < 1e-6, r
    else:
        assert r['teleport_step'] is None
print(f'VALIDATED {run}: {count} rollouts, study={study}')
PY
}

case "$V3_STUDY" in
  heldout|calibration)
    run_one "$variant"
    ;;
  magnitude)
    for variant in 02cm 05cm 10cm; do
      case "$variant" in 02cm) mag=.02;; 05cm) mag=.05;; 10cm) mag=.10;; esac
      run_one "$variant" --magnitude-m "$mag"
    done
    ;;
  timing)
    for variant in early middle late; do
      run_one "$variant" --timing-window "$variant"
    done
    ;;
esac
echo "V3 ARRAY TASK COMPLETED $V3_STUDY id=$id"
