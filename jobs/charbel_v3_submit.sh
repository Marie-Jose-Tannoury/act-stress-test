#!/bin/bash
set -euo pipefail
: "${ACT_V3_ALLOW_FULL_RUN:?Set ACT_V3_ALLOW_FULL_RUN=YES to allow 1500 GPU rollouts}"
[[ "$ACT_V3_ALLOW_FULL_RUN" == "YES" ]] || { echo "ACT_V3_ALLOW_FULL_RUN must equal YES" >&2; exit 2; }
root="${ACT_REPO_ROOT:-$PWD}"
cd "$root"
mkdir -p outputs/logs/v3_horizontal outputs/results/v3_horizontal
for f in experiments/charbel/v3/v3_evaluate.py jobs/charbel_v3_array.sbatch jobs/charbel_v3_pilot.sbatch; do
  test -s "$f" || { echo "Missing $f" >&2; exit 1; }
done
for seed in 0 1 2; do
  test -s "${ACT_CHECKPOINT_ROOT:-$root/checkpoints}/cube_scripted_baseline_seed${seed}/policy_best.ckpt"
  test -s "${ACT_CHECKPOINT_ROOT:-$root/checkpoints}/cube_scripted_baseline_seed${seed}/dataset_stats.pkl"
done
python_bin="${ACT_PYTHON:-$HOME/.conda/envs/act_te/bin/python}"
"$python_bin" -m py_compile experiments/charbel/v3/v3_evaluate.py experiments/charbel/v3/v3_summarize.py
bash -n jobs/charbel_v3_pilot.sbatch
bash -n jobs/charbel_v3_array.sbatch

tag="$(date -u +%Y%m%dT%H%M%SZ)_$$"
log_dir="$root/outputs/logs/v3_horizontal"
pilot=$(sbatch --parsable -p P100 -J v3pilot \
  --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=01:00:00 \
  --export="ALL,V3_TAG=$tag" \
  -o "$log_dir/pilot_${tag}_%j.log" jobs/charbel_v3_pilot.sbatch)

heldout=$(sbatch --parsable -p P100 -J v3heldout \
  --array=0-17%1 --dependency="afterok:$pilot" \
  --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 \
  --export="ALL,V3_TAG=$tag,V3_STUDY=heldout" \
  -o "$log_dir/heldout_${tag}_%A_%a.log" jobs/charbel_v3_array.sbatch)

magnitude=$(sbatch --parsable -p P100 -J v3mag \
  --array=0-8%1 --dependency="afterok:$pilot" \
  --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 \
  --export="ALL,V3_TAG=$tag,V3_STUDY=magnitude" \
  -o "$log_dir/magnitude_${tag}_%A_%a.log" jobs/charbel_v3_array.sbatch)

timing=$(sbatch --parsable -p P100 -J v3timing \
  --array=0-8%1 --dependency="afterok:$pilot" \
  --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 \
  --export="ALL,V3_TAG=$tag,V3_STUDY=timing" \
  -o "$log_dir/timing_${tag}_%A_%a.log" jobs/charbel_v3_array.sbatch)

calibration=$(sbatch --parsable -p P100 -J v3calib \
  --array=0-5%1 --dependency="afterok:$pilot" \
  --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 \
  --export="ALL,V3_TAG=$tag,V3_STUDY=calibration" \
  -o "$log_dir/calibration_${tag}_%A_%a.log" jobs/charbel_v3_array.sbatch)

manifest="$log_dir/jobs_${tag}.sh"
cat > "$manifest" <<EOF
V3_TAG=$tag
V3_PILOT=$pilot
V3_HELDOUT=$heldout
V3_MAGNITUDE=$magnitude
V3_TIMING=$timing
V3_CALIBRATION=$calibration
EOF
cp "$manifest" "$log_dir/latest_jobs.sh"
printf '\nSUBMITTED v3 corrected campaigns:\n'
cat "$manifest"
echo "Status: source outputs/logs/v3_horizontal/latest_jobs.sh; sacct -X -j \"\$V3_PILOT,\$V3_HELDOUT,\$V3_MAGNITUDE,\$V3_TIMING,\$V3_CALIBRATION\" --format=JobID,State,ExitCode,Elapsed"
echo 'All arrays depend on the pilot passing. Disconnecting SSH is safe.'
