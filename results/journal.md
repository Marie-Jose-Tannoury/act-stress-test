# ACT project journal

## 2026-11-18 Setup + data
- Cluster: Telecom Paris, partition P100 (Tesla P100 16 GB), node19
- Env: conda "aloha", Python 3.8.10, torch 2.4.1+cu121, mujoco 2.3.7, dm_control 1.0.14
- Code change: constants.py DATA_DIR = /path/to/home/act_data
- Dataset: sim_transfer_cube_scripted, 50 episodes, 50/50 successful, ~1.8 GB
- Demo video + joint plot: act_data/sim_transfer_cube_scripted/episode_0_video.mp4, episode_0_qpos.png

## 2026-11-18 Test run: test_cube_scripted_20ep (pipeline check only, not a result)
- Command: imitate_episodes.py, Table III hyperparams (k=100, beta=10, lr=1e-5, bs=8), 20 epochs, seed 0
- Speed: ~1.7 s/epoch on P100 -> 2000 epochs ~1 h
- Val loss 1.46 -> 0.73 (best @ epoch 19). Loss = L1 + 10*KL checked.
- Log: act_logs/test_cube_scripted_20ep_train.log
- Eval of test run: 0/50 success (expected, 20 epochs only). Pipeline train->eval confirmed.
- Eval time: ~20 min for 50 rollouts (~25 s each). Reward>=1..4 = Touched / Lifted / handover attempt / Transfer.

## 2026-11-18 Baseline run: cube_scripted_baseline_seed0 (job 1111328)
- Script: act_jobs/train_eval.sh (train 2000 epochs, then eval 50 rollouts with temporal_agg)
- Table III hyperparams, seed 0, dataset sim_transfer_cube_scripted (50 eps)
- Target: paper Table I, scripted Cube Transfer = Touched 97 / Lifted 90 / Transfer 86 (%)
- Log: act_logs/slurm_cube_scripted_baseline_seed0_1111328.log

## 2026-11-18 FINDING: only the 1st decoder layer is used (paper-vs-code audit #1)
- imitate_episodes.py L55: dec_layers = 7 (matches Table III)
- transformer.py L302: return_intermediate_dec=True -> decoder returns stack of all 7 layer outputs
- transformer.py L74-77: returns hs only (shape [7, bs, k, 512])
- detr_vae.py L131/136: hs = self.transformer(...)[0] -> output of LAYER 1 only
- Consequence: layers 2-7 computed but no effect, no gradient. Est. ~32M of 83.9M params unused (~38%), TO VERIFY empirically.
- Planned runs: (b) dec_layers=1, (c) fixed: 7 layers using [-1]
- Jobs 1111336/1111337 failed in 3 s (no torch: submitted from an activated env + --export=ALL). Fixed: job script forces aloha python on PATH and prints it. Resubmitted.
- Resubmitted: (b) job 1111339 node19, (c) job 1111340 node20. Both use aloha python.
- CONFIRMED: dec_layers=1 -> 51.61M params vs 83.92M with 7 layers. 32.31M = 6 x 5.385M (one decoder layer).
  -> 38.5% of params are in decoder layers 2-7, which have no effect in the original code (index [0]).

## 2026-11-18 21:2x Batch 2 queued (twists on the paper's ablations)
- Twist 1: chunk size with FIXED decoder (--use_last_dec_layer), k=10,50,200,400 (k=100 = declast_seed0)
  Hypothesis: 1 effective decoder layer may limit long chunks -> paper's drop at large k partly due to the bug?
- Twist 2: k=400 (fully open-loop), original decoder
- Twist 3: KL weight beta = 0, 1, 100 (paper fixes 10, never varies it)
- Every run evaluated with AND without TE -> full grid k x TE (paper never shows it)
- These runs keep only best+last ckpts (KEEP_EVERY=0) to save storage

## 2026-11-18 ~21:45 MAIN EXTENSION: messy demonstrations
- scripted_policy.py (act_exp): MESSY env var. pauses = 50% of demos freeze both arms 10-40 steps at random t in [100,290];
  multimodal = 50% of demos use handover point 10 cm higher. Printed per demo as "MESSY {...}".
- constants.py: new tasks sim_transfer_cube_pauses / sim_transfer_cube_multimodal
- Job gen_messy (50 demos each + 4 videos each), prioritized (others nice=100)
- Queued after it: {pauses, multimodal} x {k=100, k=1}, seed 0
- Patch 03 (act_exp): --no_cvae (detr_vae: encoder skipped, z=0 in training; policy.kl_divergence returns 0). Script: act_logs/patches/03_no_cvae_flag.py
- Queued: multimodal_nocvae_k100, pauses_nocvae_k100 (after gen_messy), cube_scripted_nocvae (control)

## 2026-11-18 ~21:50 FIRST RESULT: baseline seed 0 (original code, TE on)
- Success (Transfer) XX% | Touched XX% | Lifted XX%   (paper Table I scripted: 97 / 90 / 86)
- Reproduction consistent with the paper (single seed; seeds 1-2 running).

## 2026-11-18 21:49 FIRST RESULT: cube_scripted_baseline_seed0 (original code, TE on, 50 rollouts)
- Touched 96 | Lifted 92 | Transfer 92 (%)   vs paper Table I scripted: 97 / 90 / 86
- Reproduction successful (within noise, single seed). 2 failures = touched but not grasped.
- Loss curve: act_ckpt/cube_scripted_baseline_seed0/train_val_*.png (to replot: log scale, L1 vs KL)
- gen_messy: pauses dataset 50/50 successful; 27 demos with a pause, 23 without.
  multimodal: in progress (35 so far: 22 high / 13 low) -> report the final actual ratio.
- 22:06 dec1_seed0 (51.6M params): Touched 96 / Lifted 94 / Transfer 94 vs baseline_seed0 (83.9M): 96/92/92
  -> same performance with 38% fewer params, consistent with layers 2-7 being unused (1 seed; seeds 1-2 queued)

## 2026-11-18 ~23:00 Batch 3: data efficiency
- n = 5, 10, 25 (subsets of the 50 scripted demos); n = 100, 200 (subsets of new 200-demo dataset sim_transfer_cube_scripted_200)
- 1 demo = 8 s -> 40 s / 1m20 / 3m20 / 6m40 (baseline) / 13m20 / 26m40 of data
- Epochs scaled for ~10k gradient steps: n5,n10 -> 10000 ; n25 -> 4000 ; n50 -> 2000 ; n100 -> 1000 ; n200 -> 500
- Caveat: n5 has only 1 validation demo

## 2026-11-18 ~23:00 Batch 4: "what information does ACT use?" (patch 04, --input_mode)
- Modes applied in policy.__call__ before normalisation (same in train and eval). Default 'full' = unchanged.
- Runs (scripted cube, seed 0, k=100): blind, noqpos, half (240x320), quarter (120x160), gray
- BUG FOUND by CPU test: policy.py had no 'import torch' -> patch 03 (--no_cvae) would have crashed.
  Fixed with 'import torch' at top of policy.py. All 3 no-CVAE jobs were still PENDING -> unaffected.
- 23:00 eval now saves only 5 videos per eval (rollout_id < 5) to save storage (~300 MB -> ~30 MB per run). Quota 56.2 GB before overnight queue (35 jobs).

## 2026-11-19 10:30 Overnight results (72 rows, no failed jobs; cube_n200 TE eval still running)
- Reproduction: baseline TE 92/88/92 -> 90.7 +/- 2.3 (paper 86)
- Decoder: original 90.7, 1-layer 93.3, fixed 89.3 (TE, 3 seeds) -> equivalent; 6 unused layers useless, fix doesn't help at k=100
- Chunk size (orig TE): k1 0, k10 24, k50 78, k100 90.7, k200 94, k400 90 -> chunking essential; open-loop k400 still 90% (task barely tests reactivity)
- SURPRISE 1: fixed decoder at k10 = 60 TE / 66 noTE vs original 24 / 26 (1 seed) -> confirmation runs queued
- KL beta: 0 -> 18 (encoder 'cheats', as predicted), 1 -> 96, 10 -> 90.7, 100 -> 92
- Messy (TE): pauses 86 / k1 8 / noCVAE 80 ; two styles 100 / k1 0 / noCVAE 74 ; clean 90.7 / k1 0 / noCVAE 48
- SURPRISE 2: no CVAE on CLEAN data = 48 (paper says no difference on scripted) -> confirmation runs queued
- Data efficiency (TE): n5 32, n10 46, n25 70, n50 90.7, n100 96, n200 98 (noTE)
- Inputs (TE): blind 10, noqpos 96, half 96, quarter 86, gray 72
- Storage: real usage ~84 GB (myquota lags). sim_transfer_cube_scripted_200 (7.1 GB) deletable after n200 run.

## 2026-11-19 ~11:00 EXTENSION stage 1: perturbation test (patch 05, --perturb_t, eval-only)
- At step 40 (arm still reaching), cube teleported to a new random pose (same range as training, >= 5 cm away). Logged as "PERTURB ...".
- eval_perturb.sh: re-evaluates an existing model (symlinked ckpt) in <run>_perturb40, noTE + TE.
- Models: original and fixed decoder x k = 10, 50, 100, 200, 400 (seed 0).
- Question: what does chunking cost in reactivity? Expect k=400 (open-loop) to fail; smaller k / TE to recover.
- Stage 2 (next): recovery demonstrations (expert re-plans after the cube moves) -> retrain -> re-test.

## 2026-11-19 ~11:30 EXTENSION stage 2: recovery demonstrations (patch 06, RECOVERY=1)
- 50% of demos: cube teleported at random t in [20,70] (>= 5 cm), expert re-plans the right arm (3 cube waypoints),
  same teleport replayed in the joint-space pass. Dataset: sim_transfer_cube_recovery (50 demos).
- Chain: gen_recovery -> recovery_k100_seed{0,1} (normal eval) -> perturb test (cube moved at t=40)
- Compare with baseline under the same perturbation (stage 1, perturb_orig_k100).

## 2026-11-20 12:30 Confirmation runs + stage 2
- k=10 (3 seeds): noTE original 18+/-11 vs FIXED 53+/-17 (fixed better on all 3 seeds); TE original 31+/-28 vs fixed 39+/-34
  (fixed seed2 TE = 0%, 0 touches, but same model noTE = 34% -> to investigate via video). Present as a trend, high variance.
- No CVAE on clean (3 seeds): TE 48/90/94 -> 77+/-25 vs baseline 91+/-2 -> seed 0 was an outlier; paper's claim mostly holds;
  without CVAE training looks less stable.
- Recovery demos: normal test TE 60/68, noTE 68/80 (worse than baseline 91/84); perturbed t=40 TE 32/36, noTE 22/34.
  Baseline perturbed results pending (10 perturb jobs were left on hold; released 12:31).
- 12:45 Fixed decoder k10 seed2 TE = 0% (robot frozen in video, noTE 34%). Sanity checks: training log, re-eval same ckpt (reeval_declast_k10_s2), full retrain (declast_k10_seed2_rerun).
- 2026-11-20: deleted act_data/sim_transfer_cube_scripted_200 (7.1 GB); regenerate with gen_extra.sh if needed.

## 2026-11-20 ~14:15 Recovery v2: more data
- Diagnosis: recovery v1 normal score (64-74%) matches the data-efficiency curve for 25 demos (70%) -> only ~25 normal demos.
- Recovery v2: 100 demos (~50 normal + ~50 recovery), 1000 epochs (same steps as cube_n100), seeds 0,1.
- Fair baseline: cube_n100 tested with cube moved at t=40 (perturb_n100).

## 2026-11-20 14:15 KEY RESULT: perturbation test (cube moved at t=40), seed 0, TE/noTE
- Original: k10 26/28, k50 80/78, k100 22/12, k200 8/0, k400 10/0 (normal: 24/26, 78/80, 92/-, 94/88, 90/90)
- Fixed:    k10 62/62, k50 88/76, k100 54/16, k200 8/0, k400 10/0
- -> k<=50: no loss under perturbation; k>=100 collapses. Paper default k=100 is in the fragile regime. k=50 best of both.
- -> TE helps under perturbation (re-observes every step).
- Recovery v1 (k100, 2 seeds): perturbed 34/28 vs baseline 22/12 (+12-16 pts), normal 64/74 (data-limited).
  gen_recovery: 50/50 success, 26 teleport demos, 0 failed -> data clean; quantity is the issue.
- Re-eval of declast_k10_seed2: TE 0 again, noTE 36 -> freeze is real, not a glitch.
- Queued: recovery100 at k50 (2 seeds), k50 seeds 1-2 (+perturb), perturb of baseline k100 seeds 1-2.

## Extension 2: camera dropout (patch 07)
Finding: noqpos 96% vs full 91% -> ACT ignores joint positions; blind = 10%.
Hypothesis: blacking out the camera in training forces qpos use -> robust to camera blackout.
Runs: cube_camdrop30_seed0/1 (p=0.3), cube_camdrop50_seed0 (p=0.5), k=100, 50 demos.
Tests: clean / qpos zeroed at test (--input_mode noqpos) / blackout t=100-200 (BLACKOUT_T=100 BLACKOUT_LEN=100).

## Extension 3: image augmentation (patch 08)
Finding: gray input 72% vs 91% -> ACT relies on color; scene is gray, only the cube is red.
Check: fig_aug_examples.png verified visually (shift, jitter, dark, tint, shift, noise OK).
Runs: cube_aug_shift_seed0 (pad 24px), cube_aug_color_seed0 (jitter 0.7-1.3), cube_aug_both_seed0.
Tests (TEST_CORRUPT, TE only): dark x0.6 / tint (1.25,1,0.75) / shift 20px / noise std 0.05.
Baseline seeds 0-2 tested on same corruptions. Prediction: tint hurts baseline most.

## 2026-11-22 results + new runs
Camdrop p=0.3: blackout 15 -> 87 (TE), qpos zeroed -> 0 (now depends on qpos). p=0.5 worse clean (76).
Aug: baseline hurt by camera shift (77) and pixel noise (7), NOT by tint/dark (prediction wrong). aug_both 98 clean, fixes shift, noise only 38.
Recovery: with 3 baseline seeds (perturbed 40+-16), v1/v2 at k=100 give no gain and hurt clean (~65).
  Hypothesis: 100-step chunk spans the teleport -> same observation, two different futures -> averaged target.
  At k=50 perturbation costs ~nothing with or without recovery demos -> reactivity limited by chunk size, not data.
TE freeze of declast_k10_seed2 not reproduced on retrain (TE 22) -> one-off training failure.
Patch 09: AUG=noise (per-sample std U(0,0.08)).
New runs: aug_both s1/s2, aug_all s0 (shift,color,noise), camdrop30 s2, cube_n100_k50 s0/s1 (fair recovery k=50 baseline).

## 2026-11-27 Audit + fixes + reruns
Audit of all code changes (diff act vs act_exp): no bug changing a reported result.
Interpretation fix: noqpos = joints set to their AVERAGE (normalized qpos = 0), not removed.
Storage: quota hit (home 76 GB). Deleted policy_last (59), policy_epoch (19), conda cache, CHALLENGE, IM06 -> 38 GB.
Sunday failures: aug/camdrop = storage; n100_k50 = dataset sim_transfer_cube_scripted_200 deleted on 11-20 (my mistake).
train_eval.sh: keep only policy_best (KEEP_EVERY default 0, prune every 2 min, policy_last deleted).
Patch 10: perturbation observation refreshed right after teleport (before: policy saw the moved cube 1 step = 20 ms late).
Patch 11: TEST_CORRUPT=noise<std> (e.g. noise0.02).
eval_perturb.sh: TAG env var -> results in <run>_perturb40<TAG> (new tests use _v2, old kept).
Runs: gen_n100 (100 new clean demos) -> cube_n100_k50 s0/s1 + perturb_v2; aug_both s1/s2; aug_all s0; camdrop30 s2;
  noise dose-response (0.01/0.02) for baseline s0-2 and aug_both s0; perturb_v2 re-tests: baseline k100 s0, k50 s0, recovery100_k50 s0/s1.

## 2026-11-27 Masked recovery training (patch 12)
Why recovery failed at k=100: chunks starting before the teleport contain moves the image cannot predict
-> same image, two answers -> compromise trajectory (touch 84-94 but success 66). Data verified 100/100.
Fix: RECOVERY_MASK=1 -> actions after the teleport are ignored in the loss for samples starting before it.
teleports.json: 48/100 demos teleport (t 21-70). Jobs: recovery100_masked_seed0/1 (1125619/1125621) + perturb_v2;
re-test unmasked recovery100 s0/s1 perturb_v2 (1125623/1125624).

## 2026-11-27 Cube colour test (patch 13, eval only)
Question: does ACT find the cube by its red colour? Cube repainted at test time (CUBE_COLOR, geom red_box).
Colours: green (0,.8,0), blue (0,.3,1), yellow (1,.85,0), gray (.5,.5,.5). TE only.
Models: baseline s0-2; gray-input model (control: no hue, still brightness); aug_color s0 (small colour jitter in training).
EOFcat >> ~/act_logs/journal.md << 'EOF'

## 2026-11-27 Cube colour test (patch 13, eval only)
Question: does ACT find the cube by its red colour? Cube repainted at test time (CUBE_COLOR, geom red_box).
Colours: green (0,.8,0), blue (0,.3,1), yellow (1,.85,0), gray (.5,.5,.5). TE only.
Models: baseline s0-2; gray-input model (control: no hue, still brightness); aug_color s0 (small colour jitter in training).

## 2026-11-28 Results + random cube colour (patch 14)
Cube colour test (baseline 3 seeds, TE): red 91, green 58, yellow 35, blue 23, gray 6 -> ACT finds the cube by colour.
  colour-jitter model: 98/90/94/78/8 ; grayscale model: 72/70/86/84/86.
Masked recovery (2 seeds): normal 66 -> 100, moved 36 -> 50. Noise dose (baseline): 91/85/60/7; noise aug s0 fixes it (98 at 0.05).
Camdrop 3 seeds: clean 79+-14, blackout 79+-15 (baseline 15). Aug_both 3 seeds confirmed (shift 95 vs 77).
Delay fix (patch 10) changed nothing (22->24, 80->80, 94->92, 76->76).
Anomaly: cube_n100_k50 normal 63 < moved 78 -> check regenerated data before using.
Patch 14: RANDOM_CUBE_COLOR=1 -> random HSV cube colour per demo (both passes). Dataset sim_transfer_cube_randcolor (50).
Runs: gen_randcolor -> cube_randcolor s0/s1 -> colour tests; aug_all s1/s2; recovery100_masked s2.
