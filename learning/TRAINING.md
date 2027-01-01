# Headless warehouse PPO

Fresh jobs run scratch PPO. The policy starts with random weights and learns both velocity
commands from its own rollouts. Each reset draws from open floor, boxes, aisles, bays,
cart crossings and offset racks. Training and learned-policy deployment have the velocity
guard off. The limits are 0.35 m/s forward, 0.05 m/s reverse and 0.70 rad/s turning.

Scratch V9 counts reaching the 0.25 m goal radius as an arrival. It trains on the
original mixed starts using signed approach alignment, static obstacle-aware
progress, and the same stall penalty near shelves and in clear space. The
distance field contributes only to the reward. The actor sees scan and motion
history and the relative goal. PPO uses Gaussian exploration with initial standard
deviation about 0.61 on fresh runs and entropy coefficient 0.001. Contact costs
40 reward points. The clearance penalty rises to 1.5 points per second within
0.25 m. About half of training crossings use two carts moving in opposite
directions. V4 through V8 remain available for evaluation and export. Unity's action server
still uses the full stopping and heading criteria for deliveries.

## Fine-tune V9 on Kaggle

Initialize from the actor in the verified V8 best checkpoint. Fine-tuning
reinitializes the critic and optimizer for the new reward. Choose a checkpoint
on validation, then compare on the same 18 previously evaluated test layouts.

```bash
python3 learning/train.py train --host kaggle --fine-tune uc2-ppo-0a954f8bbefb --checkpoint best --device cpu --parallel-envs --steps 98304
```

## Adversarial fine-tuning

Run from `learning/`, locally. Set `OMP_NUM_THREADS=1`.

```bash
# Failure rate per layout family on random fair scenarios (add --neutral for plain layouts).
.venv/bin/python -m uc2_learning.rl.attack survey --checkpoint models/pred_astar_ppo.zip --out runs/adversarial/survey
# Hunt for failures on the train split; rows.jsonl is the input to training.
.venv/bin/python -m uc2_learning.rl.attack search --checkpoint models/pred_astar_ppo.zip --out runs/adversarial/attacks-round1 --budget 1200 --seed 7
# Teach the narrow-bay escape (PPO's exploration never finds it); writes a new checkpoint.
.venv/bin/python -m uc2_learning.rl.teach --checkpoint models/pred_astar_ppo.zip --out runs/adversarial/taught.zip
# Train it (or --resume JOB; without --start, the committed policy) with resets drawn from the failures.
python3 train.py train --adversarial runs/adversarial/attacks-round1/rows.jsonl --start runs/adversarial/taught.zip --attack-fraction 0.5 --parallel-envs --steps 2000000 --seconds 7200
```

Attacks should be searched on the checkpoint you train. An adversarial run takes the loaded
weights into a fresh PPO (4 workers of 2048 steps, batch 512, learning rate 1.5e-4) and trains
only the critic for the first 5 updates. It scores the starting checkpoint on 240 attacked
validation cases, again about every 100k steps (`hard_validation` in `progress.jsonl`), and
keeps the starting one as `best.zip` until a later one does better. Its checkpoints can only
be resumed for training with `--adversarial`.

The older 640-scene `uc2_learning.rl.attack exam` command remains in the module for history only.
Do not use that old exam to select checkpoints or claim progress.

### Static aisle imitation lesson and paired evaluation

Run from `learning/` with `OMP_NUM_THREADS=1` and a trusted local vector V13 checkpoint at
`runs/adversarial/taught.zip`. Every output directory must be a fresh path strictly inside
`learning/runs/`. The block below stops after `select`.

```bash
(
  set -e
  export OMP_NUM_THREADS=1
  BASE=runs/adversarial/taught.zip
  run_select() {
    .venv/bin/python -m uc2_learning.rl.paired run select --checkpoint "$1" --out "runs/adversarial/select-$2" --workers 6
  }
  run_select "$BASE" base
  for SEED in 11 22 33
  do
    SPEC="runs/adversarial/aisle-s${SEED}"
    SW="runs/adversarial/switch-s${SEED}"
    .venv/bin/python -m uc2_learning.rl.aisle --checkpoint "$BASE" --out "$SPEC" --seed "$SEED" --workers 6 --episodes 96 --steps 2400 --narrow-samples 128
    run_select "$SPEC/student.zip" "aisle-s${SEED}"
    .venv/bin/python -m uc2_learning.rl.paired compare runs/adversarial/select-base "runs/adversarial/select-aisle-s${SEED}"
    # Optional inference-only switch sharing the same seed.
    .venv/bin/python -m uc2_learning.rl.aisle_switch --checkpoint "$BASE" --specialist "$SPEC/student.zip" --out "$SW" --seed "$SEED" --workers 6 --episodes 96 --steps 1500
    run_select "$SW/student.zip" "switch-s${SEED}"
    .venv/bin/python -m uc2_learning.rl.paired compare runs/adversarial/select-base "runs/adversarial/select-switch-s${SEED}"
  done
)
```

The static aisle lesson runs two-pass actor-only imitation on train splits with Adam at 2e-4,
smooth L1 loss with beta 0.1, 128 aisle rows from a 0.5 m route follower, and 384 retention rows
from the seven non-aisle families using untouched source raw means. Setting `--narrow-samples 128`
reserves 128 retention slots per step for cumulative `bay_narrow` observations and leaves 256 for
all retention observations. `log_std` and critic weights stay frozen.

The optional switch keeps both actors frozen and trains only a `72-64-32-1` ReLU binary gate on
the newest 72 lidar ranges (`1 - obs[:, -1, :72]`). It selects the specialist when the gate logit
exceeds `log(19)`, matching an uncalibrated sigmoid score above 0.95. It uses no scene label at
prediction, supports deterministic inference only, and cannot resume PPO training.

The paired suites `select`, `confirm`, `recheck`, and `final` contain 300, 300, 300, and 1500
scenes with disjoint base seed ranges and pinned manifest fingerprints. Each suite allocates half
to static families (`open`, `box`, `aisle`, `bay`, `racks`) with neutral knobs and half to cart
families (`crossing`, `aisle_traffic`, `warehouse`). Within each cart family, half stay neutral
and half use effective attack knobs whose built layout differs from the same-seed neutral build.
`confirm` and `recheck` are two independent validation sets reserved for different experiments,
such as the shared actor and the frozen switch. Never reselect from either suite. A failed
candidate never retries on the other suite. An independent intervention may use its own fresh
suite. `fair()` first checks starting mover clearance above 0.30 m, then returns true immediately
for `"traffic"` layouts. For scripted movers it runs a 0.1 m grid expansion every 0.3 s that
ignores robot turning and grows reach on both axes per step, making reachability an approximation.

`paired compare` checks complete frozen manifests, exact case metadata, and one checkpoint hash
per directory. It prints Wilson 95% failure intervals, exact two-sided paired McNemar p-values via
`math.comb`, and `net_gain` equal to baseline failures minus candidate failures. A positive
`net_gain` means the candidate failed fewer times. After freezing one final candidate, run
`paired run final` with `--release` for both baseline and candidate into fresh directories, then
run `paired compare`. The command writes a single-use reservation keyed by file SHA-256 in
`runs/adversarial/final_registry.json` before scoring and keeps that reservation even on
interruption. Never tune on `final`.

Export a chosen checkpoint to a new local ONNX path using
`.venv/bin/python -m uc2_learning.export.scratch_policy CHECKPOINT runs/adversarial/policy.onnx`.
Unit tests and synthetic checks make no safety or driving performance claims.

### Adversarial PPO on non-yielding carts

[NEURAL_PPO.md](NEURAL_PPO.md) holds the decision rule, fixed before training. `neural_ppo.py` trains every weight of the network from the taught policy. Lidar tracks of the carts enter through zero-initialized weights. Each loop searches for cart scenes the current network fails, runs 393,216 PPO steps on those scenes plus ordinary ones, and penalizes drift from the taught actions on static scenes. The actor and critic gradients are clipped apart. A single clip reduced the actor's gradient to about 0.2% of its size, so the drift penalty would have outweighed it.

```bash
python -m uc2_learning.rl.neural_ppo --seed 11 --out runs/adversarial/neural-v2/seed-11   # also 22 and 33
python -m uc2_learning.rl.neural_exam runs/adversarial/neural-v2 --release                # applies the rule once
```

**No model passed, and the final exam is still sealed.** Failures on the selection suite, 150 cart and 150 static scenes. The taught policy fails 89 and 10.

| Seed | Loop 1 | Loop 2 | Loop 3 |
|---|---|---|---|
| 11 | 90 / 8 | 83 / 9 | 83 / 10 |
| 22 | 85 / 10 | 85 / 9 | 89 / 9 |
| 33 | 93 / 10 | 89 / 8 | 91 / 10 |

Seed 11, loop 2 ranked first. On 300 fresh scenes it failed 90 cart scenes against 87 for the taught policy (8 fixed, 11 newly failed, p = 0.65) and 7 static scenes against 8. The gain on the selection suite did not repeat. Static skills held, including the narrow bays. ONNX export and the live node do not support the track inputs.

## Start a fresh job on Kaggle

Run from the repository root. The launcher submits a private job and downloads verified
artifacts. No Unity, ROS, graphics, or interactive notebook setup is needed.

```bash
python3 learning/train.py benchmark --host kaggle --device cpu --parallel-envs --steps 10240
python3 learning/train.py train --host kaggle --device cpu --mode vector --parallel-envs --steps 98304 --seconds 1800
```

For a CUDA comparison, run the same benchmark with `--device cuda`. CUDA moves policy
inference and optimization to the GPU. Lidar, scan mapping and physics run on the CPU.
Compare the reported transitions per second and peak memory before selecting the device.
Previous assisted vector benchmarks used a different workload.

To resume, fill in the job ID printed by the training command. The recipe, input mode,
seed, worker count and rollout carry over. Steps are additional transitions and round up
to a complete rollout. Run in completed chunks so the last checkpoint is recoverable.

```bash
read -rp "Scratch training job ID: " JOB
python3 learning/train.py status "$JOB"
python3 learning/train.py evaluate --host kaggle --resume "$JOB" --checkpoint best --split validation
# Extend to 196,608 total only if arrivals repeat and contacts drop.
python3 learning/train.py train --host kaggle --resume "$JOB" --device cpu --steps 98304 --seconds 1800
```

A run may end early at its wall budget. Read `step` and `budget_reached` before deciding
how many transitions to add next. The final count can overshoot by one rollout.
A resumed job that never improves may have only `latest.zip`. The strongest checkpoint
can still be in a parent job.

Use `--dry-run` to build the notebook without submitting.

## Check progress and generalization

- `report.json` gives arrivals, contacts and timeouts by layout family.
- `progress.jsonl` gives per-case reward terms, clearance, reverse distance, idle time and PPO diagnostics. Training episode rows include `start_distance_m` so successes can be compared by initial goal distance.
- `validation.pdf` shows one case per page. Evaluation places PPO alongside direct goal-seeking at the same scale and marks walls, goals, and cart routes.
- `metrics.png` charts loss, approximate KL, action saturation and training outcomes.
- `latest.zip` contains the current model and optimizer. `best.zip`, when present, is selected by more validation arrivals, then fewer contacts and quicker arrivals.

Compare the 100k pilot with later checkpoints on validation. Inspect high-return cases
that timed out for waiting, spinning or repeated near-goal passes. The default 12-case
validation suite is a small progress check. After choosing a policy, run the separate
18-case suite by changing `--split validation` to `--split test`. Add matched Unity
deliveries and multiple training seeds before claiming generalization.

## Local and Colab runs

Local scratch defaults to one serial CPU environment. On WSL use that default for
short checks. On an RTX 3050 compare `--device cuda` only after establishing CPU throughput.
On Apple Silicon use CPU first and benchmark `--device mps` if PyTorch reports MPS support.

```bash
python3 learning/train.py benchmark --workers 1 --serial-envs --steps 2048
```

To use the same runner in Colab, build the portable learning bundle locally.

```bash
cd learning
python3 -m uc2_learning.packaging --output /tmp/uc2-learning.tar.gz --verify
```

Upload that bundle to Colab and run the following in a shell cell. For a longer job,
keep completed `runs/ppo/<job-id>` directories on persistent storage. Restore a whole
directory before resuming so the runner can verify the checkpoint.

```bash
mkdir -p /content/uc2-learning
tar -xzf /content/uc2-learning.tar.gz -C /content/uc2-learning
cd /content/uc2-learning
python -m pip install -e .
python train.py train --device cpu --workers 1 --serial-envs --steps 2048
```

## Run a selected policy in Unity

Download and verify the training job, then export a trusted checkpoint. The ROS Python
environment needs NumPy and ONNX Runtime. Use the sourced ROS workspace and the same
repository checkout for the scan encoder.

```bash
read -rp "Scratch training job ID: " JOB
python3 learning/train.py export "$JOB" --checkpoint best --output /tmp/uc2-scratch.onnx
roslaunch unity_slam_example unity_slam_example.launch scratch_policy:=/tmp/uc2-scratch.onnx perception:=false rviz:=false
```

The scratch node serves `/move_base` and publishes directly to `/cmd_vel`. It stops on
invalid or stale inputs and cancellation. The launch retains the delivery queue so it can
send pickup, dropoff and home goals. Use the classical launch without `scratch_policy`
for the DWA baseline.

## Archived experiments

Earlier teaching and curriculum experiments remain reproducible by selecting
`--recipe assisted` or `--recipe legacy`. Reports for archived runs remain accessible by
job ID through `status`.

### Train dead-end escapes from the verified 151k checkpoint

The Level 3 entry checkpoint completed nine of ten obstacle goals and nine of ten empty-aisle goals without contact. Its first dead-end replay completed zero of ten goals. The robot spent about 115 of 120 simulated seconds nearly stationary.

Resume the 151k checkpoint with short escape practice. The demonstration teacher first backs out of the bay and then follows an A* route to the goal. The policy learns from examples with varied starting positions and goals on both sides. During PPO, it rehearses the escape actions alongside actions from the validated empty-aisle and obstacle policy. During evaluation the learned policy chooses both drive and steering under the same velocity guard and speed caps.

```bash
python3 learning/train.py train --host kaggle --resume uc2-ppo-46aa36e35e8d --escape-curriculum --device cpu --steps 49152
```

The run starts in Stage 3A. Two complete short-escape rounds with at least nine arrivals and zero contacts qualify for the full dead-end suite. Both earlier suites must also retain at least nine arrivals with zero contacts at each promotion check. The same retention checks apply before promotion from the full dead-end suite. The report records the average measured reverse distance, compares PPO with direct goal-seeking on the same cases, and sets `escape_target_met` when the full dead-end suite passes and the earlier detour target still holds.

Subsequent resumes inherit the escape curriculum and rehearsal data. Use `--checkpoint best-3A` to restore the strongest saved short-escape checkpoint. For a short local check use `--serial-envs` so the simulators share one process.

### Train detours from the verified 102k checkpoint

At 250k the old curriculum had zero arrivals and three contacts on the ten Level 2 tests. The robot spent 90 of 100 simulated seconds nearly stationary in front of the box. It retained straight braking but fell from nine arrivals to two on the fixed empty-aisle suite. Training started with full obstacle routes, and the action rehearsal stopped on entry to Level 2. The obstacle reward already penalized the stalled behavior.

Start from the verified 102k Stage 1G checkpoint and enable short detour practice. The initializer learns from A* demonstrations around boxes, posts, rack ends, and narrow aisles. A* runs only while collecting training labels. PPO controls both actions using the same observations and velocity limits. Level 2 updates rehearse both the new detour actions and the earlier empty-aisle actions. Two successful rounds move short detours into the full obstacle curriculum. Promotion checks also require the earlier empty-aisle performance to hold.

```bash
python3 learning/train.py train --host kaggle --resume uc2-ppo-10ee9680ad1e --detour-curriculum --device cpu --steps 49152
```

A resume from the resulting job inherits the detour option and rehearsal samples. Use `--checkpoint best-2A` if a saved short-detour checkpoint is needed. Run long training on Kaggle. Use `--serial-envs` for a short local restore, so the existing simulator count stays compatible with the checkpoint and the simulators share one process.

#### Check whether PPO beats direct goal-seeking

The report compares both controllers on the same ten fixed empty-aisle goals and same ten fixed Level 2 goals. Both use the same dynamics, guard, speed caps, and arrival rules. Rank fewer contacts first, then more arrivals. Compare mean time only when both controllers complete the same goals. The report also gives paired arrival times even when the winner is decided by completion.

`detour_target_met` requires at least nine arrivals out of ten in **each** suite with zero contacts, plus a win against direct goal-seeking on Level 2. Empty-aisle performance is tracked separately so a successful detour policy can still be checked for basic steering and braking. This test compares against the original direct controller. ROS DWA has its own matched comparison.

### Train with the assisted PPO recipe

Use this recipe for a fresh Level 1 run. It initializes the policy from successful empty-aisle trajectories and corrects actions on states visited by the learned policy during initialization. PPO then controls both drive and turn. Short supervised updates during Level 1 rehearse actions from the initialized policy. The checkpoint stores the rehearsal examples for resume. The demonstrations use the headless simulator and training split. Their transitions are logged separately from the PPO budget.

The recipe uses V2 rewards with current command limits of 0.35 m/s forward, 0.05 m/s reverse and 0.70 rad/s turning. Start a fresh run at these limits because the same action now produces a different physical command. Older checkpoints can still be evaluated at the speed limits they were trained with. The original 100k policy often commanded less than one tenth of its forward limit and lost its braking behavior after larger PPO updates. The assisted recipe separates the actor and critic encoders, reduces the learning rate from 0.0003 to 0.0001 and stops PPO epochs early using a target KL of 0.012. The arrival checks still require pose alignment and three stopped decisions. Validation pairs opposite headings when learning turns and selects the best practice checkpoint by arrivals. Successful arrival time and remaining distance break ties.

From the repository root, run the 102,400-step CPU check first.

```bash
python3 learning/train.py train --host kaggle --recipe assisted --device cpu --parallel-envs --steps 102400 --seconds 1800
```

In `report.json`, check for at least 9/10 straight arrivals, useful turns on both sides, and progress on the fixed all-direction suite. Once those checks are satisfactory, replace `PASTE_JOB_ID` with the printed training ID. Replace `897600` with the difference between one million and the reported step if the first job stopped early.

```bash
python3 learning/train.py train --host kaggle --resume PASTE_JOB_ID --device cpu --steps 897600 --seconds 10800
```

A fresh one-million-step run uses the same recipe with `--steps 1000000 --seconds 10800`. Step counts round up to a full rollout. The budget includes multiple curriculum stages. Safety and completion gates determine stage advances. If a stage regresses, compare `latest.zip` with `best.zip` and the stage archives, such as `best-1B.zip`. Use `--checkpoint best-1B` with the job containing that archive to restore it. An earlier job can still hold the strongest checkpoint.

#### CPU and GPU

The NumPy simulator stays on CPU with either device. The current vector network is small, so optimize simulator throughput first. Four independent CPU worker processes use more RAM. Compare `--parallel-envs` and `--serial-envs` on the same host if throughput is lower than expected. Run matched benchmarks to decide whether CUDA helps on your machine.

```bash
python3 learning/train.py benchmark --host kaggle --recipe assisted --device cpu --parallel-envs --steps 10240
python3 learning/train.py benchmark --host kaggle --recipe assisted --device cuda --parallel-envs --steps 10240
```

Compare `steps_per_second`, `rollout_seconds` and `optimization_seconds` in the reports. If CUDA is faster, replace `--device cpu` with `--device cuda` in the training or resume command. Kaggle's GPU allocation is requested automatically. For a short local check, omit `--host kaggle` and pass `--workers 1 --serial-envs`. Run it on its own so WSL and the editor have memory available. Use Kaggle for longer training. On Apple Silicon the vector recipe can use CPU. The optional local `--device mps` benchmark can measure whether Metal helps on that Mac.

#### Recheck the command limits locally

The headless simulator, DWA, and the Unity ROS command path use the same forward, reverse, and turn limits. The recorded Step 4 baseline used the earlier 0.20 m/s forward and 0.50 rad/s turn caps. Use a separate output file for a new DWA benchmark. Use `--current-limits` in the Step 13 motion check to exercise the new caps, including the wall-braking case. The default motion suite replays the original commands for comparison with the earlier Unity capture.

### Compare the gradual curriculum with rewards V2 and V3

Keep the original V1 100k job `uc2-ppo-199861c52779`, V2 26k job `uc2-ppo-b0bc51ef9888` and V2 100k job `uc2-ppo-6a4b09cc0745`. The historical legacy recipe defaults to reward V2 and the original curriculum. Run these two fresh jobs separately from the repository root, using the same seed and transition budget.

```bash
python3 learning/train.py train --host kaggle --recipe legacy --curriculum gradual --reward-version 2 --seed 11 --steps 51200
python3 learning/train.py train --host kaggle --recipe legacy --curriculum gradual --reward-version 3 --seed 11 --steps 51200
```

A resume inherits the reward version and curriculum. Switching either requires a fresh run. The V1 model remains available for evaluation only. Append `--dry-run` to prepare each private notebook offline.

#### What changes

PPO keeps full drive and turn control. Both experiments use fixed feature scaling, the same PPO hyperparameters and the existing simulator arrival check. The robot must remain within 0.25 m and 0.25 rad with linear and angular speeds at or below 0.02 m/s and 0.02 rad/s for three consecutive decisions.

| Stage | Practice | Promotion metric |
|---|---|---|
| 1A | Straight, 0.35–0.55 m | Enter target radius |
| 1B | Straight, 0.35–0.85 m | Full arrival |
| 1C | Offsets up to 0.35 rad | Full arrival |
| 1D | Turns up to 90° | Full arrival |
| 1E | All directions, finish facing direction of travel | Full arrival |
| 1F | Turns up to 90°, arbitrary final heading | Full arrival |
| 1G | Original mix of forward and all-angle practice | Full arrival on fixed all-angle suite |

Stages 1A–1F use ten deterministic practice cases every 8,192 steps, rounded to rollout boundaries. Two consecutive rounds must pass at least nine cases with zero contacts. From 1B onward, 20% of Level 1 practice samples earlier stages. The fixed Level 1 suite still runs every 25,000 steps for checkpoint selection and controls promotion at 1G. The original Levels 2–6 follow. A final two-case sample between scheduled rounds cannot promote a policy or select a best checkpoint.

V3 changes only empty-aisle shaping. It increases progress weight, uses a bounded change in near-goal alignment and braking potential, and penalizes lack of new progress after one second outside the goal. Turning toward the target can reduce rotation cost. Excess rotation beyond one full revolution has an additional cost in the empty aisle. Reverse commands remain available. These are experimental choices.

#### Read the results

- Open `validation.pdf` for one page per suite and controller. Check paths, idle time away from the target, reverse fraction, rotation, final heading error and reward components.
- `trajectories.jsonl.gz` contains one record per case with goals and robot poses in metres and radians at 0.1 s intervals including the start. Timeout labels describe the furthest milestone achieved during a single-goal episode.
- `report.json` groups exploratory training outcomes by sampled difficulty and lists deterministic validation outcomes separately. The stage in the report is for the next rollout. The suite label identifies what was evaluated.
- `metrics.png` and `progress.jsonl` include PPO exploration, entropy loss, value loss, explained variance, approximate KL, clipping, learning rate and action saturation.

Compare the ten-case `level-1` rounds at 26,624 and 51,200 steps. Prioritize arrivals and contacts, then closest and final distance, heading, inactivity and settling. Raw rewards use different scales. Check for circling, drifting, and stopping far away. Review both job IDs before extending a promising run by 49,152 steps to 100,352. Repeat the selected setup from scratch with seeds 22 and 33 before deciding on 500k. Keep held-out tests sealed.

### First session

1. Benchmark CPU. This discards the temporary policy after timing one warm-up rollout plus 10,240 measured transitions and 400 optimizer steps. Evaluation is timed separately.

   ```bash
   python3 learning/train.py benchmark --host kaggle --recipe legacy
   ```

2. Wait for **Verified** and save the printed job ID. If this fails, stop and share the error and job ID with Codex. Keep all credentials private. If the benchmark succeeds, start a fresh smoke run.

   ```bash
   python3 learning/train.py train --host kaggle --recipe legacy --steps 10000
   ```

3. Verify cross-session restore. Replace TRAIN_JOB with the smoke **training** ID. Keep the original job available as a private notebook input. The new job checks the SHA-256 digest and compares a saved inference result before starting a fresh rollout.

   ```bash
   python3 learning/train.py train --host kaggle --resume TRAIN_JOB --steps 2048
   ```

   Expect start_step 10240 and step 12288 with the default settings. A smaller step count is possible if the soft time budget was reached. The cost of checkpointing and validation is included in training time.

4. Send Codex all three IDs. Suggested message

   > Review the benchmark JOB1, training JOB2 and restore JOB3 under learning/runs/ppo. Verify the checkpoints, metrics, action saturation and validation results. Recommend the next command and budget for a 100k pilot. Leave submission to me.

### Recovery and outputs

If the terminal disconnects, reconnect to the submitted job. This waits and retrieves results without starting another run.

```bash
python3 learning/train.py status JOB_ID
```

The local directory is `learning/runs/ppo/JOB_ID/`. Keep it and the remote notebook version for subsequent jobs. The launcher downloads and verifies the following outputs.

- `report.json` records budgets, actual steps, speed, process CPU use, peak memory, validation time and artifact hashes. CPU usage is relative to one core.
- `progress.jsonl` contains episode, update, restore and validation events. Check both action saturation rates, reverse distance, guard intervention fraction, contacts and goal error.
- `metrics.png` plots update metrics for the current job.
- `latest.zip` contains the SB3 policy and optimizer, counters, random states, curriculum, split definitions and feature schema. Features use fixed scaling. Only load checkpoints produced by your trusted runs.
- The legacy recipe selects `best.zip` on the full validation suite. The assisted recipe also saves each practice stage’s highest-ranked checkpoint with a name such as `best-1B.zip`. Keep earlier jobs with better checkpoints. Two-case smoke evaluations do not select a winner.

Training saves after complete rollouts. The assisted recipe writes checkpoints at least every 8,192 steps and after stage validation or at the job boundary. A hard Kaggle interruption can lose the entire current job. Recovery starts from the most recent completed job. Start with short jobs. The default 1,800-second budget is checked between updates and can be exceeded during validation. The first live transfer is still a test of private notebook output mounting.

### Later experiments

Each --steps value adds transitions, rounded up to the next full rollout. Keep the same worker count, rollout and seed when resuming. To reach roughly 100k from 12,288 steps, use 88,064 additional transitions, divided into smaller jobs if needed.

```bash
python3 learning/train.py train --host kaggle --resume RESTORE_JOB --steps 88064
python3 learning/train.py evaluate --host kaggle --resume PILOT_JOB
python3 learning/train.py benchmark --host kaggle --recipe legacy --mode full
python3 learning/train.py train --host kaggle --resume PILOT_JOB --mode full --steps 10000
```

Evaluation compares deterministic PPO with stopping and direct goal seeking on the same ten cases. Map transfer copies compatible vector and policy weights, initializes the CNN and starts a new optimizer. Keep a vector-only comparison. Use --device cuda only after profiling and --workers 1, 2 or 4 for comparisons. Workers are sequential by default. Use `--parallel-envs` for one simulator per process. Omit --host kaggle to run locally. Add --dry-run to prepare a notebook without sending it.

Full validation is scheduled every 25,000 transitions at rollout boundaries. Two successive rounds with at least nine successes out of ten and zero contacts advance the curriculum. Earlier cases remain in training. The six levels cover short goals, obstacles, reversing, detours, moving obstacles and seeded cart traffic with simulated pickup, dropoff and home goals. Only validation seeds 800–809 are used for scoring. Keep held-out tests sealed. These historical policies use their original guarded simulator evaluations.

### Local checks

Seed 11 CPU vector benchmarks measured 499 transitions/s and 705 MiB peak RSS with one environment, and 535 transitions/s and 714 MiB with four. These are local measurements of the training loop. Use the hosted benchmark to estimate Kaggle time. Learning quality, long-run checkpoint selection, curriculum progression, GPU performance and real hosted transfer still require experiments.
