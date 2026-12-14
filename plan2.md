# UC2 warehouse navigation with reinforcement learning and a world model

Train the robot to slow down for a crossing cart and resume when the aisle clears. Start
with a reinforcement learning (RL) policy using Proximal Policy Optimization (PPO). Then
test whether a world model improves those decisions by predicting how traffic responds
to different speeds.

This simulation-only extension to [the original plan](plan.md) has 34 steps. Mark each
checkbox when you can reproduce the result. Model sizes, training budgets and acceptance
thresholds are starting points. The new training tools and launch options are planned work.

| Steps | Task | Result |
|---|---|---|
| 1–4 | [Baseline and data](#baseline-and-data) | A reproducible reference run and a replayable episode |
| 5–7 | [Headless setup](#headless-setup) | One training package for Colab, Kaggle and local runs |
| 8–13 | [Warehouse simulator](#warehouse-simulator) | A seeded Gymnasium environment that runs without graphics |
| 14–17 | [PPO training](#ppo-training) | A frozen speed policy and validation results |
| 18–20 | [Local policy validation](#local-policy-validation) | A tested ROS integration and a Unity comparison |
| 21–26 | [World model](#world-model) | A measured forecast of how traffic responds to different actions |
| 27–30 | [Planning and headless verification](#planning-and-headless-verification) | A planner that can rank choices and recover from errors |
| 31–34 | [Final comparison](#final-comparison) | A reproducible result and a documented controller choice |

**Headless runs on Colab and Kaggle.** Both hosts must support the complete learning
pipeline from seeded simulation through training, planning, evaluation and export.
Start with steps 2–3 for the data format and splits, then 5–12 and 14–17 for PPO.
Continue with steps 21–29 for the world model and planning. Use the Python simulator
throughout. Run ROS and Unity checks separately on a local machine before making claims
about the real navigation stack.

## Baseline and data

### Step 1. Record the current navigation configuration

The starting point is repository revision `88d91af`. Pin the actual revision used in each run.

| Existing component | What to preserve or reuse |
|---|---|
| [Navigation launch](catkin_ws/src/unity_slam_example/launch/unity_slam_example.launch) and [planner configuration](catkin_ws/src/unity_slam_example/config/move_base.yaml) | SLAM or saved map with AMCL, Navfn route, Dynamic Window Approach (DWA) at 10 Hz, reverse limiter and final velocity guard |
| [Perception settings](catkin_ws/src/unity_slam_example/config/perception.yaml) and [predictor](catkin_ws/src/unity_slam_example/unity_slam_example/predicted_obstacles.py) | Fused tracks, constant-velocity forecasts every 0.2 s for 2 s and a 6 × 6 m local grid |
| [Scenario runner](catkin_ws/src/unity_slam_example/test/scenarios.py) and [traffic generator](catkin_ws/src/unity_slam_example/test/busy_traffic.py) | Real ROS planner against a simulated robot, seeded carts, body clearance, traffic waits and stall metrics |
| [Unity movers](UnityProject/Assets/Scripts/WarehouseMover.cs) and [Unity monitor](catkin_ws/src/unity_slam_example/test/unity_stall_monitor.py) | Interactive traffic, physical validation and per-goal timing |
| [Delivery workflow](docs/delivery_requests.md) | FIFO requests, pickup, transfer, dropoff, home, cancellation and failure handling |

Save the launch arguments, map, perception settings and planner parameters in a run manifest.
Keep the original command path available throughout the project.

- [ ] **Check** — The manifest identifies the exact code and settings used for a baseline run.

### Step 2. Set aside the evaluation scenarios

Keep ground truth out of policy inputs. Save complete episodes before splitting them into
windows. Group all branches from a shared starting state into the same split.

| Partition | Proposed traffic seeds | Use |
|---|---|---|
| Historical | 0–14 | Reproduce the published baseline and debug instrumentation |
| Train | 100–799 | PPO rollouts and model fitting |
| Validation | 800–899 | Select checkpoints, thresholds and reward weights |
| Held-out test | 900–929 | One final paired comparison after models are frozen |

Also reserve a new aisle geometry and a different cart behavior for generalization tests.
Fixed scenes such as `cross` need explicit changes to timing, speed or layout for distinct
examples. Changing the traffic seed alone does not vary their scripted trajectories.

- [ ] **Check** — A split test confirms that no seed or parent scenario appears in more than one partition.

### Step 3. Log one complete episode

At every 0.1 s decision, use simulation time and the latest available messages at or before
the decision. Store acquisition time, receipt time, message age and missing-data flags.
A `Twist` has no header, so record its receipt time and a monotonically increasing decision
ID in the controller diagnostics. Mark ambiguous matches and exclude them from action labels.

| Record | Fields |
|---|---|
| Episode | ID, parent scenario ID, split, scene, seed, map, source simulator, software revision, model hashes |
| Observation | Scan, odometry, TF, route, goal, tracked boxes and IDs, normalized features, observation timestamp |
| Command stages | DWA proposal, chosen speed fraction, proposed twist, reverse-limited twist, guarded `/cmd_vel`, measured next velocity |
| Outcome | Progress, reward components, clearance, contact, traffic wait, stall, recovery, goal result, terminal reason |
| Training labels | Simulator poses, actor IDs, actor extents, contact events and future states in a separate label stream |

Implement the recorder in Python with a local ROS adapter. Leave fields for unavailable
models empty. Use a short scripted episode to test the format before collecting more data.

- [ ] **Check** — Replay one episode in timestamp order and trace a command from proposal to measured motion.

### Step 4. Run the local ROS benchmark

- Add JSONL output for every trial with the scene, seed, configuration, timing and status.
  The current summary prints the maximum time, so calculate the mean from individual runs.
  Preserve crashes and timeouts in the denominator.
- Seed scan noise separately. The existing traffic seed controls cart motion. It does not
  make ROS scheduling deterministic. Repeat comparable trials and record run order.

These commands use the existing scenario runner. Run from the built workspace in a ROS
Noetic shell with `devel/setup.bash` available. The runner starts its own ROS masters.

```bash
source devel/setup.bash
cd src/unity_slam_example
python3 test/scenarios.py cross cross_fast headon aisle_narrow --runs 3 --parallel 1
python3 test/scenarios.py busy --runs 15 --seed 0 --parallel 1
python3 test/scenarios.py overtaken sweeper goal_at_box --runs 3 --parallel 1
python3 test/scenarios.py busy --slam --runs 3 --seed 0 --parallel 1
```

- Start with one worker and keep `--rate` fixed across variants.
- Keep known-map and live SLAM runs separate. Record empty plans, recoveries and transform
  failures. The runner's default scenario uses a known empty grid plus sensor updates.

The [recorded ROS trials](docs/obstacle_avoidance.md#busy-warehouse-choosing-the-local-planner)
reached the goal in 15/15 `busy` runs, averaging 119 s. Four had a non-traffic stall over 3 s.
The closest cart clearance was 0.19 m. The `overtaken` and `sweeper` stress cases still had
contact. Unity confirmation was pending. Record any differences in the new runs.

**Scope limit.** Speed control can change when the robot reaches an intersection. It cannot
steer out of a cart's way, move when DWA commands zero, or repair a lost global route.
Classify baseline stalls by cause using the command log. If DWA already commands zero throughout most
stalls, prioritize earlier yielding and measure guard interventions as a secondary outcome.
Keep localization failures and the two contact stress cases visible in the report.

- [ ] **Check** — Save per-run results and identify examples of a traffic wait, a DWA stop and a guard intervention.

## Headless setup

### Step 5. Create the Python package

Create a standalone `learning/` package with NumPy, Gymnasium,
Stable-Baselines3 (SB3), PyTorch and export tools. Start with Python 3.11 locally.
Validate each hosted runtime, record the actual Python and package versions and freeze
a tested dependency set per platform. Keep Noetic's Python environment separate.

Use the [file layout](#proposed-file-layout) at the end of this plan. Add a small
configuration reader that prints the resolved seed, device, input folder and output folder.

- [ ] **Check** — Import the package and read a configuration in a clean Python environment without ROS or Unity.

### Step 6. Configure the training devices

Start PPO on the CPU of the selected host. Benchmark an accelerator for world model
training. Use the same scripts on Colab, Kaggle, an RTX 3050 or an Apple Silicon Mac.
Keep the final ROS and Unity comparison local.

| Platform | First workload to try | Practical setup |
|---|---|---|
| Local CPU | Environment tests, PPO, baseline scoring, ONNX checks | Start with 1 environment, benchmark 2 and 4. Leave CPU capacity for ROS when running it. |
| RTX 3050 | GRU training and repeated experiments | Check actual VRAM with `nvidia-smi` and CUDA availability in PyTorch. Start in FP32 with 32 sequences per batch. Halve the batch on memory pressure. |
| Apple Silicon | CPU PPO and native PyTorch MPS for the GRU | Train in a native macOS environment outside the ROS Docker container. Check `torch.backends.mps.is_available()`, try 16 sequences in FP32 and compare with CPU. Use CPU if unsupported operations or overhead dominate. |
| Google Colab | Headless CPU or GPU jobs from a single Run all | Stage code and shards under `/content`. After initial storage authorization, automatically copy verified checkpoints and metrics to persistent storage such as Drive. Test restoring into a fresh runtime. |
| Kaggle | Repeatable, versioned training runs | Attach private, versioned inputs, resolve their mounted paths, write under `/kaggle/working`, save a completed notebook version and retrieve its outputs. Attach the saved checkpoint to the next run. |

The small policy may spend most of its time generating transitions. Measure the full training
loop before allocating a GPU. See [Stable-Baselines3 PPO guidance](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html),
[PyTorch installation options](https://pytorch.org/get-started/locally/) and
[PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html).
Accelerator availability and session length can vary. Plan around resumable jobs using the
[Colab FAQ](https://research.google.com/colaboratory/faq.html),
[Kaggle inputs](https://github.com/Kaggle/kagglehub) and
[Kaggle notebook outputs](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#kaggle-kernels-output).

Keep machine-specific paths and device choices in separate profiles. Use the same feature
schema and simulator settings across profiles.

- [ ] **Check** — The CPU profile works on both hosts. Each available accelerator passes a small tensor computation.

### Step 7. Set up both notebook entry points

Use thin Colab and Kaggle notebooks that select paths, device,
configuration, seed and resume checkpoint. Both call the same Python modules as local
runs. Build a small archive with code, configuration and fixtures. Exclude the Unity
project, ROS build folders, credentials, detector weights and raw camera recordings.

Both notebooks must run from top to bottom after inputs and any storage permissions are
configured. All stages use the same standalone Python simulator. The default run generates
its own episodes, routes, synthetic LiDAR, noisy tracks and labels from a seed. Local ROS
recordings are optional calibration data. Bundle a reference controller and small regression
fixtures with the code. Label the hosted baseline **Python approximation** in every report.
Only the local ROS benchmark can claim a comparison with the actual DWA implementation.

| Requirement | Implementation and test |
|---|---|
| No display | Use Gymnasium with `render_mode=None`, fixed simulation ticks and no wall-clock sleeps. Run with `DISPLAY` and `WAYLAND_DISPLAY` unset. No Unity binary, ROS master, Xvfb, OpenGL, GUI libraries, keyboard input or browser dashboard required. |
| No prompts during a job | A configuration file supplies all paths, seeds, budgets and resume policy. Start a Python module as a subprocess from the notebook. Disable external tracking by default. No manual reset, file picker or interactive login inside training. |
| Independent of hardware | Default to one in-process vector environment for the smoke test. Enable multiple workers only after profiling. If CUDA is absent, use CPU. Fail clearly on incompatible data or package versions. |
| No hidden downloads | Provide an archive with code, configs, fixture data and a tested wheel bundle for the target runtime when internet is disabled. Verify hashes, import dependencies and check available disk space before starting. |
| Observable without rendering | Write progress every minute to stdout and JSONL, per-episode CSV, checkpoint hashes and a final JSON report. Record numeric trajectories for optional plots with a noninteractive backend after training. |
| Bounded execution | Set maximum steps, epochs and wall time. Stop at a completed update with enough time to save. Detect lack of progress, save diagnostics and exit nonzero on failure. A successful job writes a completion manifest last. |

**Proposed command interface.** These modules will be implemented under `learning/`.
Each notebook sets the working directory to the extracted package and supplies `RUN_DIR`
and `DATA_DIR`. The smoke configuration should finish on a CPU without a dataset download.

```bash
unset DISPLAY WAYLAND_DISPLAY
export MPLBACKEND=Agg
python -m uc2_learning.run --config configs/smoke.yaml --stages all \
  --headless --device cpu --data "$DATA_DIR" --output "$RUN_DIR" --resume auto
```

Start with a configuration-only run. Add each training stage to the same entry point as
it becomes available. Run the complete command in step 29.

**When the browser closes.** Headless means the code needs no display or human interaction
while running. Colab can reclaim a runtime, so do not assume a disconnected job will finish.
For a submitted batch run, use a saved Kaggle job or the
[Kaggle CLI submission workflow](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#kaggle-kernels-push).
Split long runs into completed jobs on either service. Never depend on a keep-alive script.

- [ ] **Check** — Run all cells on each host and save a configuration report without opening a display or prompting during execution.

## Warehouse simulator

### Step 8. Implement the robot and sensors

Create a headless Gymnasium environment with `reset(seed, options)` and `step(action)`.
Factor out the existing ray casting, body clearance, traffic and stall logic. Package the
ROS-free functions with the training archive and test them against the original fixtures.
Keep the scenario runner usable from a standard catkin workspace.

Start with the runner's 50 Hz unicycle integration, 0.3 s motor lag,
360-ray scan at 10 Hz, 0.01 m range noise and 0.25 m planning radius. Measure contact
using the body and wheel outlines. Apply each action for five physics ticks.

Start with an empty aisle. Add one fixed box, then a crossing cart, then seeded traffic.
Reset positions, velocities, actor histories and random generators between episodes.

- [ ] **Check** — Replaying a seed and a fixed action sequence reproduces poses, scan values and contact events.

### Step 9. Generate a nominal navigation command

Generate a grid route with A* on the static layout. Sample
velocity pairs within the robot limits and score their two-second arcs for path error,
goal progress and clearance against synthetic scans and predicted tracks. Return zero
if no arc is feasible. Recompute after each intervention. This controller must work with
no recordings. When available, use local DWA examples to calibrate its parameters.

Use the name **Python approximation** in hosted results. Save the sampled commands for
comparison with the local ROS planner.

- [ ] **Check** — On a clear route the robot moves forward. With every arc blocked it requests zero velocity.

### Step 10. Implement the five speed choices

Use a categorical policy with fractions `[0, 0.25, 0.5, 0.75, 1]`. For positive DWA
translation, multiply both forward and angular velocities by the selected fraction.
Pass stops, reversing and in-place turns through unchanged. The first policy cannot increase
DWA's speed. Check very slow commands on Unity's wheels for unintended stalls.

Match the [reverse budget](catkin_ws/src/unity_slam_example/unity_slam_example/reverse_limit.py)
and [guard calculations](catkin_ws/src/unity_slam_example/unity_slam_example/guard_math.py).
Pass the configured 0.25 m radius explicitly. Test the same fixtures in Python and ROS.

- [ ] **Check** — Tests cover all five fractions, an in-place turn, a reverse command and a guard stop.

### Step 11. Build the observation vector

Use one finite FP32 vector per decision. Use metres, seconds and radians. Transform positions
to `base_link` at decision time, rotate obstacle velocities from `odom` into the same axes
and preserve the robot's own velocity separately.

| Features | Count | Encoding |
|---|---:|---|
| LiDAR | 72 | Minimum valid range per 5° sector from the forward axis, clipped at 6 m and divided by 6. Treat positive infinity as no hit. Reject unusable scans. |
| Measured motion | 2 | Linear and angular velocity from `/odom` |
| Route | 2 | Distance and bearing to a waypoint 1 m ahead along `/move_base/NavfnROS/plan`, or its end if closer |
| DWA proposal | 2 | Current linear and angular command |
| Nearby actors | 48 | Six slots with x, y, vx, vy, length, width, confidence and validity. Sort by distance with track ID as tie-breaker. Pad missing slots with zeros. |
| Previous command | 2 | Last guarded linear and angular command, zero at reset |
| **Total** | **128** | Save feature ordering, clipping, units and normalization with the model |

Use the existing `tracks_from_detections` conversion because velocity is encoded in the
hypothesis pose. Preserve the original detection IDs alongside the features. Fit any learned
normalization on training episodes only. Test left/right orientation, angle wrapping, scan
offset, missing tracks, stale transforms and values near the clipping bounds.

- [ ] **Check** — Every accepted sample has 128 finite FP32 values. Changing hidden simulator labels leaves the input unchanged.

### Step 12. Implement rewards and episode endings

Start with these reward terms. Save the individual terms so a high score can be explained.

| Term | Initial reward |
|---|---:|
| Reach the correct goal once | +100 |
| Contact, including dynamic actors | −100 |
| Signed progress along the route in metres | +10 × progress |
| Elapsed simulation time | −0.1 × seconds |
| Body clearance below 0.20 m | −0.5 × seconds × fraction of margin lost |
| Non-traffic stall | −1 × stalled seconds |
| Abrupt change of speed fraction while controlling | −0.05 × absolute change |

Calculate progress on the same route segment for both endpoints of a step. Reset the
reference after replanning to prevent artificial reward. Apply the existing traffic-wait
rule and first/final turn exclusions to the stall term. Check for stopping forever, creeping,
oscillation and reliance on repeated guard stops. Report timeouts separately from success.

Terminate on goal or contact, record which occurred and prioritize
contact on simultaneous events. Truncate at the external scene time limit, preserving
the final observation for bootstrapping. Track cancellations, stale inputs and simulator
faults separately. See [Gymnasium time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).

- [ ] **Check** — Tests distinguish a valid wait from a stall, contact from arrival and an external timeout from termination.

### Step 13. Check simulator behavior against ROS

Compare forward, reverse, turn and stop frequencies, speed errors,
route completion and stop locations on validation scenes. Start with a target of at
least 90% agreement on stop versus forward decisions on matched samples. Report the
confusion matrix, especially rare stops. If the mismatch is large, narrow the pilot to
crossings and collect fresh on-policy rollouts locally with real DWA before promotion.

Keep this comparison local. The hosted jobs can continue with synthetic fixtures even if
the real planner needs further investigation.

- [ ] **Check** — Save the mismatch report and list which scenarios are suitable for transfer to ROS.

## PPO training

### Step 14. Set up the first PPO run

| Parameter | Starting value |
|---|---|
| Policy | SB3 PPO, separate actor and critic MLPs, two 128-unit layers each |
| Rollout | 4 environments × 512 steps, minibatch 128, 5 training epochs per update |
| Optimizer | Learning rate 0.0003, discount 0.995, GAE lambda 0.95, clip 0.2, entropy coefficient 0.01 |
| Budget | 10k-step smoke test, 100k-step pilot, then 0.5–2 million steps per seed if validation improves |
| Validation | Every 25k transitions, deterministic action selection, fixed validation cases, keep the best eligible checkpoint |
| Training seeds | 11, 22 and 33, independent of traffic and sensor seeds |

PPO needs fresh interactions with the current policy. Use recorded episodes for simulator
calibration, supervised prediction and debugging. For a cheap comparison, add a hand-written
rule that slows for a projected crossing and resumes when it clears. Retain it if it performs
as well as the learned policy.

Run two small updates in one environment on each host before increasing the rollout size.
Use an always-stop policy to check that the progress metric rewards movement.

- [ ] **Check** — Both hosts produce finite losses and an episode report. A clear-route run makes more progress than always stopping.

### Step 15. Save and restore a checkpoint

Aim for at most 10 minutes of lost work. Save a
temporary bundle, validate it, then publish it as `latest`. Keep `best` separately.
Use short completed jobs on Kaggle. A checkpoint left only on a temporary disk can vanish.

Restore model, optimizer, schedules, step count, random
states, curriculum, normalization statistics and split manifest. For PPO, save the SB3
archive and start a fresh rollout after reset. For the world model, restore the epoch
and sampler position. Verify a fixed evaluation batch and one update. Log the device
change and allow for floating-point differences.

- [ ] **Check** — Stop after an update, reload in a fresh session and verify that training advances from the saved step.

### Step 16. Benchmark the training loop

Time 10,000 environment steps and 100 optimizer updates after warm-up.
Record end-to-end transitions/s, sequences/s, peak memory and validation latency.
Estimate hours as remaining steps divided by measured steps/s and 3,600. For example,
one million steps at 250 steps/s takes about 67 minutes before evaluation and saving.

For a small budget, train one seed through the pilot, then spend extra compute only on the
best configuration across three independent training seeds. Avoid image-based training in
this iteration. One million 128-element FP32 observations alone take about 512 MB before
labels, actions and metadata. Store contiguous episode shards and build windows at load time.

- [ ] **Check** — A run report compares throughput and memory for the tested devices and worker counts.

### Step 17. Train on increasingly busy routes

Start with empty routes and static boxes. Add `cross`, `cross_fast`, `headon`, then 2, 5
and 10 carts. Mix earlier scenes into later runs. Advance after two validation rounds with
at least 90% completion and no contacts on the current ordinary scenes. Randomize crossing
times, visibility, motor lag and tracking delay using configured ranges. Refine those ranges with Unity measurements when available.

Compare each validation checkpoint with the unmodified controller and the simple yield rule.
Save learning curves, per-scene outcomes and failure traces. Select the checkpoint using
validation data and record its hash before beginning the world model experiments.

- [ ] **Check** — The selected policy has a reproducible validation report. The held-out test seeds remain unused.

## Local policy validation

### Step 18. Export the speed policy to ONNX

Download the selected model, feature schema, configuration, evaluation
report and checksums. Export and test locally. No live connection between a hosted
notebook and the robot is required.

The [Docker image](docker/Dockerfile) and [Ubuntu setup](scripts/setup_ubuntu.sh)
constrain ONNX Runtime for Python 3.8. Verify the installed version on each target.
For an ONNX Runtime 1.16 target, start with opset 17 and IR version at most 9. Check both
against the [ONNX Runtime compatibility table](https://onnxruntime.ai/docs/reference/compatibility.html).
Use an explicit deterministic actor wrapper following the [SB3 export guide](https://stable-baselines3.readthedocs.io/en/master/guide/export.html).
Export the policy on CPU. Test at least 1,000 recorded samples on both deployment
architectures when available. Require identical chosen actions and FP32 outputs within
a declared tolerance, initially 0.0001 absolute error.
If export fails, keep the model offline until the target can load and reproduce it.

- [ ] **Check** — The exported policy and Python policy choose identical actions on the recorded samples.

### Step 19. Test the supervisor in ROS

```text
move_base → /cmd_vel_dwa → speed supervisor → /cmd_vel_selected
                                                    ↓
                                              reverse_limit
                                                    ↓
teleop_assist ──────────────────────────────→ /cmd_vel_nav
                                                    ↓
                                              cmd_vel_guard
                                                    ↓
                                                /cmd_vel → Unity
```

- **Off by default.** Leave the original launch path intact. For active trials, remap only
  the reverse limiter's input to `/cmd_vel_selected`. Make the same change in the runner's
  embedded launch template. Keep teleoperation mutually exclusive with autonomous trials.
- **Shadow first.** Log proposed actions without publishing into the active path. Compare
  them with actual commands and evaluate intervention frequency before enabling control.
- **Fallback.** A live supervisor forwards fresh DWA commands on model errors, nonfinite
  output, missing features or a missed inference deadline. If DWA itself is stale, publish
  zero and discard delayed results. Test a supervisor crash against the Unity command
  timeout and restore baseline launch mode before retrying. Never replay the last action.
- **Timing.** Target 20 ms p95 for PPO and 50 ms p95 for the combined decision on the
  deployment CPU. Use a monotonic wall clock and a bounded worker with a 75 ms deadline
  inside the 100 ms control period. Log misses, fallbacks and queue age. Keep the guard
  downstream and keep it as the only ROS publisher to `/cmd_vel`.

Before active trials, inject a missing model, stale DWA command and slow inference. Keep
the controller in shadow mode until all fallback tests pass.

- [ ] **Check** — Shadow mode leaves commands unchanged, the guard owns `/cmd_vel` and the supervisor meets the latency target.

### Step 20. Compare PPO and DWA in Unity

Implement `EpisodeManager.cs` and `CollisionReporter.cs` for seeded resets and contact
events. Use validation scenarios for this comparison. Reserve the final test set.

- **Unity resets.** Cancel the goal, stop motion, clear episode history, reset movers and
  robot velocities, restore localization and clear stale costmaps. Wait for fresh transforms,
  scans, odometry and a new route before accepting commands. Preserve monotonic `/clock`.
  If Play restarts, [restart the ROS session](docs/obstacle_avoidance.md#run).
- In Unity, run three 10-minute busy sessions per selected controller with approximately ten
  carts. Use [the monitor](catkin_ws/src/unity_slam_example/test/unity_stall_monitor.py)
  and new contact events. Its scan-based clearance is an estimate of distance to a circle.

Run the same delivery route with and without the speed policy. Compare travel time, stalls,
contacts and guard interventions. Keep an unsuccessful policy offline for analysis.

- [ ] **Check** — Save the first RL comparison and a replay explaining one success or failure.

## World model

### Step 21. Collect interactions for prediction

A trajectory predictor can extrapolate a cart's motion. A world model for this project
must also estimate how the robot moves and how traffic responds when the robot chooses a
different speed. Start with structured state so the model fits a small local training run.

- Start with 100,000 transitions from the headless simulator. Increase toward one million
  if errors on unseen episodes are still falling. Include the nominal controller, the yield
  rule, frozen PPO and controlled exploration of every allowed speed. Keep stops, failed
  runs, close encounters and uneventful driving. Record the mixture by scene and action.
- Keep synthetic episodes separate from any local ROS trials and Unity captures.
  For local validation, add timestamped actor poses and collision callbacks in Unity.
  Use simulator IDs only for labels and scoring.

- [ ] **Check** — Count episodes by controller, speed fraction, scene and outcome. Identify missing actions before fitting models.

### Step 22. Branch from the same starting state

- Save snapshots shortly before an interaction, including robot and cart state, controller
  memory, guard inputs and random generator states. Restore each snapshot and branch into
  stop, half speed and continue. Hold the other sources of randomness fixed. Include both
  responsive carts and scripted movers that should ignore the robot.

- Assemble 1 s of observations at 10 Hz and predict the next 2 s at 0.2 s intervals.
  Associate actors by track ID in the history and match them to simulator labels. Keep
  positions in the coordinate frame fixed at the decision time, so ego turns cannot look
  like actor turns. Mask dropped tracks and never join windows across resets.

- [ ] **Check** — One saved scene yields three aligned futures. A scripted mover follows the same path in all three.

### Step 23. Score constant-velocity predictions

| Model | Inputs and outputs | Question |
|---|---|---|
| M0 · Analytic | Existing constant-velocity tracks and simulated robot motor lag | How well can current equations predict the next two seconds? |
| M1 · Recurrent predictor | History of observed tracks and ego state → future actor positions and validity | Does motion history improve forecasting? |
| M2 · World model | History plus candidate speed sequence and current DWA proposal → robot pose, speed, future actors and contact probability | Does changing the proposed action change the predicted outcome correctly? |

Implement M0 first. Extrapolate tracks and roll the robot forward under each candidate
speed. Measure position errors and footprint overlap at each prediction time. Use the
same evaluator for all three models.

- [ ] **Check** — A fixture with straight constant-speed motion has the expected displacement at every horizon.

### Step 24. Train the recurrent predictor

For M1, encode each actor with a shared multilayer perceptron. Combine the actor features
with the robot state and scans, mask missing actors and encode history with a 128-unit
gated recurrent unit (GRU). Predict ten future positions and validity flags per actor.
Use only observations available when the decision is made.

Start with Adam at 0.001 and batches of 32 sequences. Stop after 30 epochs or five epochs
without validation improvement. Use masked Huber loss for position and binary cross-entropy
for validity. Compare errors against M0 by maneuver and horizon.

- [ ] **Check** — The validation report separates straight, turning, stopping and yielding actors.

### Step 25. Condition the model on robot actions

For M2, train on the **requested speed fractions** and observe their downstream effects
through the limiter, guard, replanning and motor lag. Log executed velocities as targets and
diagnostics. A planner cannot know future guarded commands when choosing a speed. Avoid
feeding future DWA outputs, future sensor readings or future ground truth to the encoder.

Extend M1 with a decoder that receives the candidate speed schedule. Predict displacements
relative to M0, robot motion and contact risk. Retain the M1 training settings initially.
Add masked velocity loss and binary cross-entropy for contact. Log each loss separately.

Check both one-step and full two-second rollout errors. Train three independently seeded
models sequentially if resources allow. Compare disagreement with actual forecast error.
Use an uncertainty cutoff selected on validation scenes. With one model, use calibrated
validation error bounds and mark unseen conditions unsupported.

- [ ] **Check** — For a fixed history, the model distinguishes stopping from continuing and reports uncertainty for each forecast.

### Step 26. Decide whether forecasts can guide control

| Test | Proposed validation criterion |
|---|---|
| Actor motion | Reduce mean two-second final displacement error by at least 10% versus M0 on turning, stopping and yielding actors. Limit regression on straight actors to 5%. Also report mean error across all future steps. |
| Ego motion | Match or improve the analytic motor-lag baseline on two-second position error and report heading error. |
| Action dependence | On paired branches with clearly different outcomes, rank the lower-risk action correctly at least 80% of the time and outperform M1 with analytic ego motion. Report the number of informative pairs. |
| Contact prediction | Report recall at the same false-positive rate, precision, Brier score and missed contacts. Reject a model that reduces recall relative to M0 at that operating point. |
| Coverage | Break down results by scene, track loss and actor type. Keep unsupported cases in shadow mode when the data cannot establish performance. |

If M1 wins but M2 fails the action test, retain the forecast visualization and document the
result. Keep the action-conditioned planner disabled. Improved average position error alone
does not establish that the robot chooses a better action.

Save the predicted occupancy at each future time for planning. A merged display grid
loses arrival times, so label it with the assumed robot action and use it for review only.

- [ ] **Check** — Record pass or fail for each criterion. Keep failed or unsupported cases offline or in shadow mode.

## Planning and headless verification

### Step 27. Score candidate speed sequences

- At a fresh forward command, generate up to 12 schedules over 2 s. Include constant
  fractions and slowing then resuming. In the combined controller, add schedules that
  start at PPO's preferred fraction and then increase or decrease by one speed level.
  Express the schedule as fractions of future nominal forward commands.
- Score all candidates in one batch. Estimate progress along the route and penalize contact
  probability, close approaches, speed changes and forecast uncertainty. Normalize the terms
  on validation data and freeze the weights before testing.

Log the components of each score along with the exact model, input history and candidate
actions. Replay a crossing with at least one stop and one continue option.

- [ ] **Check** — The saved inputs reproduce the candidate ranking and the winning speed.

### Step 28. Apply one action and replan

- Reject candidates with predicted footprint overlap or excessive uncertainty. Apply only
  the first 0.1 s of the winning schedule and replan from the next observation. If all
  candidates predict contact, request a stop and reassess on the next fresh command.
- On invalid forecasts or deadline misses, use the validated PPO policy if available and
  within budget, otherwise pass fresh DWA through. Keep the original guard independent.
  Log the winning schedule, rejected alternatives, timing and fallback reason.
- Compare against the same planner using M0. Hold the candidate generator, cost function,
  command limits and compute deadline fixed to isolate the contribution of learned dynamics.

Test the planner in the headless simulator first. Export the recurrent model on CPU with
the history or hidden state as an explicit input. Verify numerical agreement and selected
actions against Python using the tolerance from step 18.

- [ ] **Check** — The controller reevaluates after each action, rejects late results and passes the export comparison.

### Step 29. Run the full workflow on Colab and Kaggle

Run the [headless command](#step-7-set-up-both-notebook-entry-points) from a fresh runtime
on each host. Keep Unity and ROS disconnected.

- Start clean with the local PC disconnected from the job. Generate short episodes,
  train PPO for two small updates, save, stop and reload. Check that the step count advances.
- Collect new trajectories with that policy, fit the recurrent model for one epoch, score
  forecasts, rank candidate actions and finish one evaluation episode. Verify finite outputs
  and that the selected action passes through the simulated limiter and guard.
- Export both models, reload them on CPU and compare a fixed observation batch. Verify
  the report, metrics and checkpoints from the saved outputs in a fresh session. Repeat
  on GPU when available. Assess navigation quality separately on the full benchmark.
- For a full run, allow separate jobs for `ppo`, `collect`, `world_model`, `plan_eval`
  and `export`. Each stage reads a completed input manifest. Never retrain PPO just to
  restart the world model. Test one handoff from Colab to Kaggle and one back to local CPU.

- [ ] **Check** — Both platforms produce a completion manifest, saved models, metrics and a replay. A fresh session can read them.

### Step 30. Test the planner in ROS

Publish a diagnostic `/obstacles_predicted_ml` grid with matching timestamps, resolution
and extent. Keep the [current predictive layer](catkin_ws/src/unity_slam_example/config/move_base_predicted.yaml)
on `/obstacles_predicted`.

Repeat the shadow and timing checks from step 19 with the complete planner. Activate only
a model that passed step 26. Keep the same command limits, reverse limiter and guard.

- **Faults** — missing model, corrupt output, stale scan, missing route, late inference,
  worker crash, canceled goal, clock reset and teleoperation takeover. Verify command
  ownership and that the next episode begins with clean state.

- [ ] **Check** — The combined controller meets its timing target and the baseline can be restored after every fault.

## Final comparison

### Step 31. Freeze the comparison

| Variant | Controller | What it isolates |
|---|---|---|
| A | Current DWA with existing prediction grid and guard | Reference controller in the local ROS benchmark |
| B | A + simple crossing yield rule | Value of a small hand-written change |
| C | A + frozen PPO | Value of learning the speed decision |
| D | A + planner with M0, no PPO proposal | Value of looking ahead with equations |
| E | A + planner with M2, no PPO proposal | Value of learned dynamics versus D |
| F | A + PPO proposal and M2 planner | Combined system versus C and E |

Reserve two candidate slots for fixed schedules in D and E or for PPO-guided schedules in F.
Remove duplicates and fill from a fixed list to keep counts equal.

Freeze these thresholds after baseline measurement and before opening the test split.

| Priority | Decision rule |
|---|---|
| 1. Contacts and completion | Zero contacts on ordinary cases, no fewer successful runs than A per core scene and no new contact scenario in the stress set. All nine ordinary Unity deliveries must finish at the intended stations. |
| 2. Main RL objective | Reduce the fraction of busy runs with a non-traffic stall over 3 s by at least 25% relative to A. If A has zero such stalls, require zero and report the improvement as unmeasurable. |
| 3. Efficiency | Median travel time on jointly successful runs no more than 5% higher than A. Report p95, all timeouts, wait duration, minimum clearance, guard interventions per minute and recovery count. |
| 4. Added world model value | F must maintain the contact and completion criteria and improve either stall incidence or paired median time by at least 5% relative to C. Compare E with D before attributing gains to learned dynamics. |
| 5. Runtime | Meet the step 19 latency targets on the deployment CPU, fewer than 1% missed deadlines and correct fallback in every injected fault. |

- [ ] **Check** — Save one read-only experiment manifest containing model hashes, scenario assignments, metrics and thresholds.

### Step 32. Run the held-out scenarios

Run the equivalent Python variants headlessly first. Run eligible variants in the real ROS
harness. Record any excluded controller and why it remained offline.

- **Core cases** — empty route, `open_box`, `rack_end`, `aisle_narrow`, `cross`,
  `cross_fast`, `headon` and `busy`. Run 30 paired held-out busy seeds per variant.
  Repeat fixed scenarios five times per variant. Randomize variant order within each block.
- **Stress cases** — `aisle_tight`, `overtaken`, `sweeper`, unseen geometry and unexpected
  stops. Report every contact, including those on successful runs. For `goal_at_box`, a
  clean refusal to enter an occupied goal is the desired outcome.

- [ ] **Check** — Every scheduled trial has a result or an explicit failure reason. Paired runs use matching scenarios and seeds.

### Step 33. Verify complete Unity deliveries

Confirm the baseline, the frozen PPO policy and the best eligible planner in Unity.
Use only controllers that passed the local integration tests.

Record valid station poses with [station_nav](docs/station_navigation.md).
Run pickup → A/B/C → home, three repetitions per station per selected controller. Test
FIFO order, blocked leg and cancellation separately. Log both simulated time and wall
time because the delivery controller has a wall-clock timeout.

- [ ] **Check** — Report all nine ordinary deliveries per selected controller and the separate cancellation and blocked-route checks.

### Step 34. Publish the results and replay

Show raw counts and paired differences with 95% bootstrap intervals by scenario seed.
Flag inconclusive comparisons, especially rare contacts. Do not tune on held-out failures.
Retain the simplest eligible controller. If the evidence is weak, keep A as the default
and publish the experimental results with limitations.

Register ROS entry points in [CMakeLists.txt](catkin_ws/src/unity_slam_example/CMakeLists.txt),
commit Unity assets with their `.meta` files and ignore generated datasets, checkpoints and
run directories. Keep an approved release bundle with its model card, schema, checksums,
frozen configuration and validation report.

Replay the same seeded intersection with A, C and F where eligible. Show the
robot's observed tracks, candidate outcomes, chosen speed and actual clearance. Include
one failure and its fallback. Save the numeric replay so the results remain inspectable
without opening Unity.

- [ ] **Check** — A clean checkout can reproduce the comparison from the saved configuration and restore the default controller.

## Proposed file layout

Proposed additions, all relative to the repository root.

```text
learning/
  pyproject.toml                 training package and dependency definitions
  configs/                       smoke, PPO, world model, evaluation, host profiles
  notebooks/                     colab.ipynb and kaggle.ipynb
  uc2_learning/
    run.py                       stage selection, resume, manifests and deadlines
    env/                         physics, scans, traffic, reward and nominal controller
    rl/                          PPO training and validation
    data/                        episode schema, splits, replay and branch generation
    world_model/                 recurrent model, forecast scoring and planner
    evaluation/                  paired trials, metrics and report generation
    export/                      ONNX conversion and parity checks
  tests/                         headless smoke, reset, reward, data and export tests
catkin_ws/src/unity_slam_example/
  nodes/                         experience_recorder, speed_supervisor, forecast_monitor
  config/learning.yaml           defaults, deadlines, feature schema and model locations
  test/                          ROS command, fallback and regression tests
UnityProject/Assets/Scripts/
  EpisodeManager.cs              seeded scenarios and resets
  CollisionReporter.cs           episode contact events and simulator labels
```

## Further experiments

Consider bounded steering corrections if the traces show speed control
cannot solve the remaining cases. Introduce a fully learned local planner or Dreamer-style
training on imagined rollouts only as separate experiments with new baselines and tests.
