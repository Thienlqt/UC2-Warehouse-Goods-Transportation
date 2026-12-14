# UC2 warehouse navigation with full RL control and a world model

Give the robot a destination pose. At 10 Hz, a goal-conditioned reinforcement learning
(RL) policy chooses linear velocity and angular velocity together. It learns which aisle
to take, when to yield, how to pass, when to back out of a blocked aisle and how to stop
at the requested position and heading. Train the first policy with Proximal Policy
Optimization (PPO). Then teach a second policy to use a world model's forecasts.

**Control boundary.** The delivery controller assigns pickup, dropoff and home goals.
SLAM or AMCL supplies localization. The policy sees the goal, map and sensors and owns
all autonomous driving decisions. Unity converts the commanded twist into wheel motion.
Manual takeover, cancellation, timeouts, physical limits and the independent velocity
guard can interrupt or limit motion. Count every intervention in the results.

**Proof of full control.** Run a complete delivery with Navfn, DWA and the scripted
reverse-to-turn behavior disabled. Block the preferred aisle after departure. Save a
replay showing the policy choosing another route, steering, stopping and aligning at the
station. Run a second case where backing out is the only way to continue.

This simulation-only extension to [the original plan](plan.md) has 34 steps. Steps 1–4
record the classical baseline. Continue with step 5. The proposed model sizes, training
budgets and acceptance thresholds are starting points.

| Steps | Task | Result |
|---|---|---|
| 1–4 | [Baseline and data](#baseline-and-data) | A reproducible reference run and a replayable episode |
| 5–7 | [Headless setup](#headless-setup) | One training package for Colab, Kaggle and local runs |
| 8–13 | [Warehouse simulator](#warehouse-simulator) | A seeded Gymnasium environment that runs without graphics |
| 14–17 | [PPO training](#ppo-training) | A frozen navigation policy and validation results |
| 18–20 | [Local policy validation](#local-policy-validation) | A tested ROS integration and a Unity comparison |
| 21–26 | [World model](#world-model) | A measured forecast of how traffic responds to different actions |
| 27–30 | [Planning and headless verification](#planning-and-headless-verification) | A policy that uses forecasts to choose both velocities |
| 31–34 | [Final comparison](#final-comparison) | A reproducible result and a documented controller choice |

**Headless runs on Colab and Kaggle.** Both hosts must support the complete learning
pipeline from seeded simulation through training, planning, evaluation and export.
Start with steps 2–3 for the data format and splits, then 5–12 and 14–17 for PPO.
Use step 18 for CPU export. Continue with steps 21–29 for the world model and planning. Use the Python simulator
throughout. Run ROS and Unity checks separately on a local machine before making claims
about the real navigation stack.

## Baseline and data

### Step 1. Record the current navigation configuration

The starting point is repository revision `88d91af`. Pin the actual revision used in each run.

| Existing component | Role in the baseline |
|---|---|
| [Navigation launch](catkin_ws/src/unity_slam_example/launch/unity_slam_example.launch) and [planner configuration](catkin_ws/src/unity_slam_example/config/move_base.yaml) | SLAM or saved map with AMCL, Navfn route, Dynamic Window Approach (DWA) at 10 Hz, reverse limiter and final velocity guard |
| [Perception settings](catkin_ws/src/unity_slam_example/config/perception.yaml) and [predictor](catkin_ws/src/unity_slam_example/unity_slam_example/predicted_obstacles.py) | Fused tracks, constant-velocity forecasts every 0.2 s for 2 s and a 6 × 6 m local grid |
| [Scenario runner](catkin_ws/src/unity_slam_example/test/scenarios.py) and [traffic generator](catkin_ws/src/unity_slam_example/test/busy_traffic.py) | Real ROS planner against a simulated robot, seeded carts, body clearance, traffic waits and stall metrics |
| [Unity movers](UnityProject/Assets/Scripts/WarehouseMover.cs) and [Unity monitor](catkin_ws/src/unity_slam_example/test/unity_stall_monitor.py) | Interactive traffic, physical validation and per-goal timing |
| [Delivery workflow](docs/delivery_requests.md) | FIFO requests, pickup, transfer, dropoff, home, cancellation and failure handling |

Save the launch arguments, map, perception settings and planner parameters in a run manifest.
Keep the original command path available throughout the project.

- [x] **Check** — The manifest identifies the exact code and settings used for a baseline run.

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

- [x] **Check** — A split test confirms that no seed or parent scenario appears in more than one partition.

### Step 3. Log one complete episode

At every 0.1 s decision, use simulation time and the latest available messages at or before
the decision. Store acquisition time, receipt time, message age and missing-data flags.
A `Twist` has no header, so record its receipt time and a monotonically increasing decision
ID in the controller diagnostics. Mark ambiguous matches and exclude them from action labels.

| Record | Fields |
|---|---|
| Episode | ID, parent scenario ID, split, scene, seed, map, source simulator, software revision, model hashes |
| Observation | Scan, odometry, TF, route, goal, tracked boxes and IDs, normalized features, observation timestamp |
| Command stages | Baseline DWA proposal, reverse-limited twist, guarded `/cmd_vel`, measured next velocity |
| Outcome | Progress, reward components, clearance, contact, traffic wait, stall, recovery, goal result, terminal reason |
| Training labels | Simulator poses, actor IDs, actor extents, contact events and future states in a separate label stream |

Implement the recorder in Python with a local ROS adapter. Leave fields for unavailable
models empty. Use a short scripted episode to test the format before collecting more data.

- [x] **Check** — Replay one episode in timestamp order and trace a command from proposal to measured motion.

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

Use the recorded DWA stops, reversing and guard interventions to locate difficult
situations. Evaluate whether RL can take a different path or back out sooner. Retain
localization failures and contact cases in the report. Measure the full policy against
this baseline using the same goals, initial conditions and command limits.

The completed Step 4 runs used the baseline configuration at 1× simulation speed.
The saved results include the known-map and live SLAM trial records, with local log
paths omitted. The manifest identifies the working tree used for the runs.
[Benchmark report](learning/results/baseline/benchmark_report.md) · [Run manifest](learning/results/baseline/run_manifest.json)

- [x] **Check** — Save per-run results and identify examples of a traffic wait, a DWA stop and a guard intervention.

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

Start the vector-only pilot on CPU. Benchmark the map encoder and world model on CPU
and any available accelerator. Use the same scripts on Colab, Kaggle, an RTX 3050 or an Apple Silicon Mac.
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
its own layouts, destination poses, synthetic LiDAR, noisy tracks and labels from a seed.
Local ROS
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

### Step 9. Build goal and map inputs

1. Sample a start pose and a destination with a required final yaw. Include goals behind
   the robot and on the other side of shelving. Reserve blocked goals for failure tests.
2. Build the observable occupancy grid from a saved map or scans and pose estimates.
   Provide the same information in Python and ROS. In the current scenario runner the
   default map starts empty. Add a scan-built occupancy layer for that mode and test it
   with all controllers. Keep the original empty-grid benchmark available.
3. Supply a whole-warehouse map plus recent visits so the policy can choose between
   distant aisles and recognize loops. Let the policy discover detours from experience.
4. Keep the existing Navfn/DWA stack as the ROS benchmark. For a hosted reference run,
   use A* and a simple velocity sampler and label it **Python approximation**. Isolate
   reference routes and commands from the policy input and action path.

- [ ] **Check** — A policy episode starts with only a map, sensors and a destination. Disabling the reference controller leaves its observations identical for a fixed recorded state.

### Step 10. Control translation and rotation directly

Use a continuous Gymnasium action space `Box(-1, 1, shape=(2,), dtype=float32)`.
Each action controls one 0.1 s interval. Start with the project's current navigation
bounds so the comparison uses the same speed envelope.

```python
drive, turn = np.clip(action, -1.0, 1.0)
v = drive * (0.20 if drive >= 0 else 0.05)  # m/s
w = turn * 0.50                              # rad/s, positive left in ROS
```

| Action | Requested motion |
|---|---|
| `[1, 0]` | Drive straight at 0.20 m/s |
| `[0.5, 0.6]` | Curve left at 0.10 m/s and 0.30 rad/s |
| `[0, -1]` | Rotate right in place |
| `[-1, 0.4]` | Reverse at 0.05 m/s while turning left |
| `[0, 0]` | Stop |

Reject nonfinite output before scaling. Apply identical actuator bounds and motor lag
in training and deployment. Reuse the [guard calculations](catkin_ws/src/unity_slam_example/unity_slam_example/guard_math.py)
with the configured 0.25 m radius, full scan and moving tracks. The policy decides how
far to reverse and when to turn. Use the existing 0.15 m reverse-to-turn rule only in
the classical baseline. Keep manual cancellation and a stop watchdog active.

Record raw actions, scaled requests, guarded commands and measured motion separately.
Use the sampled policy action for the PPO update and calculate reward from the outcome.

- [ ] **Check** — Test both turn signs, combined forward and reverse arcs, reversing beyond 0.15 m in clear space, exact zero, clipping, invalid outputs and a guard stop.

### Step 11. Build the observation vector

Create a shared, versioned encoder for the Python simulator, recorder and ROS inference.
At each decision express positions in `base_link`, rotate track velocities from `odom`
into those axes and wrap the goal heading error. Use metres, seconds and radians.

| Vector feature | Count | Encoding |
|---|---:|---|
| LiDAR | 72 | Minimum valid range per 5° sector, clipped at 6 m and divided by 6. Treat positive infinity as no hit. Reject unusable scans. |
| Measured motion | 2 | Linear and angular velocity from `/odom` |
| Goal pose | 4 | Relative x and y, sine and cosine of goal yaw error |
| Nearby actors | 48 | Six slots with x, y, vx, vy, length, width, confidence and validity. Sort by distance with track ID as tie-breaker. Zero-pad missing slots. |
| Previous command | 2 | Last guarded linear and angular velocity, zero at reset |
| **Total per frame** | **128** | Fit normalization on training episodes only. |

For full navigation, stack four recent vectors and add a `uint8[4,64,64]`
map tensor. Use occupancy, unknown space, goal location and recent robot visits as
channels. Align the map with robot heading, cover the whole layout with a fixed metric
extent per experiment, and use conservative downsampling so thin walls survive.
Keep the robot centered and select the extent to include every goal from every start.
Keep full-resolution LiDAR for the guard. Clear visit and frame history on reset.
Keep simulator-only poses, future states and computed paths out of the encoder.

**Recording migration.** The local recorder currently writes 80 values and separate
tracked boxes. Keep the baseline reader, add a new schema version and use
`tracks_from_detections` plus timestamped transforms. Store goal yaw, map updates and
the raw sensors needed to rebuild observations. Reconstruct old examples only when the
required inputs exist. Mark incomplete records as baseline-only. Update the recorder,
replay checks and manifest to accept RL commands with absent DWA and Navfn messages.

- [ ] **Check** — The same fixture produces matching vectors and maps in Python and ROS. Test goal rotation, track loss, legacy replay and missing transforms. Changing privileged labels leaves the input unchanged.

### Step 12. Implement rewards and episode endings

Reward reaching the commanded pose safely. Use the following initial terms and log each
one independently. Include recovery cases where the shortest successful maneuver starts
with reversing or moving away from the goal.

| Term | Initial reward |
|---|---:|
| Arrive at the correct pose and settle, once | +100 |
| Contact with a shelf, wall or moving actor | −100 |
| Progress toward the goal over traversable floor | +10 × decrease in remaining metres |
| Final alignment inside the position tolerance | +2 × decrease in absolute yaw error in radians |
| Time elapsed | −0.1 × seconds |
| Body clearance below 0.20 m | −0.5 × seconds × fraction of margin lost |
| Sustained lack of progress with a clear route | −1 × stalled seconds |
| Abrupt command change | −0.05 × sum of absolute changes in normalized actions |
| Guard intervention | −0.2 × seconds under intervention |

1. For training rewards, compute a distance field on the static floor with the robot
   footprint inflated. Sample it before and after each step. Keep this training signal
   private to the reward calculation. Skip the term if either distance is undefined.
2. Use the same arrival rule for the RL environment and ROS action server. Start with
   position error ≤0.25 m, absolute yaw error ≤0.25 rad and measured linear and angular
   speeds ≤0.02 m/s and ≤0.02 rad/s respectively for three consecutive decisions.
   Apply a small symmetric deadband near zero if needed and include it in the export.
3. Exempt traffic waits, deliberate turns and final alignment from the stall penalty.
   Track repeated visits and excessive rotation to catch spinning and oscillation.
   Test that a successful detour beats waiting forever.
4. Terminate on contact or successful arrival, giving contact priority. Truncate on an
   external time limit and preserve the last observation for bootstrapping. Record
   canceled goals and simulator faults separately. See [Gymnasium time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).

- [ ] **Check** — Test arrival at the wrong yaw, driving through the goal, collision at arrival, justified waiting, reversing out of a dead end and timeouts.

### Step 13. Check simulator behavior against ROS

Replay the same requested twists from known starting poses in the Python environment and
Unity through the ROS guard. Use straight, curved, reverse, in-place and braking segments.
Compare measured velocity, yaw, displacement, stopping distance, scan alignment, command
delay and guard intervention timing. Check the sign conversion in Unity's `AGVController`.

Calibrate motor lag and sensor noise on training fixtures. Set error tolerances from
repeated Unity measurements and freeze them before validation. Use DWA traces as test
inputs where useful. Evaluate learned decisions by navigation outcomes.

- [ ] **Check** — Save a motion comparison for each maneuver. Investigate sign, scale and timing mismatches before activating a policy in Unity.

## PPO training

### Step 14. Set up the first PPO run

Train an actor that outputs both controls from the first rollout. Begin with the vector
input on short goals. Add the map branch before multi-aisle training and initialize
compatible layers from the pilot. Use a custom feature extractor for the combined input.

| Parameter | Starting value |
|---|---|
| Policy | SB3 PPO with a continuous two-dimensional Gaussian policy. Use its deterministic mean for evaluation and apply the same clipping and scaling everywhere. |
| Encoder | Two 128-unit layers for vector history. Add a small convolutional encoder for the map and concatenate both embeddings before the actor and critic heads. |
| Rollout | 4 environments × 512 steps, minibatch 128, 5 training epochs per update |
| Optimizer | Learning rate 0.0003, discount 0.999, GAE lambda 0.95, clip 0.2. Tune entropy using validation runs. |
| Budget | 10k-step smoke test, 100k-step pilot, then extend in measured increments while validation improves |
| Validation | Every 25k transitions with fixed validation layouts and deterministic actions |
| Training seeds | 11, 22 and 33, independent of traffic and sensor seeds |

Run two small updates on both notebook hosts. Use fresh interactions for PPO.
Track action saturation, reverse distance, angular velocity, goal error, collisions and
guard interventions. Compare against always stopping and a direct goal-seeking controller
on empty routes. Train the vector-only comparison on the same curriculum as the map policy.

- [ ] **Check** — Both action outputs vary with observations. The pilot reaches goals on either side of the robot and stops facing the requested direction.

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

Start with one training seed. Benchmark vector-only PPO, map-based PPO and recurrent
forecasting separately. Measure peak memory with the real rollout length. A 4 × 64 × 64
byte map costs 16 KiB per frame. Save static maps once per layout and store pose, visits
and map deltas to reconstruct inputs. Store individual vectors and stack at load time.

- [ ] **Check** — A run report compares throughput and memory for the tested devices and worker counts.

### Step 17. Train progressively harder maneuvers

| Stage | Scenarios | Evidence of learning |
|---|---|---|
| 1 | Empty floor, goals to either side and behind | Turn, approach, brake and align at arbitrary yaw |
| 2 | Boxes, posts, rack ends and narrow passages | Steer around either side with adequate clearance |
| 3 | Dead ends and starts facing a wall | Back out, turn and resume without scripted recovery |
| 4 | Multiple aisles, a newly blocked shortcut and a goal behind a shelf | Choose a detour, leave a local minimum and avoid repeated loops |
| 5 | Crossing, head-on and overtaking actors | Yield, steer around traffic and resume when clear |
| 6 | Two, five and ten carts, then complete deliveries | Reach pickup, dropoff and home under changing traffic |

Mix previous cases into each stage. Start with a target of at least 90% completion and
zero contacts over two consecutive validation rounds on ordinary cases. Keep stress
cases visible. Randomize goal heading, layouts, tracking delay, motor response and traffic
timing. Include both saved maps and maps built from observations.

Freeze the best eligible full policy and the vector-only comparison. Save their training
seeds, observation schema, validation results and hashes. Keep the held-out split sealed.

- [ ] **Check** — Replay a learned turn, reverse escape, aisle change, traffic wait and final alignment with the classical planners disabled.

## Local policy validation

### Step 18. Export the navigation policy to ONNX

Download the selected model, feature schema, configuration, evaluation
report and checksums. Export and test locally. No live connection between a hosted
notebook and the robot is required.

The [Docker image](docker/Dockerfile) and [Ubuntu setup](scripts/setup_ubuntu.sh)
constrain ONNX Runtime for Python 3.8. Verify the installed version on each target.
For an ONNX Runtime 1.16 target, start with opset 17 and IR version at most 9. Check both
against the [ONNX Runtime compatibility table](https://onnxruntime.ai/docs/reference/compatibility.html).
Use an explicit deterministic actor wrapper following the [SB3 export guide](https://stable-baselines3.readthedocs.io/en/master/guide/export.html).
Export on CPU with explicit vector-history and map inputs. Bundle the observation schema,
normalization, action scaling, clipping and any deadband. For at least 1,000 validation
samples, compare the deterministic outputs and physical commands on the target runtime.
Start at 0.0001 absolute tolerance per component. Include zero crossings and saturation.

- [ ] **Check** — Python and ONNX agree on both velocities, stop decisions and turn direction for the recorded samples.

### Step 19. Run RL as the navigation action server

Implement three launch modes in the project launch file and the scenario runner's embedded
launch template. Select exactly one active navigation server when starting a run. Keep localization,
perception and sensor topics available in all modes.

| Mode | Owner of the `/move_base` action | Autonomous motion |
|---|---|---|
| `baseline` | Existing move_base | Navfn → DWA → reverse limiter |
| `shadow` | Existing move_base | Baseline drives. PPO logs observations and proposed twists for comparison. |
| `rl` | New `rl_navigation` server implementing `MoveBaseAction` | PPO chooses the complete twist from the goal, map and sensors. Launch the learned server alone in place of move_base and reverse_limit. |

```text
delivery_controller / station_nav / RViz goal
                  ↓
      rl_navigation ← goal, map, TF, odometry, scan, tracks
                  ↓
             /cmd_vel_rl ──────┐
                               ↓
teleop_assist → manual twist → command selector → /cmd_vel_nav → cmd_vel_guard
                                                                    ↓
                                                              /cmd_vel → Unity
```

1. Register the new nodes in the ROS package. Implement the action interface used by
   `delivery_controller` and `station_nav`.
   Accept RViz and scenario goals on `/move_base_simple/goal` through a bridge to the
   same action server. Transform the target into the map frame and publish current pose
   feedback. Honor cancellation and goal replacement. Match results to the active goal ID.
2. Initialize observation history for each goal. At 10 Hz, infer from fresh inputs and
   publish both velocity components. Use step 12 for arrival. On cancellation, abort,
   preemption or success, request zero, invalidate pending actions and clear history.
   Abort unreachable or persistently stalled goals under a documented time budget.
   Let the delivery controller handle failed legs and its existing timeout.
3. Replace the planned `speed_supervisor` settings in `config/learning.yaml` with mode,
   model bundle, velocity bounds, input ages and deadlines. Update manifest validation
   and subscriptions per mode. Record the active action goal, `/cmd_vel_rl`,
   `/cmd_vel_nav`, `/cmd_vel` and measured response. Add a controller field to reports.
4. In RL mode remap assisted driving to a dedicated manual input. Give manual takeover
   priority and cancel autonomy. Require a fresh goal after release. A single selector
   owns `/cmd_vel_nav` and the guard alone publishes `/cmd_vel`.
5. Use an independent expiry timer for missing commands. Stop on stale critical inputs,
   invalid outputs or missed deadlines. Reject late responses by goal and decision ID.
   Abort on persistent faults. A return to baseline starts a separate run after stopping.
6. Target 20 ms p95 for plain PPO and 50 ms for forecast-assisted decisions on the
   deployment CPU. Use a monotonic 75 ms inference deadline within the 100 ms period.
   Log timeouts, interventions and command age.

- [ ] **Check** — Complete a goal with no Navfn plan or DWA command topic. Verify single ownership, feedback, preemption, a canceled delivery, manual takeover, stale input, policy crash and clean restart.

### Step 20. Compare PPO and DWA in Unity

Implement `EpisodeManager.cs` and `CollisionReporter.cs` for seeded resets and contact
events. Use validation scenarios for this comparison. Reserve the final test set.

- **Unity resets.** Cancel the goal, stop motion, clear episode history, reset movers and
  robot velocities, restore localization and clear stale costmaps. Wait for fresh transforms,
  scans, odometry, map and a new goal before accepting commands. Preserve monotonic `/clock`.
  If Play restarts, [restart the ROS session](docs/obstacle_avoidance.md#run).
- In Unity, run three 10-minute busy sessions per selected controller with approximately ten
  carts. Use [the monitor](catkin_ws/src/unity_slam_example/test/unity_stall_monitor.py)
  and new contact events. Its scan-based clearance is an estimate of distance to a circle.

Run identical pickup, dropoff and home goals with DWA and full PPO. Compare the chosen
routes, arrival yaw, travel time, stalls, contacts and guard interventions. Keep an unsuccessful policy offline for analysis.

- [ ] **Check** — Save the first RL comparison and a replay explaining one success or failure.

## World model

### Step 21. Collect interactions for prediction

Collect trajectories where the robot changes both direction and speed. Start with
100,000 transitions and increase coverage based on validation errors. Use the frozen
policy, exploratory policies and scripted probes in the simulator. Include left and right
arcs, stationary turns, braking, curved reversing, bottlenecks and failed recoveries.

Log requested twists, actuator limits, guard interventions, executed commands, measured
motion, local occupancy and time-aligned tracks. Keep source simulator and controller
IDs. Use Unity actor poses and contacts as labels for local evaluation. Check whether
the frozen policy visits states that were rare in the first dataset.

- [ ] **Check** — Plot coverage by signed translation, signed rotation, clearance, actor type and controller. Include failed episodes and guard stops.

### Step 22. Branch from the same starting state

1. Save robot and actor states, recent observations, map memory, actuator state, guard
   inputs and random generator states immediately before an interaction.
2. Restore the snapshot and replay several two-second command sequences. Compare braking,
   continuing, left and right arcs, reversing and turning in place. Keep random draws
   aligned and group all branches from a snapshot in the same split.
3. Use 10 past frames at 10 Hz and 20 future pairs of requested velocities at 10 Hz.
   Predict ten states at 0.2 s intervals. Keep both commands in each interval to preserve
   rapid turns. Align all future positions and headings to the initial robot frame.
4. Associate track IDs through time, mask missing actors and stop windows at episode
   boundaries. Test interactive carts and scripted movers whose paths are independent
   of the robot.

- [ ] **Check** — Opposite steering inputs create different robot trajectories. A scripted mover follows the same world path in each branch. An interactive cart can react differently.

### Step 23. Score constant-velocity predictions

| Model | Inputs and outputs | Question |
|---|---|---|
| M0 · Analytic | Existing constant-velocity tracks and simulated robot motor lag | How well can current equations predict the next two seconds? |
| M1 · Recurrent predictor | History of observed tracks and ego state → future actor positions and validity | Does motion history improve forecasting? |
| M2 · World model | History, map and candidate (v, ω) sequence → robot pose, velocities, future actors and contact probability | Does changing the proposed action change the predicted outcome correctly? |

Implement M0 first. Extrapolate tracks and integrate each twist sequence with the same
motor lag, command limits and simulated guard. Measure position errors and footprint
overlap at each prediction time. Use the same evaluator for all three models.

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

For M2, condition on the **requested (v, ω) sequence**. Encode the observed map, robot
history, tracks and sensor data at decision time. Predict changes in position, sine and
cosine of heading change, both velocities, actor positions, guard intervention and contact
probability at each horizon. Use future guarded commands and measurements only as labels.

Extend M1 with the action decoder. Start with displacements relative to M0. Add masked
motion losses and binary cross-entropy for contact and guard intervention. Monitor
prediction errors for reverse turns and interactions near the edge of the observed map.

Check both one-step and full two-second rollout errors. Train three independently seeded
models sequentially if resources allow. Compare disagreement with actual forecast error.
Use an uncertainty cutoff selected on validation scenes. With one model, use calibrated
validation error bounds and mark unseen conditions unsupported.

- [ ] **Check** — For the same history, the model distinguishes left from right, forward from reverse and stopping from continuing. It reports uncertainty for each forecast.

### Step 26. Decide whether forecasts can guide control

| Test | Proposed validation criterion |
|---|---|
| Actor motion | Reduce mean two-second final displacement error by at least 10% versus M0 on turning, stopping and yielding actors. Limit regression on straight actors to 5%. Also report mean error across all future steps. |
| Ego motion | Match or improve the analytic motor-lag baseline on two-second position error and report heading error. |
| Action dependence | On paired branches with clearly different outcomes, rank the lower-risk action correctly at least 80% of the time and outperform M1 with analytic ego motion. Report the number of informative pairs. |
| Contact prediction | Report recall at the same false-positive rate, precision, Brier score and missed contacts. Reject a model that reduces recall relative to M0 at that operating point. |
| Coverage | Break down results by scene, track loss and actor type. Keep unsupported cases in shadow mode when the data cannot establish performance. |

If M1 wins but M2 fails the action test, retain the forecast visualization and document the
result. Use the plain PPO policy for navigation. Improved average position error alone
does not establish that the robot chooses a better action.

Save the predicted occupancy at each future time for planning. A merged display grid
loses arrival times, so label it with the assumed robot action and use it for review only.

- [ ] **Check** — Record pass or fail for each criterion. Keep failed or unsupported cases offline or in shadow mode.

## Planning and headless verification

### Step 27. Give PPO access to imagined trajectories

Keep the step 17 policy frozen as the reference. Use a fixed set of hypothetical maneuvers
to ask the world model what could happen next. These probes provide observations to a
second PPO policy. Its continuous output can differ from every probe.

1. Define a reproducible set of 12 two-second probes. Include stopping, straight driving
   at two speeds, reversing, two in-place turns, left and right forward arcs, two reverse
   arcs and two turn-then-drive maneuvers. Express all commands in m/s and rad/s.
2. Predict all probes in one batch from the same history. Include the robot footprint
   against static obstacles as well as tracked traffic when estimating clearance.
3. For each probe encode predicted end pose relative to the goal, closest clearance,
   first time of contact, risk, uncertainty and validity. Cap missing contact times at
   the forecast horizon and include a contact flag. Freeze feature order and scaling.
4. Give the actor and critic a small additional network for these features. Initialize
   the existing branches from the step 17 policy and initialize the forecast contribution
   to zero. Keep the world model frozen during PPO updates.

- [ ] **Check** — With the forecast contribution zeroed, the actor reproduces the reference actions. Verify each forecast comes from observations available before the executed action.

### Step 28. Train PPO to act on forecasts

Collect fresh headless episodes with the augmented policy. At each decision, predict
the probes, evaluate the actor once, execute its requested twist through the guard for
0.1 s and repeat from new observations. Train against actual simulator rewards. Keep the
same goal, reward and control limits as the plain policy.

Train matched variants with M0, M1 plus analytic robot motion, and M2. Give the plain
policy an equal additional training budget for comparison. Use the same probe inputs,
data splits and evaluation seeds. Mask invalid predictions during training and evaluate
a run with all forecast features masked to measure their contribution.

Export the forecast model, feature reducer and augmented PPO policy. Give the recurrent
model explicit history or hidden state. Verify the complete pipeline against Python using
step 18. On missing or uncertain forecasts, use the validated plain PPO policy while
fresh inputs and the deadline allow. Otherwise stop. Record fallback use separately.

- [ ] **Check** — The actor can output a twist between probe values, update it after a new scan and execute a complete route. Verify export parity and test the missing-forecast path.

### Step 29. Run the full workflow on Colab and Kaggle

Run the [headless command](#step-7-set-up-both-notebook-entry-points) from a fresh runtime
on each host. Keep Unity and ROS disconnected.

- Start clean with the local PC disconnected from the job. Generate short episodes,
  train PPO for two small updates, save, stop and reload. Check that the step count advances.
- Collect new trajectories with that policy, fit the recurrent model for one epoch, score
  the probes, run one augmented PPO update and finish an evaluation episode. Verify
  finite outputs and that the actor's own twist passes through the simulated guard.
- Export the plain policy, world model and augmented policy, reload them on CPU and compare a fixed observation batch. Verify
  the report, metrics and checkpoints from the saved outputs in a fresh session. Repeat
  on GPU when available. Assess navigation quality separately on the full benchmark.
- For a full run, allow separate jobs for `ppo`, `collect`, `world_model`, `forecast_ppo`, `plan_eval`
  and `export`. Each stage reads a completed input manifest. Never retrain PPO just to
  restart the world model. Test one handoff from Colab to Kaggle and one back to local CPU.

- [ ] **Check** — Both platforms produce a completion manifest, saved models, metrics and a replay. A fresh session can read them.

### Step 30. Test the forecast-assisted policy in ROS

Publish a diagnostic `/obstacles_predicted_ml` grid with the probe ID, timestamp and
frame. In baseline and shadow modes retain the [current predictive layer](catkin_ws/src/unity_slam_example/config/move_base_predicted.yaml)
on `/obstacles_predicted`. In RL mode pass forecast features directly into the policy.

Repeat the shadow and timing checks from step 19 with the complete inference pipeline.
Activate only a model that passed step 26. Run the same RL action server and guard.
Test full delivery with the classical planners disabled and verify the fallback logs.

- **Faults** — missing model, corrupt output, stale scan, missing map or goal transform, late inference,
  worker crash, canceled goal, clock reset and teleoperation takeover. Verify command
  ownership and that the next episode begins with clean state.

- [ ] **Check** — The combined controller meets its timing target and the baseline can be restored after every fault.

## Final comparison

### Step 31. Freeze the comparison

| Variant | Controller | What it isolates |
|---|---|---|
| A | Existing Navfn, DWA, reverse limiter and guard | Classical ROS reference |
| B | Direct PPO with sensor and goal history | Local navigation and steering |
| C | Direct PPO with the whole map and visit history | Learned route choice and recovery |
| D | C architecture with M0 probe forecasts | Analytic lookahead |
| E | C architecture with M1 forecasts and analytic robot motion | Learned traffic prediction |
| F | C architecture with M2 action-conditioned forecasts | Learned interaction and robot dynamics |

Use the same goal poses, command bounds, guard, physics and observable map sources.
Give B–F matched training budgets. Record the additional cost of model fitting and
inference. Include a full-control test where B–F have no access to classical planner
outputs. Evaluate the map's contribution on layouts with multiple routes.

Freeze these thresholds after baseline measurement and before opening the test split.

| Priority | Decision rule |
|---|---|
| 1. Contacts and completion | Zero contacts on ordinary cases, no fewer successful runs than A per core scene and no new contact scenario in the stress set. All nine ordinary Unity deliveries must finish at the intended stations. |
| 2. Full control | Complete a goal behind the robot, a forced reverse escape, a blocked-aisle detour and a final heading change without planner or manual assistance. Report success per maneuver, path length, total rotation, reverse distance and stalls over 3 s. |
| 3. Efficiency | Median travel time on jointly successful runs no more than 5% higher than A. Report p95, all timeouts, wait duration, minimum clearance, guard interventions per minute and recovery count. |
| 4. Added world model value | F must maintain the contact and completion criteria and improve either stall incidence or paired median time by at least 5% relative to C. Compare F with E and D to isolate action conditioning and report how often F fell back to C. |
| 5. Runtime | Meet the step 19 latency targets on the deployment CPU, fewer than 1% missed deadlines and correct fallback in every injected fault. |

- [ ] **Check** — Save one read-only experiment manifest containing model hashes, scenario assignments, metrics and thresholds.

### Step 32. Run the held-out scenarios

Run the equivalent Python variants headlessly first. Run eligible variants in the real ROS
harness. Record any excluded controller and why it remained offline.

- **Core cases** — empty route, `open_box`, `rack_end`, `aisle_narrow`, `cross`,
  `cross_fast`, `headon` and `busy`. Run 30 paired held-out busy seeds per variant.
  Repeat fixed scenarios five times per variant. Randomize variant order within each block.
- **Full-control cases** — add a goal behind the start, an aisle that closes after entry,
  a cul-de-sac with space to reverse, a two-route intersection and docking from both sides.
  Record the requested twist and any intervention on each tick. Count manual or classical
  takeovers as assisted outcomes. Verify final position and yaw independently.
- **Stress cases** — `aisle_tight`, `overtaken`, `sweeper`, unseen geometry and unexpected
  stops. Report every contact, including those on successful runs. For `goal_at_box`, a
  clean refusal to enter an occupied goal is the desired outcome.

- [ ] **Check** — Every scheduled trial has a result or an explicit failure reason. Paired runs use matching scenarios and seeds.

### Step 33. Verify complete Unity deliveries

Confirm the baseline, plain map-based PPO and the best eligible forecast-assisted policy in Unity.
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

Verify ROS entry points in [CMakeLists.txt](catkin_ws/src/unity_slam_example/CMakeLists.txt),
commit Unity assets with their `.meta` files and ignore generated datasets, checkpoints and
run directories. Keep an approved release bundle with its model card, schema, checksums,
frozen configuration and validation report.

Replay the same seeded intersection with A, C and F where eligible. Show the
robot's map, observed tracks, imagined outcomes, chosen twist and actual clearance. Include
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
    env/                         physics, scans, maps, traffic, rewards and benchmark
    rl/                          continuous PPO, map encoder and forecast features
    data/                        episode schema, splits, replay and branch generation
    world_model/                 recurrent dynamics, probes and uncertainty
    evaluation/                  paired trials, metrics and report generation
    export/                      ONNX conversion and parity checks
  tests/                         headless smoke, reset, reward, data and export tests
catkin_ws/src/unity_slam_example/
  nodes/                         experience_recorder, rl_navigation, command_selector, forecast_monitor
  config/learning.yaml           defaults, deadlines, feature schema and model locations
  test/                          ROS command, fallback and regression tests
UnityProject/Assets/Scripts/
  EpisodeManager.cs              seeded scenarios and resets
  CollisionReporter.cs           episode contact events and simulator labels
```

## Further experiments

After measuring full-control PPO, test training on imagined rollouts. Compare against
step 28 at the same number of real simulator interactions and report model prediction
error alongside any improvement in navigation.
