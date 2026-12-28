# Committed Navigation Policy (`Pred A* + PPO`)

- **`pred_astar_ppo.zip`** (`739 KB`): Stable-Baselines3 / PyTorch PPO checkpoint (`1,605,632` steps, `uc2-ppo-f75a8a232067/best.zip`, `25/26 = 96.2%` on the 13-scene benchmark, `16/16` unseen validation, guard OFF). Use this for PyTorch/SB3 evaluation, white-box adversarial attacks, or adversarial fine-tuning.
- **`catkin_ws/src/unity_slam_example/models/pred_astar_ppo.onnx`** (`122 KB`): Verified ONNX export (max action parity error `2.5e-07`) for live ROS/Unity inference (`bash scripts/run_ppo.sh`) or fast black-box rollouts via `onnxruntime`.

## Quick load (Python / Adversarial RL)
```python
from stable_baselines3 import PPO
from uc2_learning.env.global_plan import PLAN_LOOKAHEAD_M, RadialPredictivePlanner, plan_lookahead_pose

model = PPO.load("learning/models/pred_astar_ppo.zip", device="cpu")
# Pair with RadialPredictivePlanner (2.0 m lookahead) on WarehouseEnv(obs_mode="vector", guard_enabled=False, scan_only=True)
```
