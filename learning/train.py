"""Headless local and private Kaggle PPO jobs. See TRAINING.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

from uc2_learning.limits import LEGACY_VELOCITY_LIMITS, VELOCITY_LIMITS
from uc2_learning.rl import SCRATCH_REWARD_VERSION

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs/ppo"
ARCHIVE = ROOT / "runs/ppo-archive"
PRACTICE_CHECKPOINTS = tuple(f"best-1{letter}" for letter in "ABCDEF") + ("best-2A", "best-3A")


def read(path):
    return json.loads(path.read_text())


def verify(folder):
    report = read(folder/"report.json")
    files = report["artifacts"]
    if "progress.jsonl" not in files or (report["arguments"]["command"] == "train" and "latest.zip" not in files):
        raise ValueError("Missing report artifacts")
    allowed = {"latest.zip", "best.zip", "progress.jsonl", "metrics.png",
               "validation.pdf", "trajectories.jsonl.gz", *(f"{c}.zip" for c in PRACTICE_CHECKPOINTS)}
    for name, sha in files.items():
        if name not in allowed or hashlib.sha256((folder/name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Invalid artifact {name}")
    return report


def prepare(folder, owner, args, source):
    from build_kaggle import build_notebook
    path = folder/"pilot.ipynb"
    build_notebook(path)
    nb = read(path)
    cells = nb["cells"]
    idx = next(i for i,c in enumerate(cells) if c["id"] == "kaggle-run")
    nb["cells"] = cells[:idx+1]
    cells[0]["source"] = ["# UC2 headless PPO " + args["command"]]
    cells[idx]["source"] = f'''args = {args!r}
out = Path("/kaggle/working")
checkpoint = ""
if args.get("checkpoint_sha256"):
    matches = [p for p in Path("/kaggle/input").rglob(args["checkpoint_name"])
               if hashlib.sha256(p.read_bytes()).hexdigest() == args["checkpoint_sha256"]]
    if len(matches) != 1:
        raise RuntimeError("Expected one matching private checkpoint")
    checkpoint = str(matches[0])
subprocess.run([sys.executable, "-m", "uc2_learning.rl.pilot", json.dumps(args),
                str(out), checkpoint], env=env, check=True)
'''.splitlines(keepends=True)
    path.write_text(json.dumps(nb))
    meta = dict(id=owner+"/"+folder.name, title="UC2 PPO "+folder.name.split("-")[-1],
                code_file=path.name, kernel_type="notebook", language="python",
                enable_gpu=args["device"]=="cuda", is_private=True, enable_internet=True,
                kernel_sources=[source] if source else [])
    (folder/"kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def monitor(api, folder, job):
    print(f"Reconnect with python3 learning/train.py status {folder.name}", flush=True)
    last = None
    while True:
        result = api.kernels_status(job)
        status = result.status.name
        if status != last:
            print(job, status, flush=True)
            last = status
        if status == "COMPLETE":
            break
        if status not in ("NEW_SCRIPT","QUEUED","RUNNING"):
            raise SystemExit(result.failure_message or status)
        time.sleep(20)
    api.kernels_output(job, str(folder), file_pattern=r"^(report\.json|metrics\.png|validation\.pdf|trajectories\.jsonl\.gz|progress\.jsonl|latest\.zip|best(?:-1[A-F]|-[23]A)?\.zip)$", force=True)


def job_dir(name):
    if not re.fullmatch(r"uc2-ppo-[0-9a-f]{12}", name):
        raise SystemExit("Use the printed uc2-ppo-... job ID")
    active = RUNS/name
    return ARCHIVE/name if not active.exists() and (ARCHIVE/name).exists() else active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["benchmark","train","evaluate","status","export"])
    parser.add_argument("job", nargs="?")
    parser.add_argument("--host", choices=["local","kaggle"], default="local")
    checkpoint_source = parser.add_mutually_exclusive_group()
    checkpoint_source.add_argument("--resume", metavar="JOB")
    checkpoint_source.add_argument("--fine-tune", metavar="JOB",
                                   help="Fine-tune a V8 checkpoint to V9 or a V11 checkpoint to V13 (Radial Predictive A*)")
    parser.add_argument("--two-cart-only", action="store_true",
                        help="Resume scratch V8 with two-cart training crossings as the only change")
    parser.add_argument("--global-planner", action="store_true",
                        help="Train scratch PPO local controller following A* 2 m lookahead waypoints")
    parser.add_argument("--adversarial", type=Path, metavar="ROWS.jsonl",
                        help="Mix the failed attacks from uc2_learning.rl.attack into local training. "
                             "Resumes --resume JOB, or the committed pred_astar_ppo.zip")
    parser.add_argument("--start", type=Path, metavar="ZIP",
                        help="Checkpoint --adversarial starts from without --resume (default: the committed model)")
    parser.add_argument("--attack-fraction", type=float,
                        help="Share of training resets drawn from the attacks (default 0.3)")
    parser.add_argument("--checkpoint", choices=("latest", "best", *PRACTICE_CHECKPOINTS), default="latest")
    parser.add_argument("--reward-version", type=int, choices=[2,3])
    parser.add_argument("--recipe", choices=["scratch", "legacy", "assisted"],
                        help="Fresh runs default to scratch. Resumed runs inherit the recipe.")
    parser.add_argument("--split", choices=["validation", "test"],
                        help="Scratch evaluation split. Training uses validation only.")
    parser.add_argument("--detour-curriculum", action="store_true",
                        help="Start obstacle practice from an assisted Stage 1G checkpoint")
    parser.add_argument("--escape-curriculum", action="store_true",
                        help="Start dead-end practice from a verified Level 3 entry checkpoint")
    parser.add_argument("--curriculum", choices=["original", "gradual"])
    parser.add_argument("--mode", choices=["vector","full"])
    parser.add_argument("--device", choices=["cpu","cuda","mps"], default="cpu")
    env_backend = parser.add_mutually_exclusive_group()
    env_backend.add_argument("--parallel-envs", dest="parallel_envs", action="store_true", default=None,
                             help="Run simulators in separate CPU processes")
    env_backend.add_argument("--serial-envs", dest="parallel_envs", action="store_false",
                             help="Run simulators sequentially in one process")
    parser.add_argument("--workers", type=int, choices=[1,2,4])
    parser.add_argument("--rollout", type=int, choices=[16,64,128,256,512])
    parser.add_argument("--seed", type=int, choices=[11,22,33])
    parser.add_argument("--steps", type=int, default=10000, help="Additional transitions rounded up to full rollouts")
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--dry-run", action="store_true", help="Build the private notebook locally without submitting")
    parser.add_argument("--output", type=Path, help="Destination ONNX file for export")
    a = parser.parse_args()
    if a.fine_tune and a.command != "train":
        parser.error("--fine-tune applies to training only")
    if a.two_cart_only and (a.command != "train" or not a.resume):
        parser.error("--two-cart-only requires train --resume from a V8 checkpoint")
    if a.adversarial and (a.command != "train" or a.host != "local" or a.dry_run or a.fine_tune
                          or a.two_cart_only):
        parser.error("--adversarial applies to local train only (the rows file is not uploaded to Kaggle)")
    if a.start and (not a.adversarial or a.resume or not a.start.is_file()):
        parser.error("--start takes an existing checkpoint, with --adversarial and without --resume")
    if a.adversarial and not a.adversarial.is_file():
        parser.error(f"No attack rows at {a.adversarial}")
    if a.attack_fraction is not None and (not a.adversarial or not 0 < a.attack_fraction < 1):
        parser.error("--attack-fraction needs --adversarial and 0 < fraction < 1")
    if a.command == "export":
        if not a.job or a.host != "local" or a.resume or a.dry_run:
            parser.error("Use local export JOB [--checkpoint best] [--output FILE]")
        folder = job_dir(a.job)
        report = verify(folder)
        source = a.checkpoint + ".zip"
        if report.get("recipe") != "scratch" or source not in report["artifacts"]:
            parser.error("Export requires a verified scratch job and an available checkpoint")
        python = ROOT/".venv/bin/python"
        destination = a.output or folder/(a.checkpoint + ".onnx")
        subprocess.run([str(python) if python.exists() else sys.executable, "-m",
                        "uc2_learning.export.scratch_policy", str(folder/source), str(destination.resolve())],
                       cwd=ROOT, check=True)
        return
    if a.output:
        parser.error("--output applies to export only")
    if a.command == "status":
        if not a.job:
            parser.error("status requires a job ID")
        folder = job_dir(a.job)
        if (folder/"report.json").exists() and all((folder/name).exists() for name in read(folder/"report.json")["artifacts"]):
            print(json.dumps(verify(folder), indent=2))
            return
        a.host = "kaggle"
    elif a.job or a.steps < 1 or a.seconds < 1:
        parser.error("Use positive budgets and --resume JOB for checkpoint recovery")
    if (a.command == "evaluate" and not a.resume) or (a.command == "benchmark" and a.resume):
        parser.error("Evaluation requires --resume JOB. Benchmarks start fresh.")
    if a.split and a.command != "evaluate":
        parser.error("--split applies to evaluation only")
    if a.detour_curriculum and (a.command != "train" or not a.resume):
        parser.error("--detour-curriculum requires train --resume from an assisted Stage 1G checkpoint")
    if a.escape_curriculum and (a.command != "train" or not a.resume or a.detour_curriculum):
        parser.error("--escape-curriculum requires train --resume from a verified Level 3 entry")
    remote = a.host == "kaggle"
    if remote and a.device == "mps":
        parser.error("MPS is local only")
    api = None
    if remote and not a.dry_run:
        interpreter = ROOT/"runs/kaggle/cli/bin/python"
        if Path(sys.prefix) != interpreter.parents[1]:
            os.execv(str(interpreter), [str(interpreter), *sys.argv])
        from kaggle import api
        owner = api.config_values.get("username")
        if not owner:
            raise SystemExit("Kaggle login required")
    else:
        owner = "offline"
    if a.command == "status":
        meta = read(folder/"kernel-metadata.json")
        if not api or meta["id"] != owner+"/"+a.job:
            parser.error("Expected a submitted job for this account")
        monitor(api, folder, meta["id"])
    else:
        checkpoint, source, old = None, None, {}
        parent_id = a.resume or a.fine_tune
        if a.adversarial and not parent_id:
            checkpoint = a.start.resolve() if a.start else ROOT/"models/pred_astar_ppo.zip"
            # Such a file has no job report; these are the settings stored in the committed policy.
            prior = dict(recipe="scratch", reward_version=13, global_planner=True,
                         arguments=dict(mode="vector", seed=11, workers=4, rollout=512),
                         artifacts={checkpoint.name: hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
            old = prior["arguments"]
        if parent_id:
            parent = job_dir(parent_id)
            prior = verify(parent)
            if a.two_cart_only and (prior.get("recipe") != "scratch" or prior.get("reward_version") != 8):
                parser.error("--two-cart-only requires a scratch V8 checkpoint")
            if a.fine_tune and (prior.get("recipe") != "scratch" or prior.get("reward_version") not in (8, 11)
                                or prior.get("guard_enabled") is not False):
                parser.error("Fine-tuning requires a verified guard-free scratch V8 or V11 checkpoint")
            if (a.command == "train" and not (a.fine_tune or a.two_cart_only) and prior.get("recipe") == "scratch"
                    and prior.get("reward_version") not in (SCRATCH_REWARD_VERSION, 10, 11, 13)):
                parser.error(f"Scratch reward V{SCRATCH_REWARD_VERSION} requires a fresh job or --fine-tune from V8.")
            if (a.command == "train" and prior.get("recipe") != "scratch"
                    and prior.get("reward_version", 1) not in (2, 3)):
                parser.error("Legacy checkpoint. Use evaluate or start a fresh training job without --resume.")
            if ((a.reward_version and a.reward_version != prior.get("reward_version", 1))
                    or (a.curriculum and a.curriculum != prior.get("curriculum", "original"))
                    or (a.recipe and a.recipe != prior.get("recipe", "legacy"))):
                parser.error("Changing reward, curriculum or recipe requires a fresh run")
            if (a.command == "train"
                    and prior.get("velocity_limits", LEGACY_VELOCITY_LIMITS) != VELOCITY_LIMITS):
                parser.error("This checkpoint uses older speed limits. Start a fresh job at the new limits.")
            old = prior["arguments"]
            checkpoint = parent/(a.checkpoint+".zip")
            if checkpoint.name not in prior["artifacts"]:
                parser.error("Selected checkpoint unavailable in that job")
            if remote:
                source = read(parent/"kernel-metadata.json")["id"]
                if api and source != owner+"/"+parent.name:
                    parser.error("Resume requires this account's private Kaggle output")
        recipe = prior.get("recipe", "legacy") if checkpoint else a.recipe or "scratch"
        scratch = recipe == "scratch"
        if scratch and (a.curriculum or a.reward_version or a.detour_curriculum or a.escape_curriculum):
            parser.error("Scratch PPO uses the fixed mixed distribution and its own reward")
        if not scratch and a.split:
            parser.error("--split requires a scratch checkpoint")
        if scratch and checkpoint and any(value is not None and value != old.get(key) for key, value in
                                          (("mode", a.mode), ("seed", a.seed),
                                           ("workers", a.workers), ("rollout", a.rollout))):
            parser.error("Scratch checkpoints retain their mode, seed, worker count, and rollout")
        args = dict(command=a.command, workers=a.workers or old.get("workers", 1 if scratch and not remote else 4),
                    rollout=a.rollout or old.get("rollout",512), seed=a.seed or old.get("seed",11),
                    mode=a.mode or old.get("mode", "full" if scratch else "vector"), device=a.device,
                    steps=a.steps, seconds=a.seconds,
                    parallel_envs=old.get("parallel_envs", False) if a.parallel_envs is None else a.parallel_envs)
        args.update(reward_version=prior.get("reward_version", 1) if checkpoint else a.reward_version or 2,
                    curriculum=prior.get("curriculum", "original") if checkpoint else a.curriculum or "original")
        args["recipe"] = recipe
        if scratch:
            args["curriculum"] = "none"
            args.pop("reward_version")
            if a.command == "evaluate":
                args["split"] = a.split or "validation"
        args["detour_curriculum"] = a.detour_curriculum or (
            prior.get("detour_curriculum", False) if checkpoint else False)
        if a.detour_curriculum and not prior.get("detour_curriculum", False):
            if (prior.get("recipe") != "assisted" or prior.get("stage") != "1G"
                    or prior.get("streak", 0) < 1 or a.checkpoint != "latest"):
                parser.error("Start detour practice from the latest assisted Stage 1G checkpoint with a passing round")
        args["escape_curriculum"] = a.escape_curriculum or (
            prior.get("escape_curriculum", False) if checkpoint else False)
        if a.escape_curriculum and not prior.get("escape_curriculum", False):
            if (not prior.get("detour_target_met") or prior.get("level") != 3
                    or a.checkpoint != "latest"):
                parser.error("Start dead-end practice from a latest checkpoint that reached Level 3 and passed detour validation")
        if args["recipe"] == "assisted":
            if not checkpoint and a.curriculum is None:
                args["curriculum"] = "gradual"
            if args["mode"] != "vector" or args["curriculum"] != "gradual" or args["reward_version"] != 2:
                parser.error("The assisted recipe uses vector observations, V2 and the gradual curriculum")
        if checkpoint:
            args.update(checkpoint_name=checkpoint.name, checkpoint_sha256=prior["artifacts"][checkpoint.name],
                        parent=parent_id)
        if a.fine_tune:
            args["fine_tune"] = True
        if a.two_cart_only:
            args["two_cart_only"] = True
        if a.adversarial:
            args.update(attacks=str(a.adversarial.resolve()),
                        attack_fraction=a.attack_fraction or .3)
        if a.global_planner or (checkpoint and prior.get("global_planner")):
            if a.two_cart_only or (a.fine_tune and prior.get("reward_version") != 11):
                parser.error("--global-planner cannot be combined with V8 --fine-tune or --two-cart-only")
            if checkpoint and not prior.get("global_planner"):
                parser.error("--global-planner requires a fresh run or resuming a --global-planner checkpoint")
            args["global_planner"] = True
        folder = RUNS/("uc2-ppo-"+secrets.token_hex(6))
        folder.mkdir(parents=True)
        print("Job",folder.name, flush=True)
        if remote or a.dry_run:
            meta = prepare(folder, owner, args, source)
            if a.dry_run:
                print("Prepared locally", folder)
                return
            pushed = api.kernels_push(str(folder))
            if pushed is None or pushed.error:
                raise SystemExit(pushed.error if pushed else "Submission failed")
            monitor(api, folder, meta["id"])
        else:
            python = ROOT/".venv/bin/python"
            env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            for key in ("DISPLAY","WAYLAND_DISPLAY","PYTHONPATH"):
                env.pop(key,None)
            subprocess.run([str(python) if python.exists() else sys.executable, "-m",
                            "uc2_learning.rl.pilot", json.dumps(args), str(folder),
                            str(checkpoint or "")], cwd=ROOT, env=env, check=True)
    print(json.dumps(verify(folder), indent=2))
    print("Verified",folder)


if __name__ == "__main__":
    main()
