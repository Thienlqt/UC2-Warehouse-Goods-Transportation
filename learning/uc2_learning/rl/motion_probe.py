"""Train-only feature diagnostic: predict mover contact within 2 s from obs, scan history, or planner tracks."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import time

import numpy as np

from uc2_learning.env.geometry import DT_DECISION
from uc2_learning.limits import MAX_VEL_THETA, MAX_VEL_X
from uc2_learning.rl import attack, cart_rl, paired
from uc2_learning.rl.mixed import MixedWarehouse

DRAW_SEED = 27501
N_SCENES = 180
TRAIN_SCENES = 120
HELDOUT_SCENES = N_SCENES - TRAIN_SCENES
SAMPLE_STRIDE = 5
HORIZON_STEPS = 20
HISTORY_LAGS = (6, 10, 15)

MAX_TRACKS = 4
TRACK_STRIDE = 12
TRACK_FEATURE_DIM = MAX_TRACKS * TRACK_STRIDE
TRACK_MAX_AGE_S = 0.5
TRACK_MIN_SPEED = 0.14
TRACK_MAX_SPEED = 1.25
CPA_HORIZON_S = 5.0

ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 27501
MODEL_NAMES = ("base", "history", "tracks")


def _finite_or_none(value):
    return None if value is None or not math.isfinite(value) else float(value)


def track_features(pose, tracks, now):
    out = np.zeros(TRACK_FEATURE_DIM, dtype=np.float32)
    if not tracks or pose is None or len(pose) < 3 or not math.isfinite(now):
        return out
    rx, ry, ryaw = float(pose[0]), float(pose[1]), float(pose[2])
    if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(ryaw)):
        return out
    c, s = math.cos(ryaw), math.sin(ryaw)
    candidates = []
    for item in tracks:
        if len(item) != 5:
            continue
        px, py, vx, vy, stamp = (float(v) for v in item)
        if not all(math.isfinite(v) for v in (px, py, vx, vy, stamp)):
            continue
        age = float(now) - stamp
        if not (0.0 <= age <= TRACK_MAX_AGE_S + 1e-9):
            continue
        speed = math.hypot(vx, vy)
        if not (TRACK_MIN_SPEED < speed <= TRACK_MAX_SPEED):
            continue
        dx = px + age * vx - rx
        dy = py + age * vy - ry
        rx_rel = c * dx + s * dy
        ry_rel = -s * dx + c * dy
        rvx = c * vx + s * vy
        rvy = -s * vx + c * vy
        dist = math.hypot(rx_rel, ry_rel)
        dot = rx_rel * rvx + ry_rel * rvy
        v2 = rvx * rvx + rvy * rvy
        approaching = dot < 0.0
        if approaching:
            t_cpa = min(CPA_HORIZON_S, -dot / v2)
            d_cpa = math.hypot(rx_rel + rvx * t_cpa, ry_rel + rvy * t_cpa)
        else:
            t_cpa = CPA_HORIZON_S
            d_cpa = dist
        closing = -dot / max(dist, 1e-6)
        proximity_cpa = math.exp(-d_cpa)
        urgency = math.exp(-t_cpa / 1.5) * proximity_cpa if approaching else 0.0
        rear_closing = max(0.0, -rx_rel / max(dist, 1e-6)) * max(0.0, closing)
        slot = (
            rx_rel / 6.0,
            ry_rel / 6.0,
            rvx,
            rvy,
            dist / 6.0,
            t_cpa / CPA_HORIZON_S,
            d_cpa / 6.0,
            closing,
            proximity_cpa,
            urgency,
            rear_closing,
            1.0,
        )
        priority = (-max(urgency, math.exp(-dist / 0.6)), t_cpa, dist)
        candidates.append((priority, slot))
    if not candidates:
        return out
    candidates.sort(key=lambda pair: pair[0])
    for idx, (_, slot) in enumerate(candidates[:MAX_TRACKS]):
        off = idx * TRACK_STRIDE
        out[off : off + TRACK_STRIDE] = slot
    return out


def base_features(obs):
    vec = obs["vector"] if isinstance(obs, dict) else obs
    scans = (1.0 - np.asarray(vec[:, :72], dtype=np.float32)).reshape(-1)
    frame = np.asarray(vec[-1], dtype=np.float32)
    motion = np.array([frame[72] / MAX_VEL_X, frame[73] / MAX_VEL_THETA], dtype=np.float32)
    goal = frame[74:78].astype(np.float32, copy=False)
    command = np.array([frame[126] / MAX_VEL_X, frame[127] / MAX_VEL_THETA], dtype=np.float32)
    return np.concatenate((scans, motion, goal, command)).astype(np.float32, copy=False)


def history_features(obs, scan_history, step):
    base = base_features(obs)
    older = [np.asarray(scan_history[max(0, step - lag)], dtype=np.float32) for lag in HISTORY_LAGS]
    return np.concatenate((base, *older)).astype(np.float32, copy=False)


def labels_for_episode(n_steps, mover_contact_step, horizon_steps=HORIZON_STEPS):
    y = np.zeros(n_steps, dtype=np.int64)
    if mover_contact_step is None:
        return y
    lo = max(0, int(mover_contact_step) - int(horizon_steps) + 1)
    hi = min(int(n_steps), int(mover_contact_step) + 1)
    if lo < hi:
        y[lo:hi] = 1
    return y


def split_by_scene(scene_ids, train_scenes=TRAIN_SCENES):
    ids = np.asarray(scene_ids, dtype=np.int64)
    train_mask = ids < int(train_scenes)
    return train_mask, ~train_mask


def _collect_scene(job):
    scene_idx, spec, split = job
    if split != "train":
        raise ValueError(f"motion_probe collects train split only, got {split!r}")
    if spec["family"] not in paired.CART_FAMILIES:
        raise ValueError(f"Expected cart family, got {spec['family']!r}")
    model = attack._model
    env = MixedWarehouse(model.pilot["mode"], 0, reward_version=model.pilot["reward_version"])
    try:
        obs, _ = env.reset(options={"case": attack.build(spec, "train")})
        sim = env.unwrapped
        planner = getattr(env, "_predictive_planner", None)
        scan_history = []
        sampled_steps, x_base, x_hist, x_tracks = [], [], [], []
        mover_contact_step = None
        step = 0
        terminated = truncated = False
        while not (terminated or truncated):
            vec = obs["vector"] if isinstance(obs, dict) else obs
            scan_history.append((1.0 - np.asarray(vec[-1, :72], dtype=np.float32)).copy())
            if step % SAMPLE_STRIDE == 0:
                base = base_features(obs)
                tracks = () if planner is None else planner._prev_tracks
                sampled_steps.append(step)
                x_base.append(base)
                x_hist.append(history_features(obs, scan_history, step))
                x_tracks.append(
                    np.concatenate((base, track_features(sim.get_robot_pose(), tracks, sim._elapsed_s)))
                )
            action = model.predict(obs, deterministic=True)[0]
            obs, _reward, terminated, truncated, info = env.step(action)
            if info["contact"] and info["mover_clearance"] <= 0.0:
                mover_contact_step = step
            step += 1
        ep_labels = labels_for_episode(step, mover_contact_step, HORIZON_STEPS)
        y = ep_labels[np.asarray(sampled_steps, dtype=np.int64)]
        return dict(
            scene_idx=int(scene_idx),
            family=spec["family"],
            reason=info["terminal_reason"],
            n_steps=int(step),
            mover_contact=mover_contact_step is not None,
            sampled_steps=np.asarray(sampled_steps, dtype=np.int64),
            y=y,
            X_base=np.asarray(x_base, dtype=np.float32),
            X_history=np.asarray(x_hist, dtype=np.float32),
            X_tracks=np.asarray(x_tracks, dtype=np.float32),
        )
    finally:
        env.close()


def average_precision(y_true, scores):
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape or y.size == 0:
        raise ValueError("y_true and scores must be non-empty 1D arrays of equal length")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("y_true must be binary (0 or 1)")
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[distinct]
    counts = distinct + 1
    precision = tps / counts
    recall = tps / float(positives)
    delta_recall = np.diff(np.r_[0.0, recall])
    return float(np.sum(delta_recall * precision))


def ridge_fit_predict(X_tr, y_tr, X_ev, alpha=1.0):
    x_tr = np.asarray(X_tr, dtype=np.float64)
    x_ev = np.asarray(X_ev, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.float64)
    alpha = float(alpha)
    if alpha <= 0.0 or not math.isfinite(alpha):
        raise ValueError(f"alpha must be positive and finite, got {alpha}")
    bias = float(y.mean())
    yc = y - bias
    if np.all(yc == 0.0):
        return np.full(len(x_ev), bias, dtype=np.float64)
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    keep = sd > 1e-6
    if not np.any(keep):
        return np.full(len(x_ev), bias, dtype=np.float64)
    xs_tr = (x_tr[:, keep] - mu[keep]) / sd[keep]
    xs_ev = (x_ev[:, keep] - mu[keep]) / sd[keep]
    n, d = xs_tr.shape
    if d <= n:
        gram = xs_tr.T @ xs_tr
        gram[np.diag_indices(d)] += alpha
        w = np.linalg.solve(gram, xs_tr.T @ yc)
    else:
        kernel = xs_tr @ xs_tr.T
        kernel[np.diag_indices(n)] += alpha
        w = xs_tr.T @ np.linalg.solve(kernel, yc)
    return xs_ev @ w + bias


def select_alpha(X_tr, y_tr, scene_ids_tr, alphas=ALPHA_GRID, n_folds=4):
    ids = np.asarray(scene_ids_tr, dtype=np.int64)
    unique = np.unique(ids)
    k = min(int(n_folds), len(unique))
    if k < 2:
        return float(alphas[len(alphas) // 2]), float("nan")
    fold_of_scene = {int(sid): idx % k for idx, sid in enumerate(unique)}
    folds = np.asarray([fold_of_scene[int(sid)] for sid in ids], dtype=np.int64)
    best_alpha = float(alphas[0])
    best_ap = -1.0
    for alpha in alphas:
        scores = []
        for fold in range(k):
            val_mask = folds == fold
            if int(y_tr[val_mask].sum()) == 0:
                continue
            pred = ridge_fit_predict(X_tr[~val_mask], y_tr[~val_mask], X_tr[val_mask], alpha=alpha)
            scores.append(average_precision(y_tr[val_mask], pred))
        if not scores:
            return float(alphas[len(alphas) // 2]), float("nan")
        mean_ap = float(np.mean(scores))
        if mean_ap > best_ap:
            best_ap = mean_ap
            best_alpha = float(alpha)
    return best_alpha, best_ap


def bootstrap_paired_ap(y_true, scene_ids, scores_by_name, n_boot=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    y = np.asarray(y_true, dtype=np.int64)
    ids = np.asarray(scene_ids, dtype=np.int64)
    scores = {name: np.asarray(val, dtype=np.float64) for name, val in scores_by_name.items()}
    names = tuple(scores.keys())
    point_ap = {name: average_precision(y, scores[name]) for name in names}
    unique_scenes = np.unique(ids)
    groups = [np.flatnonzero(ids == sid) for sid in unique_scenes]
    rng = np.random.default_rng(seed)
    boot_ap = {name: [] for name in names}
    boot_delta = {name: [] for name in names if name != "base"}
    for _ in range(int(n_boot)):
        picks = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[int(p)] for p in picks])
        yb = y[idx]
        if int(yb.sum()) == 0:
            continue
        aps = {name: average_precision(yb, scores[name][idx]) for name in names}
        base_ap = aps["base"]
        for name in names:
            boot_ap[name].append(aps[name])
            if name != "base":
                boot_delta[name].append(aps[name] - base_ap)
    result = {}
    for name in names:
        vals = boot_ap[name]
        ci = np.percentile(vals, [2.5, 97.5]).tolist() if vals else [None, None]
        entry = dict(ap=_finite_or_none(point_ap[name]), ci95=[_finite_or_none(c) for c in ci])
        if name != "base":
            dvals = boot_delta[name]
            if dvals:
                d_lo, d_hi = np.percentile(dvals, [2.5, 97.5]).tolist()
            else:
                d_lo = d_hi = None
            entry["delta_vs_base"] = dict(
                point=_finite_or_none(point_ap[name] - point_ap["base"]),
                low=_finite_or_none(d_lo),
                high=_finite_or_none(d_hi),
                boot_valid=len(dvals),
            )
        result[name] = entry
    return result


def evaluate_probe(dataset, alphas=ALPHA_GRID, n_boot=BOOTSTRAP_REPLICATES, boot_seed=BOOTSTRAP_SEED):
    y = np.asarray(dataset["y"], dtype=np.int64)
    scene_ids = np.asarray(dataset["scene_ids"], dtype=np.int64)
    tr_mask, ho_mask = split_by_scene(scene_ids, TRAIN_SCENES)
    if not np.any(tr_mask) or not np.any(ho_mask):
        raise ValueError("Both train and heldout scene splits must be non-empty")
    selected_alphas = {}
    cv_aps = {}
    ho_scores = {}
    for name in MODEL_NAMES:
        x_mat = dataset[f"X_{name}"]
        alpha, cv_ap = select_alpha(x_mat[tr_mask], y[tr_mask], scene_ids[tr_mask], alphas=alphas)
        selected_alphas[name] = alpha
        cv_aps[name] = _finite_or_none(cv_ap)
        ho_scores[name] = ridge_fit_predict(x_mat[tr_mask], y[tr_mask], x_mat[ho_mask], alpha=alpha)
    models = bootstrap_paired_ap(
        y[ho_mask], scene_ids[ho_mask], ho_scores, n_boot=n_boot, seed=boot_seed
    )
    for name in MODEL_NAMES:
        models[name]["train_cv_ap"] = cv_aps[name]
    return dict(alphas=dict(grid=list(alphas), selected=selected_alphas), models=models)


def run_probe(workers=6):
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    started = time.monotonic()
    specs, draw_counts = cart_rl.draw(np.random.default_rng(DRAW_SEED), N_SCENES, True)
    jobs = [(idx, spec, "train") for idx, spec in enumerate(specs)]
    with attack._pool(cart_rl.PARENT, workers) as pool:
        episodes = sorted(pool.map(_collect_scene, jobs), key=lambda ep: ep["scene_idx"])

    y = np.concatenate([ep["y"] for ep in episodes])
    scene_ids = np.concatenate([np.full(len(ep["y"]), ep["scene_idx"], dtype=np.int64) for ep in episodes])
    x_base = np.concatenate([ep["X_base"] for ep in episodes], axis=0)
    x_history = np.concatenate([ep["X_history"] for ep in episodes], axis=0)
    x_tracks = np.concatenate([ep["X_tracks"] for ep in episodes], axis=0)
    track_nonzero = np.any(x_tracks[:, -TRACK_FEATURE_DIM:] != 0.0, axis=1)

    tr_mask, ho_mask = split_by_scene(scene_ids, TRAIN_SCENES)
    tr_eps = episodes[:TRAIN_SCENES]
    ho_eps = episodes[TRAIN_SCENES:]
    dataset = dict(y=y, scene_ids=scene_ids, X_base=x_base, X_history=x_history, X_tracks=x_tracks)
    scored = evaluate_probe(dataset)

    by_family = {}
    for fam in paired.CART_FAMILIES:
        f_eps = [ep for ep in ho_eps if ep["family"] == fam]
        by_family[fam] = dict(
            scenes=len(f_eps),
            mover_contacts=sum(ep["mover_contact"] for ep in f_eps),
            positives=int(sum(ep["y"].sum() for ep in f_eps)),
            samples=int(sum(len(ep["y"]) for ep in f_eps)),
        )

    return dict(
        seed=DRAW_SEED,
        parent=str(cart_rl.PARENT),
        parent_sha256=paired._sha256_file(cart_rl.PARENT),
        split="train",
        scenes=dict(total=N_SCENES, train=TRAIN_SCENES, heldout=HELDOUT_SCENES, draws=draw_counts),
        sampling=dict(
            stride_steps=SAMPLE_STRIDE,
            horizon_s=round(HORIZON_STEPS * DT_DECISION, 3),
            horizon_steps=HORIZON_STEPS,
            history_lags_s=[round(lag * DT_DECISION, 3) for lag in HISTORY_LAGS],
        ),
        dims=dict(
            base=int(x_base.shape[1]),
            history=int(x_history.shape[1]),
            tracks=int(x_tracks.shape[1]),
            track_slot_dim=TRACK_FEATURE_DIM,
        ),
        train_summary=dict(
            samples=int(tr_mask.sum()),
            positives=int(y[tr_mask].sum()),
            mover_contact_scenes=sum(ep["mover_contact"] for ep in tr_eps),
            track_nonzero_frac=float(track_nonzero[tr_mask].mean()),
        ),
        heldout_summary=dict(
            samples=int(ho_mask.sum()),
            positives=int(y[ho_mask].sum()),
            mover_contact_scenes=sum(ep["mover_contact"] for ep in ho_eps),
            track_nonzero_frac=float(track_nonzero[ho_mask].mean()),
            reasons=dict(Counter(ep["reason"] for ep in ho_eps)),
            by_family=by_family,
        ),
        bootstrap=dict(replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED),
        seconds=round(time.monotonic() - started, 3),
        **scored,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(run_probe(args.workers), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
