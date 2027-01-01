import json
import math
import subprocess
import sys

import numpy as np
import pytest

from uc2_learning.rl import motion_probe


def test_constants_and_light_imports():
    assert motion_probe.DRAW_SEED == 27501
    assert motion_probe.N_SCENES == 180
    assert motion_probe.TRAIN_SCENES == 120
    assert motion_probe.HELDOUT_SCENES == 60
    assert motion_probe.SAMPLE_STRIDE == 5
    assert motion_probe.HORIZON_STEPS == 20
    assert motion_probe.HISTORY_LAGS == (6, 10, 15)
    assert motion_probe.TRACK_FEATURE_DIM <= 48

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import uc2_learning.rl.motion_probe; "
            "assert 'torch' not in sys.modules; assert 'stable_baselines3' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_track_features_empty_and_filtering():
    pose = (1.0, 2.0, 0.3)
    now = 5.0
    for tracks in (None, [], ()):
        out = motion_probe.track_features(pose, tracks, now)
        assert isinstance(out, np.ndarray)
        assert out.ndim == 1
        assert out.dtype == np.float32
        assert len(out) == motion_probe.TRACK_FEATURE_DIM <= 48
        np.testing.assert_array_equal(out, 0.0)

    bad_tracks = [
        (2.0, 2.0, -0.5, 0.0, now - 0.51),
        (2.0, 2.0, -0.5, 0.0, now + 0.01),
        (2.0, 2.0, 0.05, 0.05, now),
        (2.0, 2.0, 0.14, 0.0, now),
        (2.0, 2.0, 1.30, 0.0, now),
        (float("nan"), 2.0, 0.5, 0.0, now),
        (2.0, 2.0, float("inf"), 0.0, now),
    ]
    out = motion_probe.track_features(pose, bad_tracks, now)
    np.testing.assert_array_equal(out, 0.0)

    good_track = [(0.0, 2.0, 0.5, 0.0, now - 0.5)]
    good_out = motion_probe.track_features(pose, good_track, now)
    assert np.any(good_out != 0.0)


def test_track_features_translation_rotation_invariance_and_extrapolation():
    pose0 = (0.0, 0.0, 0.0)
    tracks0 = [
        (-1.5, 0.1, 0.6, 0.0, 2.0),
        (1.2, -1.4, 0.0, 0.5, 1.7),
    ]
    now = 2.0
    base = motion_probe.track_features(pose0, tracks0, now)

    tx, ty = 7.3, -4.1
    pose_t = (pose0[0] + tx, pose0[1] + ty, pose0[2])
    tracks_t = [(x + tx, y + ty, vx, vy, st) for x, y, vx, vy, st in tracks0]
    np.testing.assert_allclose(motion_probe.track_features(pose_t, tracks_t, now), base, atol=1e-5)

    angle = 1.13
    c, s = math.cos(angle), math.sin(angle)
    pose_r = (tx, ty, angle)
    tracks_r = [
        (tx + c * x - s * y, ty + s * x + c * y, c * vx - s * vy, s * vx + c * vy, st)
        for x, y, vx, vy, st in tracks0
    ]
    np.testing.assert_allclose(motion_probe.track_features(pose_r, tracks_r, now), base, atol=1e-5)

    stale = [(-1.0, 0.2, 0.5, -0.1, 1.7)]
    extrap = [(-1.0 + 0.3 * 0.5, 0.2 + 0.3 * (-0.1), 0.5, -0.1, 2.0)]
    np.testing.assert_allclose(
        motion_probe.track_features(pose0, stale, 2.0),
        motion_probe.track_features(pose0, extrap, 2.0),
        atol=1e-5,
    )


def test_track_features_highlights_rear_threat_and_ignores_receding():
    pose = (0.0, 0.0, 0.0)
    now = 3.0
    s = motion_probe.TRACK_STRIDE

    rear_hit = motion_probe.track_features(pose, [(-1.2, 0.0, 0.6, 0.0, now)], now)
    rear_away = motion_probe.track_features(pose, [(-1.2, 0.0, -0.6, 0.0, now)], now)
    slot_hit = rear_hit[:s]
    slot_away = rear_away[:s]

    assert slot_hit[0] < 0.0
    assert slot_hit[2] > 0.0
    assert slot_hit[5] == pytest.approx(2.0 / 5.0, abs=1e-5)
    assert slot_hit[6] == pytest.approx(0.0, abs=1e-5)
    assert slot_hit[7] == pytest.approx(0.6, abs=1e-5)
    assert slot_hit[9] > slot_away[9]
    assert slot_hit[10] > 0.0
    assert slot_hit[11] == 1.0

    assert slot_away[5] == pytest.approx(1.0, abs=1e-5)
    assert slot_away[7] < 0.0
    assert slot_away[9] == pytest.approx(0.0, abs=1e-5)
    assert slot_away[10] == pytest.approx(0.0, abs=1e-5)
    assert slot_away[11] == 1.0

    crowded = [
        (5.0, 5.0, 0.0, 0.5, now),
        (-5.0, -4.0, -0.5, 0.0, now),
        (4.0, -4.0, 0.5, -0.2, now),
        (0.5, -1.0, 0.0, 0.5, now),
        (-1.0, 0.0, 0.6, 0.0, now),
    ]
    out = motion_probe.track_features(pose, crowded, now)
    assert out.shape == (motion_probe.TRACK_FEATURE_DIM,)
    assert out[0] < 0.0 and out[2] > 0.0
    assert out[s + 1] < 0.0 and out[s + 3] > 0.0


def test_base_and_history_features_padding_and_no_leakage():
    rng = np.random.default_rng(7)
    obs = rng.uniform(0.0, 1.0, size=(4, 128)).astype(np.float32)
    base = motion_probe.base_features(obs)
    assert base.shape == (4 * 72 + 2 + 4 + 2,)
    assert base.dtype == np.float32

    tampered = obs.copy()
    tampered[:, 78:126] = 99.0
    tampered[:3, 72:] = -99.0
    np.testing.assert_array_equal(motion_probe.base_features(tampered), base)

    scans = [np.full(72, float(k) / 100.0, dtype=np.float32) for k in range(30)]
    h0 = motion_probe.history_features(obs, scans, 0)
    assert h0.shape == (len(base) + 3 * 72,)
    np.testing.assert_array_equal(h0[: len(base)], base)
    for lag_idx in range(3):
        sl = h0[len(base) + lag_idx * 72 : len(base) + (lag_idx + 1) * 72]
        np.testing.assert_array_equal(sl, scans[0])

    h8 = motion_probe.history_features(obs, scans, 8)
    np.testing.assert_array_equal(h8[len(base) : len(base) + 72], scans[2])
    np.testing.assert_array_equal(h8[len(base) + 72 : len(base) + 144], scans[0])
    np.testing.assert_array_equal(h8[len(base) + 144 : len(base) + 216], scans[0])

    scans_future_poisoned = [s.copy() for s in scans]
    for j in range(15, 30):
        scans_future_poisoned[j].fill(777.0)
    h20_clean = motion_probe.history_features(obs, scans, 20)
    h20_poison = motion_probe.history_features(obs, scans_future_poisoned, 20)
    np.testing.assert_array_equal(h20_clean, h20_poison)
    np.testing.assert_array_equal(h20_clean[len(base) : len(base) + 72], scans[14])
    np.testing.assert_array_equal(h20_clean[len(base) + 72 : len(base) + 144], scans[10])
    np.testing.assert_array_equal(h20_clean[len(base) + 144 : len(base) + 216], scans[5])


def test_labels_and_scene_split_and_train_only_guard():
    y_hit = motion_probe.labels_for_episode(30, mover_contact_step=25, horizon_steps=20)
    assert y_hit.dtype == np.int64
    assert y_hit.tolist() == [0] * 6 + [1] * 20 + [0] * 4

    y_none = motion_probe.labels_for_episode(10, mover_contact_step=None, horizon_steps=20)
    np.testing.assert_array_equal(y_none, 0)

    scene_ids = np.repeat(np.arange(180), 4)
    tr_mask, ho_mask = motion_probe.split_by_scene(scene_ids, train_scenes=120)
    assert tr_mask.sum() == 120 * 4
    assert ho_mask.sum() == 60 * 4
    assert np.all(scene_ids[tr_mask] < 120)
    assert np.all(scene_ids[ho_mask] >= 120)
    assert set(scene_ids[tr_mask]).isdisjoint(set(scene_ids[ho_mask]))

    with pytest.raises(ValueError, match="train"):
        motion_probe._collect_scene((0, dict(family="crossing", seed=1), "validation"))
    with pytest.raises(ValueError, match="cart"):
        motion_probe._collect_scene((0, dict(family="open", seed=1), "train"))


def test_average_precision_exact_and_ties():
    assert motion_probe.average_precision([1, 1, 0, 0], [4, 3, 2, 1]) == pytest.approx(1.0)
    assert motion_probe.average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6]) == pytest.approx(5.0 / 6.0)
    assert motion_probe.average_precision([0, 0, 1, 1], [4, 3, 2, 1]) == pytest.approx(5.0 / 12.0)
    assert motion_probe.average_precision([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert math.isnan(motion_probe.average_precision([0, 0, 0], [0.1, 0.2, 0.3]))


def test_ridge_fit_predict_alpha_cv_and_paired_bootstrap():
    rng = np.random.default_rng(19)
    n_tr, n_ho = 120, 60
    X_tr = np.column_stack([rng.normal(size=(n_tr, 4)), np.full(n_tr, 3.0)])
    y_tr = (X_tr[:, 0] + 0.5 * X_tr[:, 1] + rng.normal(0.0, 0.2, n_tr) > 0.5).astype(np.int64)
    X_ho = np.column_stack([rng.normal(size=(n_ho, 4)), np.full(n_ho, 3.0)])
    y_ho = (X_ho[:, 0] + 0.5 * X_ho[:, 1] + rng.normal(0.0, 0.2, n_ho) > 0.5).astype(np.int64)

    pred = motion_probe.ridge_fit_predict(X_tr, y_tr, X_ho, alpha=1.0)
    assert pred.shape == (n_ho,) and np.all(np.isfinite(pred))
    assert motion_probe.average_precision(y_ho, pred) > 0.8

    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    keep = sd > 1e-6
    X_tr_s = np.zeros_like(X_tr)
    X_ho_s = np.zeros_like(X_ho)
    X_tr_s[:, keep] = (X_tr[:, keep] - mu[keep]) / sd[keep]
    X_ho_s[:, keep] = (X_ho[:, keep] - mu[keep]) / sd[keep]
    w = np.linalg.solve(X_tr_s.T @ X_tr_s + np.eye(X_tr.shape[1]), X_tr_s.T @ (y_tr - y_tr.mean()))
    np.testing.assert_allclose(pred, X_ho_s @ w + y_tr.mean(), atol=1e-6)

    X_ho_mut = X_ho.copy()
    X_ho_mut[0, :] = 1e6
    pred_mut = motion_probe.ridge_fit_predict(X_tr, y_tr, X_ho_mut, alpha=1.0)
    np.testing.assert_allclose(pred_mut[1:], pred[1:], atol=1e-6)

    const_pred = motion_probe.ridge_fit_predict(X_tr, np.zeros(n_tr, dtype=np.int64), X_ho, alpha=1.0)
    np.testing.assert_array_equal(const_pred, 0.0)

    scene_ids_tr = np.repeat(np.arange(12), 10)
    best_a, best_cv = motion_probe.select_alpha(X_tr, y_tr, scene_ids_tr, (0.1, 1.0, 10.0), n_folds=4)
    assert best_a in (0.1, 1.0, 10.0)
    assert 0.0 <= best_cv <= 1.0

    # Per-scene bootstrap keeps each scene's rows together and pairs base vs candidate.
    ho_scenes = np.repeat(np.arange(20), 4)
    y_boot = np.zeros(80, dtype=np.int64)
    y_boot[::4] = 1
    s_base = np.where(y_boot == 1, 0.5, 0.45)
    s_good = np.where(y_boot == 1, 0.9, 0.1)
    s_same = s_base.copy()
    res1 = motion_probe.bootstrap_paired_ap(
        y_boot, ho_scenes, {"base": s_base, "history": s_same, "tracks": s_good}, n_boot=200, seed=42
    )
    res2 = motion_probe.bootstrap_paired_ap(
        y_boot, ho_scenes, {"base": s_base, "history": s_same, "tracks": s_good}, n_boot=200, seed=42
    )
    assert res1 == res2
    assert res1["history"]["delta_vs_base"]["point"] == pytest.approx(0.0)
    assert res1["history"]["delta_vs_base"]["low"] == pytest.approx(0.0)
    assert res1["history"]["delta_vs_base"]["high"] == pytest.approx(0.0)
    assert res1["tracks"]["delta_vs_base"]["point"] == pytest.approx(0.0)
    assert res1["tracks"]["delta_vs_base"]["boot_valid"] == 200

    s_noisy = np.tile(np.array([0.2, 0.8, 0.4, 0.3]), 20)
    res_noisy = motion_probe.bootstrap_paired_ap(
        y_boot, ho_scenes, {"base": s_noisy, "history": s_noisy, "tracks": s_good}, n_boot=200, seed=42
    )
    delta_t = res_noisy["tracks"]["delta_vs_base"]
    assert delta_t["point"] > 0.3
    assert delta_t["low"] <= delta_t["point"] <= delta_t["high"]
    assert delta_t["low"] > 0.0


def test_cli_prints_json_only(monkeypatch, capsys):
    payload = {"ok": True, "models": {"base": {"ap": 0.5}}}
    monkeypatch.setattr(motion_probe, "run_probe", lambda workers: payload)
    monkeypatch.setattr(sys, "argv", ["motion_probe", "--workers", "2"])
    motion_probe.main()
    captured = capsys.readouterr()
    assert json.loads(captured.out) == payload
    assert captured.err == ""
