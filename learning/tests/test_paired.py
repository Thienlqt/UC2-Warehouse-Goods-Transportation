import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from uc2_learning.rl import attack as attacker
from uc2_learning.rl import paired
from uc2_learning.rl.mixed import PREDICTIVE_FAMILIES


def _fake_checkpoint(path, content=b"fake-model-bytes"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest()


def _make_row(
    suite="select",
    split="validation",
    arm="static",
    family="open",
    label=None,
    subtype=None,
    seed=1_100_000_001,
    knobs=None,
    reason="goal_reached",
    manifest_fp="fp123",
    checkpoint_sha="sha123",
):
    k = dict(attacker.NEUTRAL, **(knobs or {}))
    lbl = family if label is None else label
    sub = lbl if subtype is None else subtype
    return dict(
        protocol=paired.PROTOCOL,
        suite=suite,
        split=split,
        case_id=f"{suite}:{arm}:{family}:{seed}",
        arm=arm,
        family=family,
        label=lbl,
        subtype=sub,
        attack=dict(family=family, seed=seed, **k),
        reason=reason,
        failed=reason != "goal_reached",
        elapsed_s=1.0,
        minimum_clearance_m=0.5,
        closest_m=0.1,
        unfair_draws=0,
        ineffective_draws=0,
        checkpoint_sha256=checkpoint_sha,
        manifest_fingerprint=manifest_fp,
    )


def _write_rows(folder, rows, manifest=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if manifest is not None:
        (folder / "manifest.json").write_text(json.dumps(manifest))


def _pin_manifest(monkeypatch, rows, *, protocol=paired.PROTOCOL, suite="select", split="validation"):
    manifest = _prod_manifest(rows, protocol=protocol, suite=suite, split=split)
    monkeypatch.setattr(
        paired, "FROZEN_FINGERPRINTS", dict(paired.FROZEN_FINGERPRINTS, **{suite: manifest["fingerprint"]})
    )
    return manifest


def _with_fp(rows, fp):
    return [dict(r, manifest_fingerprint=fp) for r in rows]


def test_suite_configs_are_frozen_and_disjoint():
    assert set(paired.SUITES) == {"select", "confirm", "recheck", "final"}
    assert paired.SUITES["select"]["split"] == "validation"
    assert paired.SUITES["confirm"]["split"] == "validation"
    assert paired.SUITES["recheck"]["split"] == "validation"
    assert paired.SUITES["final"]["split"] == "test"
    assert [paired.SUITES[s]["seed"] for s in ("select", "confirm", "recheck", "final")] == [
        41731001,
        41731002,
        41731004,
        41731003,
    ]
    assert [paired.SUITES[s]["total"] for s in ("select", "confirm", "recheck", "final")] == [
        300,
        300,
        300,
        1500,
    ]
    assert set(paired.STATIC_FAMILIES) == {"open", "box", "aisle", "bay", "racks"}
    assert set(paired.CART_FAMILIES) == {"crossing", "aisle_traffic", "warehouse"}
    assert set(paired.STATIC_FAMILIES) | set(paired.CART_FAMILIES) == set(PREDICTIVE_FAMILIES)
    assert set(paired.STATIC_FAMILIES).isdisjoint(paired.CART_FAMILIES)

    ranges = [paired.SUITES[s]["seed_range"] for s in ("select", "confirm", "recheck", "final")]
    for lo, hi in ranges:
        assert 0 <= lo < hi < 2**31
        assert hi < 900 or lo > 929
        assert not (lo <= attacker.EXAM_SEED <= hi)
        assert not (lo <= attacker.EXAM_SEED + 1 <= hi)
    for i, (lo1, hi1) in enumerate(ranges):
        for lo2, hi2 in ranges[i + 1 :]:
            assert hi1 < lo2 or hi2 < lo1


def test_attack_exam_constants_remain_intact():
    assert attacker.EXAM_SEED == 90210
    assert attacker.EXAM_PER_FAMILY == 40
    assert callable(attacker.exam)


def test_generate_cases_counts_uniqueness_subtypes_and_fingerprint(monkeypatch):
    monkeypatch.setattr(attacker, "fair", lambda layout: True)

    manifests = {}
    all_seeds = {}
    for suite in ("select", "confirm", "recheck", "final"):
        cfg = paired.SUITES[suite]
        drawn = paired.cases(suite)
        assert len(drawn) == cfg["total"]

        seeds = [d["attack"]["seed"] for d in drawn]
        assert len(set(seeds)) == len(seeds)
        lo, hi = cfg["seed_range"]
        assert all(lo <= s <= hi for s in seeds)
        all_seeds[suite] = set(seeds)

        case_ids = [d["case_id"] for d in drawn]
        assert len(set(case_ids)) == len(case_ids)

        static_rows = [d for d in drawn if d["arm"] == "static"]
        plain_rows = [d for d in drawn if d["arm"] == "cart_plain"]
        attack_rows = [d for d in drawn if d["arm"] == "cart_attack"]
        assert len(static_rows) == cfg["total"] // 2
        assert len(plain_rows) == cfg["total"] // 4
        assert len(attack_rows) == cfg["total"] // 4

        for fam in paired.STATIC_FAMILIES:
            fam_rows = [d for d in static_rows if d["attack"]["family"] == fam]
            assert len(fam_rows) == cfg["static_per_family"]
            for d in fam_rows:
                assert all(d["attack"][k] == v for k, v in attacker.NEUTRAL.items())

        bay_labels = {d["subtype"] for d in static_rows if d["attack"]["family"] == "bay"}
        assert bay_labels == {"bay_narrow", "bay_wide"}

        for fam in paired.CART_FAMILIES:
            fp_rows = [d for d in plain_rows if d["attack"]["family"] == fam]
            fa_rows = [d for d in attack_rows if d["attack"]["family"] == fam]
            assert len(fp_rows) == cfg["cart_plain_per_family"]
            assert len(fa_rows) == cfg["cart_attack_per_family"]
            for d in fp_rows:
                assert all(d["attack"][k] == v for k, v in attacker.NEUTRAL.items())
            for d in fa_rows:
                assert paired.is_effective(d["attack"], cfg["split"])

        m1 = paired.suite_manifest(suite, drawn)
        m2 = paired.suite_manifest(suite, paired.cases(suite))
        assert m1["fingerprint"] == m2["fingerprint"]
        assert m1["cases"] == m2["cases"]
        manifests[suite] = m1

    assert all_seeds["select"].isdisjoint(all_seeds["confirm"])
    assert all_seeds["select"].isdisjoint(all_seeds["recheck"])
    assert all_seeds["select"].isdisjoint(all_seeds["final"])
    assert all_seeds["confirm"].isdisjoint(all_seeds["recheck"])
    assert all_seeds["confirm"].isdisjoint(all_seeds["final"])
    assert all_seeds["recheck"].isdisjoint(all_seeds["final"])
    assert len({manifests[s]["fingerprint"] for s in manifests}) == 4


def test_is_effective_rejects_static_and_noop_busy_and_clamped_knobs():
    for fam in paired.STATIC_FAMILIES:
        spec = dict(family=fam, seed=1_100_000_001, speed=1.5, delay=2.0, shift=0.4, size=1.2, carts=3)
        assert not paired.is_effective(spec, "validation")

    busy_seed = next(
        s for s in range(200) if "traffic" in attacker.build(dict(attacker.NEUTRAL, family="warehouse", seed=s), "validation")[2]
    )
    busy_noop = dict(family="warehouse", seed=busy_seed, speed=1.5, delay=2.0, shift=0.4, size=1.2, carts=0)
    assert not paired.is_effective(busy_noop, "validation")

    busy_changed = dict(busy_noop, carts=2)
    assert paired.is_effective(busy_changed, "validation")

    base_busy_carts = attacker.build(dict(attacker.NEUTRAL, family="warehouse", seed=busy_seed), "validation")[2]["traffic"]["carts"]
    if base_busy_carts == 1:
        assert not paired.is_effective(dict(busy_noop, carts=-1), "validation")

    cross_seed = 10
    cross_noop = dict(attacker.NEUTRAL, family="crossing", seed=cross_seed)
    assert not paired.is_effective(cross_noop, "validation")
    assert paired.is_effective(dict(cross_noop, speed=1.3), "validation")


def test_draw_rejects_ineffective_and_unfair_proposals(monkeypatch):
    busy_seed = next(
        s for s in range(200) if "traffic" in attacker.build(dict(attacker.NEUTRAL, family="warehouse", seed=s), "validation")[2]
    )
    calls = {"fair": 0, "knobs": 0}
    knob_seq = iter([
        dict(speed=1.4, delay=1.0, shift=0.3, size=1.1, carts=0),
        dict(speed=1.4, delay=1.0, shift=0.3, size=1.1, carts=2),
        dict(speed=1.4, delay=1.0, shift=0.3, size=1.1, carts=3),
    ])

    def fake_fair(layout):
        calls["fair"] += 1
        return calls["fair"] >= 2

    monkeypatch.setattr(attacker, "fair", fake_fair)
    monkeypatch.setattr(paired, "_draw_base_seed", lambda rng, lo, hi, used: busy_seed)
    monkeypatch.setattr(paired, "_propose_knobs", lambda rng: next(knob_seq))

    used = set()
    item = paired._draw_case(
        np.random.default_rng(0),
        paired.SUITES["select"],
        "warehouse",
        "cart_attack",
        used,
    )
    assert item["ineffective_draws"] == 1
    assert item["unfair_draws"] == 1
    assert item["attack"]["carts"] == 3
    assert busy_seed in used


def test_frozen_fingerprint_pins_and_run_suite_refuses_mismatch(tmp_path, monkeypatch):
    assert paired.FROZEN_FINGERPRINTS == {
        "select": "25a1edc3ad16d25548e2d43fcefdc22ea2f149854c5751952b5341c11d8b142f",
        "confirm": "34e1c42ea8ea4ae70c4ef5c6f8b594f1818653e44fb9947568f3899ecfb01b8b",
        "recheck": "398f32928965d59d35b0051dc365536dd640b96beaf40c80d53a79f14330c274",
        "final": "08574a7540038fa972e63ef34836b2467de0655037af193355dfc98ac356ddde",
    }

    runs_root = tmp_path / "runs"
    registry = runs_root / "adversarial" / "final_registry.json"
    monkeypatch.setattr(paired, "RUNS_ROOT", runs_root)
    monkeypatch.setattr(paired, "REGISTRY_PATH", registry)
    monkeypatch.setattr(attacker, "fair", lambda layout: True)
    # With real fairness accepting all 300 select draws on the first try, the mocked
    # manifest matches the pinned hash; force a mismatched pin to verify rejection.
    monkeypatch.setattr(
        paired,
        "FROZEN_FINGERPRINTS",
        {"select": "0" * 64, "confirm": "0" * 64, "recheck": "0" * 64, "final": "0" * 64},
    )

    pool_called = False

    def fail_pool(*args, **kwargs):
        nonlocal pool_called
        pool_called = True
        raise AssertionError("_pool should not be called when fingerprint mismatches")

    monkeypatch.setattr(attacker, "_pool", fail_pool)
    ckpt, _ = _fake_checkpoint(tmp_path / "model.zip", b"weights")

    out_sel = runs_root / "select-bad-fp"
    with pytest.raises(ValueError, match="fingerprint"):
        paired.run_suite("select", ckpt, out_sel, workers=1)
    assert not out_sel.exists()
    assert not pool_called

    out_fin = runs_root / "final-bad-fp"
    with pytest.raises(ValueError, match="fingerprint"):
        paired.run_suite("final", ckpt, out_fin, workers=1, release=True)
    assert not out_fin.exists()
    assert not registry.exists()
    assert not pool_called


def test_run_writes_exclusive_under_runs_once_per_scene_and_guards_final(tmp_path, monkeypatch):
    runs_root = tmp_path / "runs"
    registry = runs_root / "adversarial" / "final_registry.json"
    monkeypatch.setattr(paired, "RUNS_ROOT", runs_root)
    monkeypatch.setattr(paired, "REGISTRY_PATH", registry)
    monkeypatch.setattr(attacker, "fair", lambda layout: True)
    monkeypatch.setattr(
        paired,
        "FROZEN_FINGERPRINTS",
        {s: paired.suite_manifest(s)["fingerprint"] for s in ("select", "confirm", "recheck", "final")},
    )

    ckpt, ckpt_sha = _fake_checkpoint(tmp_path / "model.zip", b"weights-v1")
    ckpt2, ckpt2_sha = _fake_checkpoint(tmp_path / "model2.zip", b"weights-v2")

    calls = []

    class DummyPool:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_pool(checkpoint, workers):
        calls.append(("pool", str(checkpoint), workers))
        return DummyPool()

    def fake_run(pool, drawn, split):
        calls.append(("run", len(drawn), split))
        return [
            dict(
                attack=a,
                split=split,
                family=a["family"],
                label=attacker.label(a["family"], attacker.build(a, split)[2]),
                reason="goal_reached" if i % 2 == 0 else "contact",
                failed=i % 2 != 0,
                elapsed_s=2.0,
                minimum_clearance_m=0.4 if i % 2 == 0 else 0.0,
                closest_m=0.1,
                unfair_draws=unfair,
            )
            for i, (a, unfair) in enumerate(drawn)
        ]

    monkeypatch.setattr(attacker, "_pool", fake_pool)
    monkeypatch.setattr(attacker, "_run", fake_run)

    # Rejects output outside runs root.
    with pytest.raises(ValueError, match="learning/runs"):
        paired.run_suite("select", ckpt, tmp_path / "outside", workers=2)

    out_select = runs_root / "select-1"
    paired.run_suite("select", ckpt, out_select, workers=2)
    assert calls == [("pool", str(ckpt.resolve()), 2), ("run", 300, "validation")]

    manifest = json.loads((out_select / "manifest.json").read_text())
    rows = [json.loads(line) for line in (out_select / "rows.jsonl").read_text().splitlines()]
    summary = json.loads((out_select / "summary.json").read_text())
    assert len(rows) == 300
    assert summary["episodes"] == 300
    assert summary["manifest_fingerprint"] == manifest["fingerprint"]
    for row in rows:
        assert row["protocol"] == paired.PROTOCOL
        assert row["suite"] == "select"
        assert row["split"] == "validation"
        assert row["arm"] in {"static", "cart_plain", "cart_attack"}
        assert row["checkpoint_sha256"] == ckpt_sha
        assert row["manifest_fingerprint"] == manifest["fingerprint"]
        assert "attack" in row and "reason" in row

    # Never overwrites existing output dir.
    with pytest.raises(FileExistsError):
        paired.run_suite("select", ckpt, out_select, workers=2)

    # Final requires explicit --release.
    with pytest.raises(ValueError, match="release"):
        paired.run_suite("final", ckpt, runs_root / "final-blocked", workers=2, release=False)
    assert not (runs_root / "final-blocked").exists()
    assert not registry.exists()

    # Final succeeds once with release=True and records SHA256.
    out_final = runs_root / "final-1"
    paired.run_suite("final", ckpt, out_final, workers=2, release=True)
    reg = json.loads(registry.read_text())
    assert ckpt_sha in reg
    assert reg[ckpt_sha]["status"] == "completed"
    assert reg[ckpt_sha]["out"] == str(out_final.resolve())

    # Duplicate final for same SHA256 is refused even with a new out dir and copy of file.
    ckpt_copy, copy_sha = _fake_checkpoint(tmp_path / "model_copy.zip", b"weights-v1")
    assert copy_sha == ckpt_sha
    with pytest.raises(ValueError, match="already"):
        paired.run_suite("final", ckpt_copy, runs_root / "final-dup", workers=2, release=True)
    assert not (runs_root / "final-dup").exists()

    # Different model SHA256 is allowed.
    out_final2 = runs_root / "final-2"
    paired.run_suite("final", ckpt2, out_final2, workers=2, release=True)
    reg = json.loads(registry.read_text())
    assert {ckpt_sha, ckpt2_sha} <= set(reg)


@pytest.mark.parametrize(
    "fixed, newly_failed, expected",
    [
        (0, 0, 1.0),
        (5, 5, 1.0),
        (1, 0, 1.0),
        (6, 0, 0.03125),
        (0, 6, 0.03125),
        (8, 2, 0.109375),
    ],
)
def test_exact_mcnemar_p_values(fixed, newly_failed, expected):
    assert paired.exact_mcnemar_p(fixed, newly_failed) == pytest.approx(expected, abs=1e-12)


def test_exact_mcnemar_handles_large_discordant_counts_without_overflow():
    p_equal = paired.exact_mcnemar_p(600, 600)
    assert p_equal == 1.0
    p_shifted = paired.exact_mcnemar_p(650, 550)
    assert 0.0 < p_shifted < 0.01
    p_extreme = paired.exact_mcnemar_p(1200, 0)
    assert 0.0 <= p_extreme < 1e-100


def test_compare_reports_groups_subtypes_wilson_and_handles_reordering(tmp_path, monkeypatch):
    base_rows = [
        _make_row(arm="static", family="bay", label="bay_narrow", seed=1_100_000_001, reason="contact", checkpoint_sha="sha_base"),
        _make_row(arm="static", family="bay", label="bay_wide", seed=1_100_000_002, reason="goal_reached", checkpoint_sha="sha_base"),
        _make_row(arm="static", family="open", seed=1_100_000_003, reason="goal_reached", checkpoint_sha="sha_base"),
        _make_row(arm="cart_plain", family="crossing", seed=1_100_000_004, reason="time_limit", checkpoint_sha="sha_base"),
        _make_row(
            arm="cart_attack",
            family="warehouse",
            seed=1_100_000_005,
            knobs=dict(speed=1.3),
            reason="contact",
            checkpoint_sha="sha_base",
        ),
    ]
    cand_rows = [
        _make_row(arm="static", family="bay", label="bay_narrow", seed=1_100_000_001, reason="goal_reached", checkpoint_sha="sha_cand"),
        _make_row(arm="static", family="bay", label="bay_wide", seed=1_100_000_002, reason="contact", checkpoint_sha="sha_cand"),
        _make_row(arm="static", family="open", seed=1_100_000_003, reason="goal_reached", checkpoint_sha="sha_cand"),
        _make_row(arm="cart_plain", family="crossing", seed=1_100_000_004, reason="goal_reached", checkpoint_sha="sha_cand"),
        _make_row(
            arm="cart_attack",
            family="warehouse",
            seed=1_100_000_005,
            knobs=dict(speed=1.3),
            reason="goal_reached",
            checkpoint_sha="sha_cand",
        ),
    ]
    manifest = _pin_manifest(monkeypatch, base_rows)
    fp = manifest["fingerprint"]
    cand_rows_reordered = list(reversed(_with_fp(cand_rows, fp)))
    _write_rows(tmp_path / "base", _with_fp(base_rows, fp), manifest=manifest)
    _write_rows(tmp_path / "cand", cand_rows_reordered, manifest=manifest)

    res = paired.compare_dirs(tmp_path / "base", tmp_path / "cand")
    assert "baseline_failures - candidate_failures" in res["sign"]
    assert res["baseline_checkpoint_sha256"] == "sha_base"
    assert res["candidate_checkpoint_sha256"] == "sha_cand"
    assert set(res["groups"]) == {"all", "static", "carts", "cart_plain", "cart_attack"}
    assert set(res["families"]) == {"bay", "bay_narrow", "bay_wide", "open", "crossing", "warehouse"}

    all_g = res["groups"]["all"]
    assert all_g["n"] == 5
    assert all_g["baseline"]["failures"] == 3
    assert all_g["baseline"]["contacts"] == 2
    assert all_g["baseline"]["timeouts"] == 1
    assert all_g["baseline"]["rate"] == pytest.approx(0.6)
    assert 0.0 <= all_g["baseline"]["low"] < all_g["baseline"]["rate"] < all_g["baseline"]["high"] <= 1.0
    assert all_g["candidate"]["failures"] == 1
    assert all_g["candidate"]["contacts"] == 1
    assert all_g["candidate"]["timeouts"] == 0
    assert all_g["fixed"] == 3
    assert all_g["newly_failed"] == 1
    assert all_g["net_gain"] == 2
    assert all_g["p_value"] == pytest.approx(paired.exact_mcnemar_p(3, 1))

    assert res["groups"]["static"]["net_gain"] == 0
    assert res["groups"]["static"]["p_value"] == 1.0
    assert res["groups"]["carts"]["net_gain"] == 2
    assert res["groups"]["cart_plain"]["net_gain"] == 1
    assert res["groups"]["cart_attack"]["net_gain"] == 1
    assert res["families"]["bay_narrow"]["fixed"] == 1
    assert res["families"]["bay_wide"]["newly_failed"] == 1


def test_compare_rejects_missing_duplicate_mismatched_and_mixed_suites(tmp_path, monkeypatch):
    r1 = _make_row(seed=1_100_000_001)
    r2 = _make_row(seed=1_100_000_002)
    mf = _pin_manifest(monkeypatch, [r1, r2])
    fp = mf["fingerprint"]
    r1, r2 = _with_fp([r1, r2], fp)

    # Missing scene.
    _write_rows(tmp_path / "b_miss", [r1, r2], mf)
    _write_rows(tmp_path / "c_miss", [r1], mf)
    with pytest.raises(ValueError, match="(?i)manifest|mismatch|missing"):
        paired.compare_dirs(tmp_path / "b_miss", tmp_path / "c_miss")

    # Duplicate scene.
    _write_rows(tmp_path / "b_dup", [r1, r1], mf)
    _write_rows(tmp_path / "c_dup", [r1, r2], mf)
    with pytest.raises(ValueError, match="(?i)duplicate"):
        paired.compare_dirs(tmp_path / "b_dup", tmp_path / "c_dup")

    # Mismatched knobs with same case_id.
    mf1 = _pin_manifest(monkeypatch, [r1])
    r1_m = dict(r1, manifest_fingerprint=mf1["fingerprint"])
    r1_knob = _make_row(seed=1_100_000_001, knobs=dict(speed=1.4), manifest_fp=mf1["fingerprint"])
    _write_rows(tmp_path / "b_knob", [r1_m], mf1)
    _write_rows(tmp_path / "c_knob", [r1_knob], mf1)
    with pytest.raises(ValueError, match="(?i)manifest|metadata|knob"):
        paired.compare_dirs(tmp_path / "b_knob", tmp_path / "c_knob")

    # Mixed suites inside one dir.
    r_confirm = _make_row(suite="confirm", seed=1_200_000_001, manifest_fp=mf["fingerprint"])
    _write_rows(tmp_path / "b_mix", [r1, r_confirm], mf)
    _write_rows(tmp_path / "c_mix", [r1, r_confirm], mf)
    with pytest.raises(ValueError, match="(?i)mixed"):
        paired.compare_dirs(tmp_path / "b_mix", tmp_path / "c_mix")

    # Mismatched suites between dirs.
    mf_confirm = _pin_manifest(monkeypatch, [r_confirm], suite="confirm", split="validation")
    r_conf_m = dict(r_confirm, manifest_fingerprint=mf_confirm["fingerprint"])
    _write_rows(tmp_path / "b_suite", [r1_m], mf1)
    _write_rows(tmp_path / "c_suite", [r_conf_m], mf_confirm)
    with pytest.raises(ValueError, match="(?i)suite"):
        paired.compare_dirs(tmp_path / "b_suite", tmp_path / "c_suite")

    # Mismatched manifest fingerprint.
    mf_other = _prod_manifest([r1_m, r2])
    _write_rows(tmp_path / "b_fp", [r1_m], mf1)
    _write_rows(tmp_path / "c_fp", [dict(r1_m, manifest_fingerprint=mf_other["fingerprint"])], mf_other)
    with pytest.raises(ValueError, match="(?i)fingerprint"):
        paired.compare_dirs(tmp_path / "b_fp", tmp_path / "c_fp")


def _prod_manifest(rows, *, protocol=paired.PROTOCOL, suite="select", split="validation"):
    payload = dict(
        protocol=protocol,
        suite=suite,
        split=split,
        cases=[
            dict(
                case_id=r["case_id"],
                arm=r["arm"],
                family=r["family"],
                label=r["label"],
                subtype=r["subtype"],
                attack=r["attack"],
            )
            for r in rows
        ],
    )
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    fp = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return dict(payload, fingerprint=fp)


def test_compare_verifies_production_manifest_completeness_and_fingerprint(tmp_path, monkeypatch):
    r1 = _make_row(seed=1_100_000_001, reason="contact", checkpoint_sha="base_sha")
    r2 = _make_row(seed=1_100_000_002, reason="goal_reached", checkpoint_sha="base_sha")
    c1 = _make_row(seed=1_100_000_001, reason="goal_reached", checkpoint_sha="cand_sha")
    c2 = _make_row(seed=1_100_000_002, reason="goal_reached", checkpoint_sha="cand_sha")
    manifest = _prod_manifest([r1, r2])
    fp = manifest["fingerprint"]
    for row in (r1, r2, c1, c2):
        row["manifest_fingerprint"] = fp

    monkeypatch.setattr(paired, "FROZEN_FINGERPRINTS", dict(paired.FROZEN_FINGERPRINTS, select=fp))

    def write_pair(name, b_rows, c_rows, mf):
        bd, cd = tmp_path / f"{name}_b", tmp_path / f"{name}_c"
        bd.mkdir(parents=True, exist_ok=True)
        cd.mkdir(parents=True, exist_ok=True)
        (bd / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in b_rows))
        (cd / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in c_rows))
        (bd / "manifest.json").write_text(json.dumps(mf))
        (cd / "manifest.json").write_text(json.dumps(mf))
        return bd, cd

    # Valid production manifest passes and includes both checkpoint SHAs.
    res = paired.compare_dirs(*write_pair("ok", [r1, r2], [c1, c2], manifest))
    assert res["baseline_checkpoint_sha256"] == "base_sha"
    assert res["candidate_checkpoint_sha256"] == "cand_sha"
    assert res["groups"]["all"]["net_gain"] == 1

    # Missing row in BOTH dirs relative to manifest must fail.
    with pytest.raises(ValueError, match="(?i)manifest"):
        paired.compare_dirs(*write_pair("both_miss", [r1], [c1], manifest))

    # Metadata/knob tampered in BOTH dirs relative to manifest must fail.
    bad_r1 = dict(r1, attack=dict(r1["attack"], speed=1.4))
    bad_c1 = dict(c1, attack=dict(c1["attack"], speed=1.4))
    with pytest.raises(ValueError, match="(?i)manifest"):
        paired.compare_dirs(*write_pair("both_knob", [bad_r1, r2], [bad_c1, c2], manifest))

    # Tampered manifest fingerprint (recomputed != stored) must fail.
    bad_mf = dict(manifest, fingerprint="0" * 64)
    r_bad_fp = [dict(r, manifest_fingerprint="0" * 64) for r in (r1, r2)]
    c_bad_fp = [dict(r, manifest_fingerprint="0" * 64) for r in (c1, c2)]
    with pytest.raises(ValueError, match="(?i)fingerprint"):
        paired.compare_dirs(*write_pair("tampered_fp", r_bad_fp, c_bad_fp, bad_mf))

    # Consistent but unfrozen manifest fingerprint must fail against pin.
    monkeypatch.setattr(paired, "FROZEN_FINGERPRINTS", dict(paired.FROZEN_FINGERPRINTS, select="f" * 64))
    with pytest.raises(ValueError, match="(?i)frozen|fingerprint"):
        paired.compare_dirs(*write_pair("unfrozen", [r1, r2], [c1, c2], manifest))

    # Wrong protocol inside manifest must fail.
    bad_proto_mf = _prod_manifest([r1, r2], protocol="wrong_proto")
    r_bp = [dict(r, manifest_fingerprint=bad_proto_mf["fingerprint"]) for r in (r1, r2)]
    c_bp = [dict(r, manifest_fingerprint=bad_proto_mf["fingerprint"]) for r in (c1, c2)]
    monkeypatch.setattr(
        paired, "FROZEN_FINGERPRINTS", dict(paired.FROZEN_FINGERPRINTS, select=bad_proto_mf["fingerprint"])
    )
    with pytest.raises(ValueError, match="(?i)protocol"):
        paired.compare_dirs(*write_pair("bad_proto", r_bp, c_bp, bad_proto_mf))


def test_compare_refuses_missing_or_incomplete_manifests_even_if_both_match(tmp_path, monkeypatch):
    r1 = _make_row(seed=1_100_000_001, reason="contact", checkpoint_sha="base_sha")
    r2 = _make_row(seed=1_100_000_002, reason="goal_reached", checkpoint_sha="base_sha")
    c1 = _make_row(seed=1_100_000_001, reason="goal_reached", checkpoint_sha="cand_sha")
    c2 = _make_row(seed=1_100_000_002, reason="goal_reached", checkpoint_sha="cand_sha")
    manifest = _pin_manifest(monkeypatch, [r1, r2])
    fp = manifest["fingerprint"]
    r1, r2, c1, c2 = _with_fp([r1, r2, c1, c2], fp)

    # Both manifest.json deleted with full rows.
    _write_rows(tmp_path / "no_mf_b", [r1, r2], manifest=None)
    _write_rows(tmp_path / "no_mf_c", [c1, c2], manifest=None)
    with pytest.raises(ValueError, match="(?i)manifest"):
        paired.compare_dirs(tmp_path / "no_mf_b", tmp_path / "no_mf_c")

    # Both manifest.json deleted AND one row truncated from both dirs.
    _write_rows(tmp_path / "trunc_b", [r1], manifest=None)
    _write_rows(tmp_path / "trunc_c", [c1], manifest=None)
    with pytest.raises(ValueError, match="(?i)manifest"):
        paired.compare_dirs(tmp_path / "trunc_b", tmp_path / "trunc_c")

    # Incomplete manifest (no "cases") in both dirs.
    stub_mf = dict(protocol=paired.PROTOCOL, suite="select", split="validation", fingerprint=fp)
    _write_rows(tmp_path / "stub_b", [r1], manifest=stub_mf)
    _write_rows(tmp_path / "stub_c", [c1], manifest=stub_mf)
    with pytest.raises(ValueError, match="(?i)cases|manifest"):
        paired.compare_dirs(tmp_path / "stub_b", tmp_path / "stub_c")

    # Label, subtype, split, and knob type mismatches vs manifest in both dirs.
    for field, bad_val in (
        ("label", "bay_wide"),
        ("subtype", "bay_narrow"),
        ("split", "test"),
    ):
        bd, cd = tmp_path / f"bad_{field}_b", tmp_path / f"bad_{field}_c"
        _write_rows(bd, [dict(r1, **{field: bad_val}), r2], manifest=manifest)
        _write_rows(cd, [dict(c1, **{field: bad_val}), c2], manifest=manifest)
        with pytest.raises(ValueError, match="(?i)manifest|split|metadata"):
            paired.compare_dirs(bd, cd)

    bad_type_r1 = dict(r1, attack=dict(r1["attack"], carts=0.0))
    bad_type_c1 = dict(c1, attack=dict(c1["attack"], carts=0.0))
    _write_rows(tmp_path / "bad_type_b", [bad_type_r1, r2], manifest=manifest)
    _write_rows(tmp_path / "bad_type_c", [bad_type_c1, c2], manifest=manifest)
    with pytest.raises(ValueError, match="(?i)manifest|metadata"):
        paired.compare_dirs(tmp_path / "bad_type_b", tmp_path / "bad_type_c")


def test_compare_rejects_protocol_checkpoint_reason_and_missing_fields(tmp_path, monkeypatch):
    r1 = _make_row(seed=1_100_000_001, checkpoint_sha="sha_a")
    r2 = _make_row(seed=1_100_000_002, checkpoint_sha="sha_a")
    c1 = _make_row(seed=1_100_000_001, checkpoint_sha="sha_b")
    c2 = _make_row(seed=1_100_000_002, checkpoint_sha="sha_b")
    mf = _pin_manifest(monkeypatch, [r1, r2])
    fp = mf["fingerprint"]
    r1, r2, c1, c2 = _with_fp([r1, r2, c1, c2], fp)

    # Wrong / inconsistent protocol.
    _write_rows(tmp_path / "b_proto", [dict(r1, protocol="bad_v0"), r2], mf)
    _write_rows(tmp_path / "c_proto", [c1, c2], mf)
    with pytest.raises(ValueError, match="(?i)protocol"):
        paired.compare_dirs(tmp_path / "b_proto", tmp_path / "c_proto")

    # Mixed checkpoint hashes in one dir.
    _write_rows(tmp_path / "b_sha_mix", [r1, dict(r2, checkpoint_sha256="sha_other")], mf)
    _write_rows(tmp_path / "c_sha_mix", [c1, c2], mf)
    with pytest.raises(ValueError, match="(?i)checkpoint"):
        paired.compare_dirs(tmp_path / "b_sha_mix", tmp_path / "c_sha_mix")

    # Missing checkpoint hash.
    r1_no_sha = dict(r1)
    del r1_no_sha["checkpoint_sha256"]
    _write_rows(tmp_path / "b_no_sha", [r1_no_sha, r2], mf)
    _write_rows(tmp_path / "c_no_sha", [c1, c2], mf)
    with pytest.raises(ValueError, match="(?i)checkpoint|missing"):
        paired.compare_dirs(tmp_path / "b_no_sha", tmp_path / "c_no_sha")

    # Missing manifest fingerprint.
    r1_no_fp = dict(r1)
    del r1_no_fp["manifest_fingerprint"]
    _write_rows(tmp_path / "b_no_fp", [r1_no_fp, r2], mf)
    _write_rows(tmp_path / "c_no_fp", [c1, c2], mf)
    with pytest.raises(ValueError, match="(?i)fingerprint|missing"):
        paired.compare_dirs(tmp_path / "b_no_fp", tmp_path / "c_no_fp")

    # Invalid reason.
    _write_rows(tmp_path / "b_reason", [dict(r1, reason="bogus_reason", failed=True), r2], mf)
    _write_rows(tmp_path / "c_reason", [c1, c2], mf)
    with pytest.raises(ValueError, match="(?i)reason"):
        paired.compare_dirs(tmp_path / "b_reason", tmp_path / "c_reason")


def test_cli_compare_and_final_release_flag(tmp_path):
    manifest = paired.suite_manifest("select")
    assert manifest["fingerprint"] == paired.FROZEN_FINGERPRINTS["select"]
    fp = manifest["fingerprint"]

    def synthetic_rows(ckpt_sha, fail_every):
        rows = []
        for idx, spec in enumerate(manifest["cases"]):
            reason = "contact" if idx % fail_every == 0 else "goal_reached"
            rows.append(
                dict(
                    spec,
                    protocol=paired.PROTOCOL,
                    suite="select",
                    split="validation",
                    reason=reason,
                    failed=reason != "goal_reached",
                    checkpoint_sha256=ckpt_sha,
                    manifest_fingerprint=fp,
                )
            )
        return rows

    _write_rows(tmp_path / "b", synthetic_rows("sha_base_cli", 3), manifest)
    _write_rows(tmp_path / "c", synthetic_rows("sha_cand_cli", 6), manifest)
    ckpt, _ = _fake_checkpoint(tmp_path / "m.zip")

    proc = subprocess.run(
        [sys.executable, "-m", "uc2_learning.rl.paired", "compare", str(tmp_path / "b"), str(tmp_path / "c")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["manifest_fingerprint"] == paired.FROZEN_FINGERPRINTS["select"]
    assert data["baseline_checkpoint_sha256"] == "sha_base_cli"
    assert data["candidate_checkpoint_sha256"] == "sha_cand_cli"
    assert data["groups"]["all"]["n"] == 300
    assert data["groups"]["all"]["net_gain"] == 50
    assert data["groups"]["all"]["p_value"] == 2 / 2**50

    # Deleting both manifests must make CLI compare fail.
    (tmp_path / "b" / "manifest.json").unlink()
    (tmp_path / "c" / "manifest.json").unlink()
    missing_proc = subprocess.run(
        [sys.executable, "-m", "uc2_learning.rl.paired", "compare", str(tmp_path / "b"), str(tmp_path / "c")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_proc.returncode != 0
    assert "manifest" in (missing_proc.stderr + missing_proc.stdout).lower()

    blocked = subprocess.run(
        [
            sys.executable,
            "-m",
            "uc2_learning.rl.paired",
            "run",
            "final",
            "--checkpoint",
            str(ckpt),
            "--out",
            str(paired.RUNS_ROOT / "adversarial" / "tmp" / "should-not-exist"),
            "--workers",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked.returncode != 0
    assert "release" in (blocked.stderr + blocked.stdout).lower()
    assert not (paired.RUNS_ROOT / "adversarial" / "tmp" / "should-not-exist").exists()
