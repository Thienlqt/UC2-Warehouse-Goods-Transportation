import json

import pytest

from uc2_learning.rl import neural_exam


def _result(cart_gain=5, p=.5, static_gain=0, **newly):
    return dict(
        groups=dict(carts=dict(n=150, net_gain=cart_gain, p_value=p),
                    static=dict(n=150, net_gain=static_gain, newly_failed=sum(newly.values()))),
        families={k: dict(newly_failed=newly.get(k, 0)) for k in ("open", "box", "aisle", "racks", "bay_narrow")})


def test_selection_needs_cart_gain_and_every_static_protection():
    assert neural_exam.qualifies(_result(1))
    assert neural_exam.qualifies(_result(1, static_gain=-2, aisle=2))
    assert not neural_exam.qualifies(_result(0))
    assert not neural_exam.qualifies(_result(9, static_gain=-3, aisle=3))
    for family in ("open", "box", "racks", "bay_narrow"):
        assert not neural_exam.qualifies(_result(9, **{family: 1}))


def test_ranking_prefers_cart_gain_then_static_gain_then_seed_then_earlier_loop():
    results = {(33, 1): _result(9, static_gain=1), (22, 3): _result(9, static_gain=2), (22, 2): _result(9, static_gain=2),
               (11, 1): _result(20, racks=1), (11, 2): _result(3)}
    assert neural_exam.rank(results) == [(22, 2), (22, 3), (33, 1), (11, 2)]


def test_recheck_gate():
    good = _result(8, .049)
    assert neural_exam.recheck_passes(good, seeds={11, 22})
    assert not neural_exam.recheck_passes(good, seeds={11})
    assert not neural_exam.recheck_passes(_result(7, .049), seeds={11, 22})
    assert not neural_exam.recheck_passes(_result(20, .05), seeds={11, 22})
    assert not neural_exam.recheck_passes(_result(20, .001, bay_narrow=1), seeds={11, 22})


def _setup(monkeypatch, root, selected, recheck):
    suites = []
    for seed in neural_exam.SEEDS:
        folder = root / f"seed-{seed}"
        folder.mkdir(parents=True)
        for loop in (1, 2, 3):
            (folder / f"loop-{loop}.zip").write_text(f"{seed}-{loop}")

    def compare(base, candidate):
        if candidate.name.startswith("select"):
            seed, loop = int(candidate.parent.name[5:]), int(candidate.name[-1])
            path = candidate.parent / f"loop-{loop}.zip"
            return dict(selected.get((seed, loop), _result(-1)), suite="select",
                        baseline_checkpoint_sha256=neural_exam.PARENT_SHA256,
                        candidate_checkpoint_sha256=neural_exam.paired._sha256_file(path))
        return dict(recheck, suite="recheck")

    monkeypatch.setattr(neural_exam.paired, "RUNS_ROOT", root.parent)
    monkeypatch.setattr(neural_exam.paired, "compare_dirs", compare)
    monkeypatch.setattr(neural_exam.paired, "run_suite",
                        lambda suite, path, out, workers, release=False: suites.append((suite, path.name)))
    return suites


def test_no_qualifier_runs_nothing(monkeypatch, tmp_path):
    suites = _setup(monkeypatch, tmp_path / "run", {}, _result())
    verdict = neural_exam.decide(tmp_path / "run", 1, release=True)
    assert suites == [] and verdict["passed"] is False and verdict["locked"] is None


def test_failed_recheck_keeps_final_sealed_and_cannot_be_retried(monkeypatch, tmp_path):
    suites = _setup(monkeypatch, tmp_path / "run", {(11, 2): _result(9), (22, 1): _result(4)}, _result(3))
    verdict = neural_exam.decide(tmp_path / "run", 1, release=True)
    assert verdict["locked"] == [11, 2] and verdict["passed"] is False
    assert suites == [("recheck", neural_exam.PARENT.name), ("recheck", "loop-2.zip")]
    assert json.loads((tmp_path / "run" / "lock.json").read_text())["seed"] == 11
    with pytest.raises(FileExistsError):
        neural_exam.decide(tmp_path / "run", 1, release=True)


def test_passed_recheck_opens_final_once_for_the_locked_model(monkeypatch, tmp_path):
    suites = _setup(monkeypatch, tmp_path / "run", {(11, 2): _result(9), (22, 1): _result(4)}, _result(12, .01))
    monkeypatch.setattr(neural_exam, "passes", lambda result: True)
    assert neural_exam.decide(tmp_path / "run", 1, release=True)["passed"] is True
    assert suites[2:] == [("final", neural_exam.PARENT.name), ("final", "loop-2.zip")]


def test_changed_checkpoint_is_refused(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path / "run", {(11, 2): _result(9)}, _result())
    compare = neural_exam.paired.compare_dirs
    monkeypatch.setattr(neural_exam.paired, "compare_dirs",
                        lambda *a: dict(compare(*a), candidate_checkpoint_sha256="other"))
    with pytest.raises(ValueError, match="checkpoint"):
        neural_exam.decide(tmp_path / "run", 1, release=True)
