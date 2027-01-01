"""Frozen paired evaluation protocol for model selection, confirmation, and blind final."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from uc2_learning.rl import attack

PROTOCOL = "uc2_non_yield_v2"
LEARNING_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = LEARNING_ROOT / "runs"
REGISTRY_PATH = RUNS_ROOT / "adversarial" / "final_non_yield_v2.json"

STATIC_FAMILIES = ("open", "box", "aisle", "bay", "racks")
CART_FAMILIES = ("crossing", "aisle_traffic", "warehouse")
ARMS = ("static", "cart_plain", "cart_attack")
VALID_REASONS = ("goal_reached", "contact", "time_limit")
CASE_KEYS = ("case_id", "arm", "family", "label", "subtype", "attack")
REQUIRED_ROW_FIELDS = frozenset(CASE_KEYS) | {
    "protocol", "suite", "split", "reason", "failed", "checkpoint_sha256", "manifest_fingerprint",
}
FROZEN_FINGERPRINTS = {
    "select": "ee24e2330a3e322b8ef9cf2723ce039f796f74c7f869b14256c13d483e323a5c",
    "confirm": "f42aebc47ab15e833b9186d20604e4e2eea8bb4036b210b9b2c2bc707957553c",
    "recheck": "780c90fb43da00d25676f1523a1bc64264e001ab65ede36a306e2051e59e31c6",
    "final": "434e3d8d25fc7917738285114dbe29b23716f7a41c2e828837e2e4f81ab75c45",
}
FORBIDDEN_BASE_SEEDS = frozenset(range(900, 930)) | {attack.EXAM_SEED, attack.EXAM_SEED + 1}
MAX_DRAW_ATTEMPTS = 200
SIGN_NOTE = (
    "net_gain = baseline_failures - candidate_failures = fixed - newly_failed "
    "(positive means candidate improved; negative means candidate regressed)"
)

SUITES = {
    "select": dict(suite="select", split="validation", seed=51731001, seed_range=(1_100_000_000, 1_199_999_999),
                   static_per_family=30, cart_plain_per_family=25, cart_attack_per_family=25, total=300),
    "confirm": dict(suite="confirm", split="validation", seed=51731002, seed_range=(1_200_000_000, 1_299_999_999),
                    static_per_family=30, cart_plain_per_family=25, cart_attack_per_family=25, total=300),
    "recheck": dict(suite="recheck", split="validation", seed=51731004, seed_range=(1_400_000_000, 1_499_999_999),
                    static_per_family=30, cart_plain_per_family=25, cart_attack_per_family=25, total=300),
    "final": dict(suite="final", split="test", seed=51731003, seed_range=(1_500_000_000, 1_599_999_999),
                  static_per_family=150, cart_plain_per_family=125, cart_attack_per_family=125, total=1500),
}

SLICE_SPECS = (
    ("groups", "all", lambda r: True),
    ("groups", "static", lambda r: r["arm"] == "static"),
    ("groups", "carts", lambda r: r["arm"] in ("cart_plain", "cart_attack")),
    ("groups", "cart_plain", lambda r: r["arm"] == "cart_plain"),
    ("groups", "cart_attack", lambda r: r["arm"] == "cart_attack"),
    *(("families", fam, lambda r, f=fam: r["family"] == f) for fam in STATIC_FAMILIES + CART_FAMILIES),
    *(("families", sub, lambda r, s=sub: r["label"] == s) for sub in ("bay_narrow", "bay_wide")),
)


def get_suite_config(suite_name):
    if suite_name not in SUITES:
        raise ValueError(f"Unknown suite {suite_name!r}; expected one of {tuple(SUITES)}")
    return SUITES[suite_name]


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _manifest_fingerprint(payload):
    body = {k: v for k, v in payload.items() if k != "fingerprint"}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def _case_spec(item):
    return {k: item[k] for k in CASE_KEYS}


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_effective(attack_spec, split):
    neutral = dict(family=attack_spec["family"], seed=attack_spec["seed"], **attack.NEUTRAL)
    return attack.build(attack_spec, split)[2] != attack.build(neutral, split)[2]


def _draw_base_seed(rng, low, high, used_seeds):
    for _ in range(1000):
        seed = int(rng.integers(low, high + 1))
        if seed not in used_seeds and seed not in FORBIDDEN_BASE_SEEDS:
            return seed
    raise RuntimeError(f"Could not draw unique seed in [{low}, {high}]")


def _propose_knobs(rng):
    return {
        knob: int(rng.integers(low, high + 1)) if knob == "carts" else float(rng.uniform(low, high))
        for knob, (low, high) in attack.RANGES.items()
    }


def _draw_case(rng, cfg, family, arm, used_seeds, max_attempts=MAX_DRAW_ATTEMPTS):
    split, (low, high) = cfg["split"], cfg["seed_range"]
    unfair = ineffective = 0
    for _ in range(max_attempts):
        seed = _draw_base_seed(rng, low, high, used_seeds)
        knobs = _propose_knobs(rng) if arm == "cart_attack" else dict(attack.NEUTRAL)
        spec = dict(family=family, seed=seed, **knobs)
        if arm == "cart_attack" and not is_effective(spec, split):
            ineffective += 1
            continue
        record = attack.build(spec, split)
        if not attack.fair(record[2]):
            unfair += 1
            continue
        used_seeds.add(seed)
        subtype = attack.label(family, record[2])
        return dict(
            case_id=f"{cfg['suite']}:{arm}:{family}:{seed}",
            arm=arm, label=subtype, subtype=subtype, attack=spec,
            unfair_draws=unfair, ineffective_draws=ineffective,
        )
    raise RuntimeError(
        f"No accepted {arm} case for {family} in {max_attempts} draws "
        f"(unfair={unfair}, ineffective={ineffective})"
    )


def cases(suite_name):
    cfg = get_suite_config(suite_name)
    rng = np.random.default_rng(cfg["seed"])
    used_seeds, drawn = set(), []
    for family in STATIC_FAMILIES:
        drawn.extend(_draw_case(rng, cfg, family, "static", used_seeds) for _ in range(cfg["static_per_family"]))
    for family in CART_FAMILIES:
        drawn.extend(_draw_case(rng, cfg, family, "cart_plain", used_seeds) for _ in range(cfg["cart_plain_per_family"]))
        drawn.extend(_draw_case(rng, cfg, family, "cart_attack", used_seeds) for _ in range(cfg["cart_attack_per_family"]))
    if len(drawn) != cfg["total"]:
        raise RuntimeError(f"Expected {cfg['total']} cases for {suite_name}, got {len(drawn)}")
    return drawn


def suite_manifest(suite_name, drawn=None):
    cfg = get_suite_config(suite_name)
    drawn = cases(suite_name) if drawn is None else drawn
    specs = [_case_spec(dict(item, family=item["attack"]["family"])) for item in drawn]
    payload = dict(
        protocol=PROTOCOL, suite=suite_name, split=cfg["split"], seed=cfg["seed"],
        yield_to_robot=False, screening="cart-witness-v1",
        seed_range=list(cfg["seed_range"]),
        counts=dict(
            total=cfg["total"],
            static=cfg["static_per_family"] * len(STATIC_FAMILIES),
            carts=(cfg["cart_plain_per_family"] + cfg["cart_attack_per_family"]) * len(CART_FAMILIES),
            static_per_family=cfg["static_per_family"],
            cart_plain_per_family=cfg["cart_plain_per_family"],
            cart_attack_per_family=cfg["cart_attack_per_family"],
        ),
        static_families=list(STATIC_FAMILIES),
        cart_families=list(CART_FAMILIES),
        cases=specs,
    )
    return dict(payload, fingerprint=_manifest_fingerprint(payload))


def drop_counts(drawn):
    rejected = sum(item.get("unfair_draws", 0) for item in drawn)
    unchanged = sum(item.get("ineffective_draws", 0) for item in drawn)
    return dict(kept=len(drawn), no_witness=rejected, unchanged=unchanged,
                proposed=len(drawn) + rejected + unchanged)


def _validate_out_dir(out):
    runs_root, resolved = RUNS_ROOT.resolve(), Path(out).resolve()
    if resolved == runs_root or not resolved.is_relative_to(runs_root):
        raise ValueError(f"Output directory must be strictly inside learning/runs/: {resolved}")
    if resolved.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {resolved}")
    return resolved


def _read_registry(registry_path):
    if not registry_path.exists():
        return {}
    data = json.loads(registry_path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Invalid final registry format in {registry_path}")
    return data


def _update_final_registry(checkpoint_sha, entry, *, reserve):
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_PATH.with_suffix(".lock"), "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            data = _read_registry(REGISTRY_PATH)
            if reserve and checkpoint_sha in data:
                raise ValueError(
                    f"Model {checkpoint_sha} already has a final run recorded at {data[checkpoint_sha].get('out')}"
                )
            data[checkpoint_sha] = entry
            tmp = REGISTRY_PATH.with_suffix(REGISTRY_PATH.suffix + ".tmp")
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
            tmp.replace(REGISTRY_PATH)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _summarize_rows(rows):
    out = {"groups": {}, "families": {}}
    for section, name, pred in SLICE_SPECS:
        group = [r for r in rows if pred(r)]
        if group:
            out[section][name] = attack.summarize([dict(r, label=name) for r in group])[0]
    return out


def _single_summary(rows, name):
    s = attack.summarize([dict(r, label=name) for r in rows])[0]
    return {k: s[k] for k in ("failures", "rate", "low", "high", "contacts", "timeouts")}


def run_suite(suite_name, checkpoint, out, workers=6, *, release=False):
    cfg = get_suite_config(suite_name)
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if suite_name == "final" and not release:
        raise ValueError("Running the final suite requires explicit --release")

    ckpt_path = Path(checkpoint).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt_sha = _sha256_file(ckpt_path)
    out_dir = _validate_out_dir(out)
    if suite_name == "final":
        registry = _read_registry(REGISTRY_PATH)
        if ckpt_sha in registry:
            raise ValueError(
                f"Model {ckpt_sha} already has a final run recorded at {registry[ckpt_sha].get('out')}"
            )

    drawn = cases(suite_name)
    manifest = suite_manifest(suite_name, drawn)
    expected_fp = FROZEN_FINGERPRINTS[suite_name]
    if manifest["fingerprint"] != expected_fp:
        raise ValueError(
            f"Unexpected {suite_name} manifest fingerprint: {manifest['fingerprint']} != frozen {expected_fp}"
        )

    out_dir.mkdir(parents=True, exist_ok=False)
    reg_entry = dict(
        suite=suite_name, split=cfg["split"], checkpoint=str(ckpt_path),
        checkpoint_sha256=ckpt_sha, out=str(out_dir), manifest_fingerprint=manifest["fingerprint"],
    )
    if suite_name == "final":
        _update_final_registry(ckpt_sha, dict(reg_entry, status="started"), reserve=True)

    started = time.monotonic()
    with attack._pool(ckpt_path, workers) as pool:
        raw_rows = attack._run(pool, [(item["attack"], item["unfair_draws"]) for item in drawn], cfg["split"])
    if len(raw_rows) != len(drawn):
        raise RuntimeError(f"Expected {len(drawn)} result rows, got {len(raw_rows)}")

    rows = [
        dict(raw, protocol=PROTOCOL, suite=suite_name, split=cfg["split"],
             case_id=item["case_id"], arm=item["arm"], family=item["attack"]["family"],
             label=item["label"], subtype=item["subtype"], ineffective_draws=item["ineffective_draws"],
             checkpoint_sha256=ckpt_sha, manifest_fingerprint=manifest["fingerprint"])
        for item, raw in zip(drawn, raw_rows)
    ]
    seconds = time.monotonic() - started
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = dict(
        protocol=PROTOCOL, suite=suite_name, split=cfg["split"], seed=cfg["seed"],
        checkpoint=str(ckpt_path), checkpoint_sha256=ckpt_sha,
        manifest_fingerprint=manifest["fingerprint"],
        draws=drop_counts(drawn), episodes=len(rows), failures=sum(r["failed"] for r in rows), seconds=seconds,
        **_summarize_rows(rows),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if suite_name == "final":
        _update_final_registry(ckpt_sha, dict(reg_entry, episodes=len(rows), status="completed"), reserve=False)
    return summary


def exact_mcnemar_p(fixed, newly_failed):
    """Two-sided exact binomial/McNemar p-value using integer arithmetic."""
    if fixed < 0 or newly_failed < 0:
        raise ValueError("Discordant counts must be non-negative")
    m = fixed + newly_failed
    if m == 0:
        return 1.0
    k = min(fixed, newly_failed)
    return min(1.0, (2 * sum(math.comb(m, i) for i in range(k + 1))) / (1 << m))


def _load_manifest(folder, suite, split, manifest_fp):
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing manifest.json in {folder}")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid manifest.json in {folder}")
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError(f"Invalid protocol in {manifest_path}: {manifest.get('protocol')!r}")
    if manifest.get("suite") != suite:
        raise ValueError(f"Manifest suite mismatch in {folder}: {manifest.get('suite')!r} vs {suite!r}")
    if manifest.get("split") != split:
        raise ValueError(f"Manifest split mismatch in {folder}: {manifest.get('split')!r} vs {split!r}")
    if suite not in SUITES or split != SUITES[suite]["split"]:
        raise ValueError(f"Unknown suite/split in {manifest_path}: {suite!r}/{split!r}")
    disk_fp = manifest.get("fingerprint")
    if not isinstance(disk_fp, str) or not disk_fp or disk_fp != manifest_fp:
        raise ValueError(f"Manifest fingerprint mismatch in {folder}: {disk_fp!r} vs {manifest_fp!r}")
    recomputed = _manifest_fingerprint(manifest)
    if recomputed != disk_fp:
        raise ValueError(f"Tampered manifest fingerprint in {folder}: recomputed {recomputed} != stored {disk_fp}")
    frozen = FROZEN_FINGERPRINTS.get(suite)
    if recomputed != frozen:
        raise ValueError(f"Manifest fingerprint in {folder} does not match frozen pin for {suite!r}: {recomputed} != {frozen}")
    entries = manifest.get("cases")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Incomplete manifest.json (missing non-empty 'cases') in {folder}")
    by_id = {}
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict) or not set(CASE_KEYS) <= set(entry):
            raise ValueError(f"Manifest case {idx} in {folder} missing required metadata")
        cid = entry["case_id"]
        if cid in by_id:
            raise ValueError(f"Duplicate case_id {cid!r} in manifest {folder}")
        by_id[cid] = entry
    return by_id


def _load_validated_rows(folder):
    folder = Path(folder)
    rows_path = folder / "rows.jsonl"
    raw_lines = [line for line in rows_path.read_text().splitlines() if line.strip()]
    if not raw_lines:
        raise ValueError(f"No rows found in {rows_path}")
    knob_keys = set(attack.NEUTRAL)
    by_id, seen_family_seed = {}, set()
    suites, splits, fingerprints, checkpoints = set(), set(), set(), set()

    for idx, line in enumerate(raw_lines):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} in {rows_path} is not a JSON object")
        missing = REQUIRED_ROW_FIELDS - set(row)
        if missing:
            raise ValueError(f"Row {idx} in {rows_path} missing required fields: {sorted(missing)}")
        if row["protocol"] != PROTOCOL:
            raise ValueError(f"Row {idx} in {rows_path} has invalid protocol {row['protocol']!r}")
        if row["arm"] not in ARMS:
            raise ValueError(f"Row {idx} in {rows_path} has invalid arm {row['arm']!r}")
        if row["reason"] not in VALID_REASONS:
            raise ValueError(f"Row {idx} in {rows_path} has invalid reason {row['reason']!r}")
        for hash_key in ("checkpoint_sha256", "manifest_fingerprint"):
            if not isinstance(row[hash_key], str) or not row[hash_key]:
                raise ValueError(f"Row {idx} in {rows_path} has missing/invalid {hash_key}")
        atk = row["attack"]
        if (not isinstance(atk, dict) or atk.get("family") != row["family"]
                or not isinstance(atk.get("seed"), int) or isinstance(atk.get("seed"), bool)
                or not knob_keys <= set(atk)):
            raise ValueError(f"Row {idx} in {rows_path} has invalid attack/knob metadata")
        if not isinstance(row["failed"], bool) or row["failed"] != (row["reason"] != "goal_reached"):
            raise ValueError(f"Row {idx} in {rows_path} has inconsistent reason/failed")
        cid = row["case_id"]
        if cid in by_id:
            raise ValueError(f"Duplicate case_id {cid!r} in {rows_path}")
        fam_seed = (row["family"], atk["seed"])
        if fam_seed in seen_family_seed:
            raise ValueError(f"Duplicate family/seed {fam_seed!r} in {rows_path}")
        suites.add(row["suite"])
        splits.add(row["split"])
        fingerprints.add(row["manifest_fingerprint"])
        checkpoints.add(row["checkpoint_sha256"])
        by_id[cid] = row
        seen_family_seed.add(fam_seed)

    for label, values in (("suites", suites), ("splits", splits),
                          ("manifest fingerprints", fingerprints), ("checkpoint hashes", checkpoints)):
        if len(values) != 1:
            raise ValueError(f"Mixed {label} in {rows_path}: {sorted(values)}")

    suite, split = next(iter(suites)), next(iter(splits))
    manifest_fp, checkpoint_sha = next(iter(fingerprints)), next(iter(checkpoints))
    manifest_by_id = _load_manifest(folder, suite, split, manifest_fp)
    if set(by_id) != set(manifest_by_id):
        raise ValueError(
            f"Rows do not match manifest case set in {folder}: "
            f"{len(set(manifest_by_id) - set(by_id))} missing, {len(set(by_id) - set(manifest_by_id))} extra"
        )
    for cid, entry in manifest_by_id.items():
        if _canonical(_case_spec(by_id[cid])) != _canonical(entry):
            raise ValueError(f"Row metadata does not match manifest for case_id {cid!r} in {folder}")

    return dict(suite=suite, split=split, manifest_fingerprint=manifest_fp,
                checkpoint_sha256=checkpoint_sha, rows=by_id)


def _paired_slice(name, pairs):
    base_sum = _single_summary([b for b, _ in pairs], name)
    cand_sum = _single_summary([c for _, c in pairs], name)
    fixed = sum(1 for b, c in pairs if b["failed"] and not c["failed"])
    newly_failed = sum(1 for b, c in pairs if not b["failed"] and c["failed"])
    net_gain = base_sum["failures"] - cand_sum["failures"]
    return dict(
        group=name, n=len(pairs), baseline=base_sum, candidate=cand_sum,
        fixed=fixed, newly_failed=newly_failed, net_gain=net_gain,
        net_gain_rate=net_gain / len(pairs), p_value=exact_mcnemar_p(fixed, newly_failed),
    )


def compare_dirs(base_dir, candidate_dir):
    base, cand = _load_validated_rows(base_dir), _load_validated_rows(candidate_dir)
    for key, desc in (("suite", "suites"), ("split", "splits"), ("manifest_fingerprint", "manifest fingerprint")):
        if base[key] != cand[key]:
            raise ValueError(f"Mismatched {desc}: {base[key]!r} vs {cand[key]!r}")
    if set(base["rows"]) != set(cand["rows"]):
        raise ValueError("Scene set mismatch between baseline and candidate")
    pairs = [(base["rows"][cid], cand["rows"][cid]) for cid in sorted(base["rows"])]

    out = {"groups": {}, "families": {}}
    for section, name, pred in SLICE_SPECS:
        sliced = [(b, c) for b, c in pairs if pred(b)]
        if sliced:
            out[section][name] = _paired_slice(name, sliced)

    return dict(
        protocol=PROTOCOL, suite=base["suite"], split=base["split"],
        manifest_fingerprint=base["manifest_fingerprint"],
        baseline=str(Path(base_dir)), candidate=str(Path(candidate_dir)),
        baseline_checkpoint_sha256=base["checkpoint_sha256"],
        candidate_checkpoint_sha256=cand["checkpoint_sha256"],
        sign=SIGN_NOTE, **out,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="Run a frozen paired suite once per scene")
    run_parser.add_argument("suite", choices=tuple(SUITES))
    run_parser.add_argument("--checkpoint", required=True)
    run_parser.add_argument("--out", type=Path, required=True)
    run_parser.add_argument("--workers", type=int, default=6)
    run_parser.add_argument("--release", action="store_true", help="Required to run the blind final suite")
    cmp_parser = sub.add_parser("compare", help="Compare two paired run directories as JSON")
    cmp_parser.add_argument("base_dir", type=Path)
    cmp_parser.add_argument("candidate_dir", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        print(json.dumps(run_suite(args.suite, args.checkpoint, args.out, workers=args.workers, release=args.release), indent=2))
    else:
        print(json.dumps(compare_dirs(args.base_dir, args.candidate_dir), indent=2))


if __name__ == "__main__":
    main()
