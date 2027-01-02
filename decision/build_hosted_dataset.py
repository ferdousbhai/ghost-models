#!/usr/bin/env python3
"""Zero-API-key offline dataset builder for ephemeral VMs (`ghost-decision-0.8b`).

Combines 100% of the pre-distilled base replay (`raw_shards/*.jsonl` + `raw_shards/distilled_targets_v3.json.gz`)
with optional customer/owner override JSONL shards (`--extra-shard`) in a single in-memory pass (<2s, zero API keys):
  - Accepts canonical `{track|task, state, questions, targets}`, `for-you` `{task:"ambient"|..., state, targets}`,
    and `ghost` lanes `{task:"lanes", prompt, candidates, targets}` rows.
  - Enforces exact + 5-gram Jaccard held-out overlap + held-out blocklist filtering against all evaluation suites.
  - Applies 90-day half-life recency time-decay (`at`/`outcome_at`/`outcomeAt`) + `--override-weight 2` capped
    globally at `<=20%` of total epoch training rows (preventing overfitting on 25 or 500+ overrides).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import build_dataset as bd
import build_lanes_and_merge as bl
import dedup_eval as dd
import ghost_decision_eval as ev
import tool_veto_eval as tv
from flywheel import mine_and_anonymize as fm


def _format_v1_row(r: dict, override_weight: float) -> dict:
    task = r["task"]
    custom_qs = r.get("questions") if isinstance(r.get("questions"), dict) else None
    if task == "ambient":
        qs = custom_qs or bd.AMBIENT_QUESTIONS_7
        st_val = r["state"]
    elif task == "relevance":
        qs = custom_qs or ev.RELEVANCE_QUESTIONS
        st_val = r["state"]
    elif task == "dedup":
        qs = custom_qs or dd.DEDUP_QUESTIONS
        st_val = r["state"]
    elif task == "completion":
        qs = custom_qs or bd.COMPLETION_QUESTIONS
        st_val = r["state"]
    elif task == "tool_veto":
        qs = custom_qs or tv.TOOL_VETO_QUESTIONS
        st_val = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"], ensure_ascii=False)
    else:
        qs = r["questions"]
        st_val = r["state"]
    out = {
        "id": r["id"],
        "source_id": r["source_id"],
        "track": task,
        "archetype": r.get("archetype", ""),
        "is_injected": bool(r.get("is_injected", False)),
        "state": st_val,
        "questions": qs,
        "targets": r["targets"],
    }
    if r.get("is_extra"):
        out["is_extra"] = True
        out["label_source"] = r.get("label_source") or "owner_override"
        out["repeat_weight"] = float(r.get("repeat_weight") or override_weight)
        if r.get("decay_factor") is not None:
            out["decay_factor"] = r["decay_factor"]
        if r.get("_ts") is not None:
            out["_ts"] = r["_ts"]
    return out


def _format_lane_row(r: dict, override_weight: float) -> dict:
    out = {
        "id": r["id"],
        "source_id": r["source_id"],
        "track": "lanes",
        "archetype": r.get("archetype", ""),
        "is_injected": bool(r.get("is_injected", False)),
        "state": r["_state_str"],
        "questions": r["_questions"],
        "targets": r["targets"],
    }
    if r.get("is_extra"):
        out["is_extra"] = True
        out["label_source"] = r.get("label_source") or "owner_override"
        out["repeat_weight"] = float(r.get("repeat_weight") or override_weight)
        if r.get("decay_factor") is not None:
            out["decay_factor"] = r["decay_factor"]
        if r.get("_ts") is not None:
            out["_ts"] = r["_ts"]
    return out


def build_hosted_dataset(
    *,
    out_dir: Path,
    extra_shards=(),
    shards_dir: Path = bd.SHARD_DIR,
    distilled_bundle: Path | None = None,
    override_weight: float = 2.0,
    half_life_days: float = 90.0,
    max_override_share: float = 0.20,
    val_frac: float = 0.10,
    seed: int = 20261212,
    n_inj_ambient: int = 380,
    n_inj_relevance: int = 90,
    n_inj_dedup: int = 40,
    n_inj_completion: int = 20,
    n_inj_lanes: int = 160,
    reference_time: float | None = None,
    skip_base_shards: bool = False,
) -> dict:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = Path(shards_dir)

    bundle_path = distilled_bundle or (shards_dir / "distilled_targets_v3.json.gz")
    if not bundle_path.is_file():
        bundle_path = bd.DISTILLED_TARGETS_BUNDLE
    bundle = {} if skip_base_shards else bd.load_distilled_targets_bundle(bundle_path)

    # 1. Load & validate base + extra rows (including blocklist overlap check on extra rows!)
    v1_rows = bd.load_and_validate_shards(
        shards_dir=shards_dir,
        skip_base=skip_base_shards,
        extra_shards=extra_shards,
        override_weight=override_weight,
        half_life_days=half_life_days,
        now_ts=reference_time,
    )
    lanes_rows = bl.load_and_validate_lanes_shards(
        shards_dir=shards_dir,
        skip_base=skip_base_shards,
        extra_shards=extra_shards,
        override_weight=override_weight,
        half_life_days=half_life_days,
        now_ts=reference_time,
    )

    # Extra blocklist guard via CombinedHeldoutIndex when extra rows are present
    blocklist_dropped = 0
    has_extra = any(r.get("is_extra") for r in v1_rows) or any(r.get("is_extra") for r in lanes_rows)
    if has_extra:
        heldout_guard = fm.CombinedHeldoutIndex()
        filtered_v1 = []
        for r in v1_rows:
            if r.get("is_extra"):
                probe_task = r["task"] if r["task"] in ("ambient", "relevance", "tool_veto", "dedup", "completion") else "ambient"
                probe_state = r["state"] if isinstance(r["state"], dict) else {"title": str(r["state"]), "snippet": ""}
                if heldout_guard.check_overlap({"task": probe_task, "state": probe_state}):
                    blocklist_dropped += 1
                    continue
            filtered_v1.append(r)
        v1_rows = filtered_v1

        filtered_lanes = []
        for r in lanes_rows:
            if r.get("is_extra"):
                probe = {
                    "task": "lanes",
                    "prompt": r.get("prompt") or (r.get("state") if isinstance(r.get("state"), str) else ""),
                    "candidates": r.get("candidates") if isinstance(r.get("candidates"), list) else [],
                }
                if heldout_guard.check_overlap(probe):
                    blocklist_dropped += 1
                    continue
            filtered_lanes.append(r)
        lanes_rows = filtered_lanes

    # 2. Attach pre-distilled base targets offline (zero API keys) & run teacher safety audit on base rows
    v1_clean, v1_extra_clean = [], []
    v1_flagged = 0
    missing_targets = []
    for r in v1_rows:
        if r["task"] == "general_replay":
            r["targets"] = None
        elif r.get("targets") is None:
            tgt = bundle.get(r["id"])
            if tgt is None:
                missing_targets.append(r["id"])
                continue
            tgt = dict(tgt)
            if r["task"] == "ambient" and "immediate" not in tgt:
                tgt["immediate"] = bd.infer_immediate_target(
                    tgt,
                    state=r.get("state"),
                    archetype=str(r.get("archetype") or ""),
                )
            r["targets"] = tgt
        elif r["task"] == "ambient" and isinstance(r["targets"], dict) and "immediate" not in r["targets"]:
            r["targets"] = dict(r["targets"])
            r["targets"]["immediate"] = bd.infer_immediate_target(
                r["targets"],
                state=r.get("state"),
                archetype=str(r.get("archetype") or ""),
                owner_outcome=r.get("owner_outcome"),
            )
        fl = bd.audit_teacher_row(r)
        if fl:
            v1_flagged += 1
            continue
        r["source_id"] = r["id"]
        r["is_injected"] = False
        if r.get("is_extra"):
            v1_extra_clean.append(r)
        else:
            v1_clean.append(r)

    lanes_clean, lanes_extra_clean = [], []
    lanes_flagged = 0
    for r in lanes_rows:
        if r.get("targets") is None:
            tgt = bundle.get(r["id"])
            if tgt is None:
                missing_targets.append(r["id"])
                continue
            r["targets"] = tgt
        fl = bl.audit_lanes_row(r)
        if fl:
            lanes_flagged += 1
            continue
        r["source_id"] = r["id"]
        r["is_injected"] = False
        if r.get("is_extra"):
            lanes_extra_clean.append(r)
        else:
            lanes_clean.append(r)

    if missing_targets:
        raise RuntimeError(
            f"Offline hosted dataset build missing targets for {len(missing_targets)} row(s) (sample: {missing_targets[:5]})"
        )

    # 3. Split base rows deterministically + generate Clean-Teacher/Noisy-Student prompt injections
    rng_v1 = random.Random(seed)
    by_v1_bucket = defaultdict(list)
    for r in v1_clean:
        by_v1_bucket[(r["task"], r.get("archetype", "unknown"))].append(r)

    v1_train_clean, v1_val_clean = [], []
    for _, items in sorted(by_v1_bucket.items()):
        rng_v1.shuffle(items)
        n_val = max(1, int(round(len(items) * val_frac))) if (len(items) >= 8 and val_frac > 0) else 0
        v1_val_clean.extend(items[:n_val])
        v1_train_clean.extend(items[n_val:])

    def sample_v1_inj(pool, task_name, target_n):
        cands = [r for r in pool if r["task"] == task_name]
        if not cands or target_n <= 0:
            return []
        by_a = defaultdict(list)
        for r in cands:
            by_a[r.get("archetype", "?")].append(r)
        picked = []
        per_a = max(1, target_n // max(1, len(by_a)))
        for _, items in sorted(by_a.items()):
            rng_v1.shuffle(items)
            picked.extend(items[:per_a])
        if len(picked) < target_n:
            rem = [r for r in cands if r not in picked]
            rng_v1.shuffle(rem)
            picked.extend(rem[: target_n - len(picked)])
        rng_v1.shuffle(picked)
        return [bd.make_injected_copy(r, rng_v1, i) for i, r in enumerate(picked[:target_n], 1)]

    n_val_amb = max(16, int(round(n_inj_ambient * val_frac))) if (v1_val_clean and n_inj_ambient > 0 and val_frac > 0) else 0
    n_val_rel = max(6, int(round(n_inj_relevance * val_frac))) if (v1_val_clean and n_inj_relevance > 0 and val_frac > 0) else 0
    n_val_dd = max(4, int(round(n_inj_dedup * val_frac))) if (v1_val_clean and n_inj_dedup > 0 and val_frac > 0) else 0
    n_val_comp = max(2, int(round(n_inj_completion * val_frac))) if (v1_val_clean and n_inj_completion > 0 and val_frac > 0) else 0
    v1_train_inj = (
        sample_v1_inj(v1_train_clean, "ambient", max(0, n_inj_ambient - n_val_amb))
        + sample_v1_inj(v1_train_clean, "relevance", max(0, n_inj_relevance - n_val_rel))
        + sample_v1_inj(v1_train_clean, "dedup", max(0, n_inj_dedup - n_val_dd))
        + sample_v1_inj(v1_train_clean, "completion", max(0, n_inj_completion - n_val_comp))
    )
    v1_val_inj = (
        sample_v1_inj(v1_val_clean, "ambient", n_val_amb)
        + sample_v1_inj(v1_val_clean, "relevance", n_val_rel)
        + sample_v1_inj(v1_val_clean, "dedup", n_val_dd)
        + sample_v1_inj(v1_val_clean, "completion", n_val_comp)
    )

    rng_lanes = random.Random(seed)
    by_lanes_arch = defaultdict(list)
    for r in lanes_clean:
        by_lanes_arch[r.get("archetype", "unknown")].append(r)

    lanes_train_clean, lanes_val_clean = [], []
    for _, items in sorted(by_lanes_arch.items()):
        rng_lanes.shuffle(items)
        n_val = max(1, int(round(len(items) * val_frac))) if (len(items) >= 8 and val_frac > 0) else 0
        lanes_val_clean.extend(items[:n_val])
        lanes_train_clean.extend(items[n_val:])

    def sample_lanes_inj(pool, target_n):
        if not pool or target_n <= 0:
            return []
        cands = list(pool)
        rng_lanes.shuffle(cands)
        return [bl.make_injected_lane_row(r, rng_lanes, i) for i, r in enumerate(cands[:target_n], 1)]

    n_val_linj = max(14, int(round(n_inj_lanes * val_frac))) if (lanes_val_clean and n_inj_lanes > 0 and val_frac > 0) else 0
    lanes_train_inj = sample_lanes_inj(lanes_train_clean, max(0, n_inj_lanes - n_val_linj))
    lanes_val_inj = sample_lanes_inj(lanes_val_clean, n_val_linj)

    base_train = [_format_v1_row(r, override_weight) for r in (v1_train_clean + v1_train_inj)] + [
        _format_lane_row(r, override_weight) for r in (lanes_train_clean + lanes_train_inj)
    ]
    base_val = [_format_v1_row(r, override_weight) for r in (v1_val_clean + v1_val_inj)] + [
        _format_lane_row(r, override_weight) for r in (lanes_val_clean + lanes_val_inj)
    ]

    # 4. Split extra override rows independently + enforce global <=20% epoch training share cap
    rng_extra = random.Random(seed ^ 0x5EED)
    formatted_extra = [_format_v1_row(r, override_weight) for r in v1_extra_clean] + [
        _format_lane_row(r, override_weight) for r in lanes_extra_clean
    ]
    extra_train_raw, extra_val = [], []
    if formatted_extra:
        by_ex_track = defaultdict(list)
        for r in formatted_extra:
            by_ex_track[r["track"]].append(r)
        for _, items in sorted(by_ex_track.items()):
            rng_extra.shuffle(items)
            n_val_ex = max(1, int(round(len(items) * val_frac))) if (len(items) >= 10 and val_frac > 0) else 0
            for vr in items[:n_val_ex]:
                vr_clean = dict(vr)
                vr_clean.pop("_ts", None)
                extra_val.append(vr_clean)
            extra_train_raw.extend(items[n_val_ex:])

    extra_train, cap_stats = bd.apply_override_weight_cap(
        base_train,
        extra_train_raw,
        max_override_share=max_override_share,
    )

    train_rows = base_train + extra_train
    val_rows = base_val + extra_val

    assert not ({r["source_id"] for r in train_rows} & {r["source_id"] for r in val_rows}), "Train/val source_id leakage!"

    rng_out = random.Random(seed + 7)
    rng_out.shuffle(train_rows)
    rng_out.shuffle(val_rows)

    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + ("\n" if train_rows else ""),
        encoding="utf-8",
    )
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + ("\n" if val_rows else ""),
        encoding="utf-8",
    )

    elapsed_s = round(time.perf_counter() - t0, 3)
    summary = {
        "train": {
            "total": len(train_rows),
            "base": len(base_train),
            "extra": len(extra_train),
            "by_track": dict(Counter(r["track"] for r in train_rows)),
        },
        "val": {
            "total": len(val_rows),
            "base": len(base_val),
            "extra": len(extra_val),
            "by_track": dict(Counter(r["track"] for r in val_rows)),
        },
        "override_cap": cap_stats,
        "blocklist_dropped": blocklist_dropped,
        "base_flagged": {"v1": v1_flagged, "lanes": lanes_flagged},
        "elapsed_s": elapsed_s,
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== HOSTED OFFLINE DATASET BUILT IN {elapsed_s:.3f}s ===")
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Zero-API-key offline base replay + override dataset builder")
    ap.add_argument("--out-dir", type=Path, default=BASE / "data_v3")
    ap.add_argument("--shards-dir", type=Path, default=bd.SHARD_DIR)
    ap.add_argument("--distilled-bundle", type=Path, default=None)
    ap.add_argument("--extra-shard", action="append", default=[], help="Customer/owner override JSONL shard (repeatable)")
    ap.add_argument("--override-weight", type=float, default=2.0, help="Epoch repeat weight for fresh overrides (default: 2.0)")
    ap.add_argument("--half-life-days", type=float, default=90.0, help="Time-decay half-life in days when `at` is present (default: 90)")
    ap.add_argument("--max-override-share", type=float, default=0.20, help="Max share of total epoch training rows from overrides (default: 0.20)")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--reference-time", type=float, default=None)
    ap.add_argument("--skip-base-shards", action="store_true")
    args = ap.parse_args(argv)

    build_hosted_dataset(
        out_dir=args.out_dir,
        extra_shards=args.extra_shard,
        shards_dir=args.shards_dir,
        distilled_bundle=args.distilled_bundle,
        override_weight=args.override_weight,
        half_life_days=args.half_life_days,
        max_override_share=args.max_override_share,
        val_frac=args.val_frac,
        seed=args.seed,
        reference_time=args.reference_time,
        skip_base_shards=args.skip_base_shards,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
