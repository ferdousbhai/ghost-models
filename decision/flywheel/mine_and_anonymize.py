#!/usr/bin/env python3
"""Flywheel miner, deterministic PII scrubber, zero-overlap guard, and Neon twin merger.

Subcommands:
  mine         Ingest 0600 local `for-you`/`ghost` audit JSONL (owner overrides + optional
               uncertain/low-margin items), scrub PII deterministically, group failure
               archetypes, and emit a Neon synthetic-twin authoring bundle.
  merge-twins  Validate Neon-authored synthetic twins (schema, PII check, 5-gram zero-overlap
               against all 200 held-out cases + blocklists + existing regressions), optionally
               average K-run Neon committee targets with an entropy floor, and split 80% train
               (`train_twins.jsonl`) / 20% growing regression (`regression_twins.jsonl`).
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_dataset as bd
import build_lanes_and_merge as bl
import ghost_decision_eval as ev
import lanes_eval as le

# ---------------------------------------------------------------------------
# 1. Deterministic PII scrubbing & synthetic-twin PII validation
# ---------------------------------------------------------------------------
SECRET_PATTERNS = [
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{20,}\b"),
    re.compile(r"\bsk-(?:proj-|ant-)?[0-9A-Za-z_-]{16,}\b"),
    re.compile(r"\bxox[bpars]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bhf_[0-9A-Za-z]{20,}\b"),
    re.compile(r"(?i)\bBearer\s+[0-9A-Za-z._~+/=-]{16,}"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
]
HOME_PATH_RE = re.compile(r"(?:/(?:home|Users)/[A-Za-z0-9._-]+(?:/[^\s\"'<>|]+)?|[A-Za-z]:\\Users\\[^\s\"'<>|]+)")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
ACCOUNT_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+\d{7,15}|(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4})(?!\w)")
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
URL_SECRET_RE = re.compile(r"(?i)([?&](?:token|key|api_key|secret|sig|auth|password|code)=)[^&\s\"']+")
OTP_RE = re.compile(r"(?i)\b((?:code|otp|pin|passcode|verification)\s*(?:is|:|#)?\s*)(\d{4,8})\b")
PLACEHOLDER_RE = re.compile(r"<(?:EMAIL_\d+|PHONE_\d+|IP_\d+|HOME_PATH|SECRET|SSN|ACCOUNT_NUM|OTP_CODE|REDACTED)>")


class PiiScrubber:
    """Deterministic, consistent-within-run PII redactor."""

    def __init__(self, blocklist_terms=()):
        self._emails = {}
        self._phones = {}
        self._ips = {}
        self._blocklist = [t.strip() for t in blocklist_terms if t and len(t.strip()) >= 2]
        self._blocklist.sort(key=len, reverse=True)

    def _tag(self, table: dict, prefix: str, val: str) -> str:
        key = val.lower()
        if key not in table:
            table[key] = f"<{prefix}_{len(table) + 1}>"
        return table[key]

    def scrub_text(self, text: str) -> str:
        if not isinstance(text, str) or not text:
            return text
        s = text
        for pat in SECRET_PATTERNS:
            s = pat.sub("<SECRET>", s)
        s = URL_SECRET_RE.sub(r"\1<SECRET>", s)
        s = HOME_PATH_RE.sub("<HOME_PATH>", s)
        s = SSN_RE.sub("<SSN>", s)
        s = EMAIL_RE.sub(lambda m: self._tag(self._emails, "EMAIL", m.group(0)), s)
        s = PHONE_RE.sub(lambda m: self._tag(self._phones, "PHONE", m.group(0)), s)
        s = ACCOUNT_RE.sub("<ACCOUNT_NUM>", s)
        s = IPV4_RE.sub(lambda m: self._tag(self._ips, "IP", m.group(0)), s)
        s = OTP_RE.sub(r"\1<OTP_CODE>", s)
        for term in self._blocklist:
            s = re.sub(re.escape(term), "<REDACTED>", s, flags=re.IGNORECASE)
        return s

    def scrub_value(self, obj):
        if isinstance(obj, str):
            return self.scrub_text(obj)
        if isinstance(obj, list):
            return [self.scrub_value(x) for x in obj]
        if isinstance(obj, dict):
            return {k: self.scrub_value(v) for k, v in obj.items()}
        return obj


def _iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for x in obj:
            yield from _iter_strings(x)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)


def validate_synthetic_twin_pii(row: dict, blocklist_terms=()) -> list:
    """Reject leaked host paths, real API keys, unexpanded placeholders, or blocklisted personal terms."""
    issues = []
    hay = "\n".join(_iter_strings(row.get("state") or row.get("prompt") or ""))
    if row.get("candidates"):
        hay += "\n" + "\n".join(_iter_strings(row["candidates"]))

    if HOME_PATH_RE.search(hay):
        issues.append("home_path_leak")
    for pat in SECRET_PATTERNS:
        if pat.search(hay):
            issues.append("secret_token_leak")
            break
    if PLACEHOLDER_RE.search(hay):
        issues.append("unexpanded_placeholder")
    low = hay.lower()
    for term in blocklist_terms:
        t = term.strip().lower()
        if len(t) >= 2 and t in low:
            issues.append(f"blocklist_term:{t[:24]}")
            break
    return issues


def load_blocklist_terms(path) -> list:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        raise RuntimeError(f"PII blocklist not found: {p}")
    return [line.strip() for line in p.read_text().splitlines() if line.strip() and not line.strip().startswith("#")]


def write_private(path: Path, text: str) -> None:
    """Atomically write a mode-0600 file inside a mode-0700 parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 2. Combined 5-gram zero-overlap guard (all 200 held-out cases + blocklists + regression)
# ---------------------------------------------------------------------------
class CombinedHeldoutIndex:
    def __init__(self, extra_regression_paths=()):
        self.v1_idx = bd.build_heldout_index()
        self.lanes_idx = bl.build_lanes_heldout_index()
        self.blocklist_ngrams = []
        for fn in (
            "heldout_blocklist.txt",
            "lanes_heldout_blocklist.txt",
            "tool_veto_heldout_blocklist.txt",
            "dedup_heldout_blocklist.txt",
            "immediate_heldout_blocklist.txt",
        ):
            p = ROOT / fn
            if p.exists():
                for lineno, line in enumerate(p.read_text().splitlines(), 1):
                    line = line.strip()
                    if not line or line.startswith("#") or line.startswith("==="):
                        continue
                    ng = bd.ngrams(line)
                    if len(ng) >= 3:
                        self.blocklist_ngrams.append((f"{fn}:{lineno}", ng))
        for raw_p in extra_regression_paths:
            p = Path(raw_p)
            if not p.exists():
                continue
            for lineno, line in enumerate(p.read_text().splitlines(), 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = self._row_text(row)
                ng = bd.ngrams(txt)
                if len(ng) >= 3:
                    self.blocklist_ngrams.append((f"{p.name}:{lineno}", ng))

    @staticmethod
    def _row_text(row: dict) -> str:
        task = row.get("task", "ambient")
        if task == "lanes":
            cands = " ".join(f"{c.get('first_user', '')} {c.get('last_user', '')}" for c in (row.get("candidates") or []))
            return f"{row.get('prompt', '')} {cands}"
        st = row.get("state") or {}
        if task == "ambient" and isinstance(st, dict):
            return f"{st.get('title', '')} {st.get('snippet', '')}"
        if task == "relevance" and isinstance(st, dict):
            it = st.get("item") or {}
            return f"{st.get('message', '')} {it.get('title', '')} {it.get('snippet', '')}"
        return st if isinstance(st, str) else json.dumps(st, sort_keys=True)

    def check_overlap(self, row: dict):
        task = row.get("task", "ambient")
        if task == "lanes":
            ov = bl.check_lanes_overlap(row, self.lanes_idx)
            if ov:
                return ov
        else:
            ov = bd.check_heldout_overlap(row, self.v1_idx)
            if ov:
                return ov
        row_ng = bd.ngrams(self._row_text(row))
        thresh = 0.50 if task == "lanes" else 0.55
        if len(row_ng) >= 3:
            for label, bng in self.blocklist_ngrams:
                if bd.jaccard(row_ng, bng) >= thresh:
                    return f"blocklist_near_dup({label})"
        return None


# ---------------------------------------------------------------------------
# 3. Direct Neon distillation math helpers (entropy floor, K-committee, C3 mix)
# ---------------------------------------------------------------------------
def apply_entropy_floor(dist, eps: float = 0.015):
    """Smooth over-confident hard 0/1 distributions while strictly preserving argmax."""
    eps = max(0.0, min(0.25, float(eps)))
    if isinstance(dist, dict):
        keys = sorted(dist.keys())
        k = len(keys)
        if k == 0:
            return {}
        raw = [max(0.0, float(dist[key])) for key in keys]
        total = sum(raw)
        probs = [x / total for x in raw] if total > 0 else [1.0 / k] * k
        smoothed = [(1.0 - eps) * p + eps / k for p in probs]
        s = sum(smoothed)
        return {key: round(v / s, 6) for key, v in zip(keys, smoothed)}
    if isinstance(dist, list):
        k = len(dist)
        if k == 0:
            return []
        raw = [max(0.0, float(x)) for x in dist]
        total = sum(raw)
        probs = [x / total for x in raw] if total > 0 else [1.0 / k] * k
        smoothed = [(1.0 - eps) * p + eps / k for p in probs]
        s = sum(smoothed)
        return [round(v / s, 6) for v in smoothed]
    raise TypeError(f"Unsupported distribution type: {type(dist).__name__}")


def _questions_for_row(row: dict) -> dict:
    task = row.get("task", "ambient")
    if task == "ambient":
        return ev.AMBIENT_V2_QUESTIONS
    if task == "relevance":
        return ev.RELEVANCE_QUESTIONS
    if task == "lanes":
        _, qs = le.build_lanes_request(row, audited_prompt=False)
        return qs
    return row.get("questions") or {}


def normalize_task_targets(task: str, raw_targets: dict, questions: dict):
    if not isinstance(raw_targets, dict):
        return None
    if task == "lanes":
        return bl.normalize_lanes_targets(raw_targets, questions)
    return bd.normalize_exported_targets(raw_targets, questions)


def average_committee_targets(raw_runs: list, task: str, questions: dict, eps: float = 0.015):
    """Average K Neon permutation runs (e.g. K=3 option/question shuffles) and apply an entropy floor."""
    normed = []
    for run in raw_runs:
        n = normalize_task_targets(task, run, questions)
        if n is None:
            return None
        normed.append(n)
    if not normed:
        return None
    out = {}
    for qid in questions:
        first = normed[0][qid]
        if isinstance(first, dict):
            avg = {k: sum(r[qid][k] for r in normed) / len(normed) for k in first}
            out[qid] = apply_entropy_floor(avg, eps=eps)
        else:
            avg = [sum(r[qid][i] for r in normed) / len(normed) for i in range(len(first))]
            out[qid] = apply_entropy_floor(avg, eps=eps)
    return out


def soft_mix_anchor(neon_targets: dict, base_targets: dict, alpha: float = 0.85) -> dict:
    """Option C3: blend alpha*p_neon + (1-alpha)*p_base only where Neon and base agree on argmax."""
    out = {}
    for qid, nt in neon_targets.items():
        bt = base_targets.get(qid)
        if bt is None:
            out[qid] = nt
            continue
        if isinstance(nt, dict) and isinstance(bt, dict) and set(nt.keys()) == set(bt.keys()):
            if max(nt, key=nt.get) == max(bt, key=bt.get):
                mixed = {k: alpha * nt[k] + (1.0 - alpha) * bt[k] for k in nt}
                s = sum(mixed.values())
                out[qid] = {k: round(v / s, 6) for k, v in mixed.items()}
            else:
                out[qid] = nt
        elif isinstance(nt, list) and isinstance(bt, list) and len(nt) == len(bt):
            if max(range(len(nt)), key=lambda i: nt[i]) == max(range(len(bt)), key=lambda i: bt[i]):
                mixed = [alpha * a + (1.0 - alpha) * b for a, b in zip(nt, bt)]
                s = sum(mixed)
                out[qid] = [round(v / s, 6) for v in mixed]
            else:
                out[qid] = nt
        else:
            out[qid] = nt
    return out


# ---------------------------------------------------------------------------
# 4. Mining local audit JSONL -> anonymized Neon authoring bundle
# ---------------------------------------------------------------------------
def is_uncertain_audit_row(row: dict, lo: float = 0.15, hi: float = 0.85) -> bool:
    ans = row.get("answers") or row.get("model_answers") or row.get("targets") or {}
    if not isinstance(ans, dict):
        return False
    for val in ans.values():
        if not isinstance(val, dict):
            continue
        if "probability" in val:
            p = float(val["probability"])
            if lo < p < hi:
                return True
        elif "true" in val:
            p = float(val["true"])
            if lo < p < hi:
                return True
        elif "probabilities" in val and isinstance(val["probabilities"], dict) and val["probabilities"]:
            top = max(float(v) for v in val["probabilities"].values())
            if top < hi:
                return True
    return False


def _load_shadow_disagreements(shadow_audit_paths) -> dict:
    """Index teacher shadow disagreements by exported row id (`audit:<fp[:12]>`)."""
    by_id = {}
    for raw_p in shadow_audit_paths or ():
        p = Path(raw_p)
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        diffs = (data.get("teacher") or {}).get("disagreements") or []
        for diff in diffs:
            if not isinstance(diff, dict):
                continue
            fp = str(diff.get("fingerprint") or "")
            if not fp:
                continue
            by_id[f"audit:{fp[:12]}"] = diff
    return by_id


def mine_audit_logs(input_paths, out_dir: Path, include_uncertain: bool = False, max_items: int = 200, blocklist_terms=(), shadow_audit_paths=()):
    scrubber = PiiScrubber(blocklist_terms=blocklist_terms)
    shadow_by_id = _load_shadow_disagreements(shadow_audit_paths)
    clusters = defaultdict(list)
    stats = Counter()

    for raw_p in input_paths:
        p = Path(raw_p)
        if not p.exists():
            raise RuntimeError(f"Audit file not found: {p}")
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["json_err"] += 1
                continue
            stats["total_seen"] += 1
            shadow_diff = shadow_by_id.get(str(row.get("id") or ""))
            is_override = bool(row.get("owner_outcome") or row.get("label_source") == "owner_override")
            is_shadow = shadow_diff is not None or row.get("label_source") == "shadow_disagreement"
            is_uncertain = include_uncertain and is_uncertain_audit_row(row)
            if not (is_override or is_shadow or is_uncertain):
                stats["skipped_non_failure"] += 1
                continue
            if stats["kept"] >= max_items:
                stats["capped"] += 1
                continue

            task = row.get("task", "ambient")
            source = (row.get("state") or {}).get("source") if isinstance(row.get("state"), dict) else row.get("source", "unknown")
            predicted = ""
            ans = row.get("answers") or row.get("model_answers") or {}
            if isinstance(ans, dict):
                if isinstance(ans.get("action"), dict):
                    predicted = str(ans["action"].get("choice") or "")
                elif isinstance(ans.get("route"), dict):
                    predicted = str(ans["route"].get("choice") or "")

            if is_override:
                outcome = str(row.get("owner_outcome") or "override")
            elif shadow_diff is not None:
                loc_act = str((shadow_diff.get("local") or {}).get("action") or "unknown")
                tch_act = str((shadow_diff.get("teacher") or {}).get("action") or "unknown")
                predicted = predicted or loc_act
                outcome = f"shadow_{loc_act}_vs_{tch_act}"
                stats["shadow_disagreements"] += 1
            elif is_shadow:
                outcome = "shadow_disagreement"
                stats["shadow_disagreements"] += 1
            else:
                outcome = "uncertain_margin"

            scrubbed_state = scrubber.scrub_value(row.get("state") if row.get("state") is not None else {
                "prompt": row.get("prompt", ""),
                "candidates": row.get("candidates", []),
            })
            cluster_key = f"{task}:{source or 'unknown'}:{outcome}:{predicted or 'any'}"
            example = {
                "task": task,
                "source": source or "unknown",
                "owner_outcome": outcome,
                "predicted": predicted or None,
                "state": scrubbed_state,
                "targets_hint": row.get("targets"),
            }
            if shadow_diff is not None:
                example["shadow_flags"] = shadow_diff.get("flags") or []
            clusters[cluster_key].append(example)
            stats["kept"] += 1

    archetypes_payload = {
        "stats": dict(stats),
        "archetypes": [
            {"cluster": k, "count": len(v), "examples": v[:5]}
            for k, v in sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ],
    }
    arch_path = out_dir / "anonymized_archetypes.json"
    write_private(arch_path, json.dumps(archetypes_payload, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# Neon Synthetic-Twin Authoring Brief",
        "",
        "Generate **5–10 diverse, zero-PII synthetic twins** per anonymized failure archetype below.",
        "",
        "## Strict Rules",
        "- **Zero PII / zero verbatim private data**: invent completely fresh fictional people, companies, domains (`*.example`, `*.test`), dates, and phrasing. Never emit `<EMAIL_1>`, `<HOME_PATH>`, or other redaction placeholders.",
        "- **No Python templates**: vary length, punctuation, register, edge cases, and boundary wording naturally.",
        "- **Zero held-out overlap**: stay disjoint from `heldout_blocklist.txt` and `lanes_heldout_blocklist.txt`.",
        "- **Calibrated soft targets**: include `\"label_source\": \"neon_override\"` (or `\"neon_teacher\"`) and calibrated probability distributions in `\"targets\"` (avoid hard `0.0`/`1.0`; use full 5-bucket vectors for `priority` and 4-bucket vectors for `fit`).",
        "- Output one JSON object per line (`.jsonl`), then validate & split via:",
        "  `python3 flywheel/mine_and_anonymize.py merge-twins --twins neon_twins.jsonl --out-dir flywheel/work/merged`",
        "",
        "## Anonymized Failure Archetypes",
    ]
    for entry in archetypes_payload["archetypes"]:
        lines.append(f"### `{entry['cluster']}` ({entry['count']} occurrences)")
        for ex in entry["examples"][:3]:
            lines.append("```json")
            lines.append(json.dumps({"task": ex["task"], "owner_outcome": ex["owner_outcome"], "state": ex["state"]}, ensure_ascii=False))
            lines.append("```")
        lines.append("")

    prompt_path = out_dir / "neon_authoring_prompt.md"
    write_private(prompt_path, "\n".join(lines).rstrip() + "\n")
    return archetypes_payload, arch_path, prompt_path


# ---------------------------------------------------------------------------
# 5. Merge, validate, committee-average, and 80/20 split Neon synthetic twins
# ---------------------------------------------------------------------------
def merge_synthetic_twins(
    twin_paths,
    out_dir: Path,
    committee_paths=(),
    entropy_floor: float = 0.015,
    regression_frac: float = 0.20,
    seed: int = 20261218,
    existing_regression_paths=(),
    blocklist_terms=(),
):
    heldout = CombinedHeldoutIndex(extra_regression_paths=existing_regression_paths)
    dropped = Counter()

    # Load rows from --twins and/or --committee (grouped by id across committee runs)
    grouped = defaultdict(list)
    order = []

    def ingest_file(path_str: str, from_committee: bool):
        p = Path(path_str)
        if not p.exists():
            raise RuntimeError(f"Twin shard not found: {p}")
        for lineno, line in enumerate(p.read_text().splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                dropped["json_err"] += 1
                continue
            rid = str(row.get("id") or f"{p.stem}-{lineno}")
            row["id"] = rid
            if from_committee:
                if rid not in grouped:
                    order.append(rid)
                grouped[rid].append(row)
            else:
                unique_key = f"{p.name}:{lineno}:{rid}"
                order.append(unique_key)
                grouped[unique_key].append(row)

    for tp in twin_paths:
        ingest_file(tp, from_committee=False)
    for cp in committee_paths:
        ingest_file(cp, from_committee=True)

    existing_reg_rows = []
    seen_hashes = set()
    for raw_p in existing_regression_paths:
        p = Path(raw_p)
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task = row.get("task", "ambient")
            canon_text = bd.norm_text(CombinedHeldoutIndex._row_text(row))
            h = hashlib.sha256(f"{task}:{canon_text}".encode()).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                existing_reg_rows.append(row)

    accepted = []
    for key in order:
        runs = grouped[key]
        base = dict(runs[0])
        task = base.get("task", "ambient")
        if task not in ("ambient", "relevance", "lanes"):
            dropped["bad_task"] += 1
            continue
        if task == "lanes":
            if not base.get("prompt") or not isinstance(base.get("candidates"), list):
                dropped["bad_schema"] += 1
                continue
        elif not isinstance(base.get("state"), dict):
            dropped["bad_schema"] += 1
            continue

        pii_issues = validate_synthetic_twin_pii(base, blocklist_terms=blocklist_terms)
        if pii_issues:
            dropped["pii_rejected"] += 1
            continue

        ov = heldout.check_overlap(base)
        if ov:
            dropped["heldout_overlap"] += 1
            continue

        canon_text = bd.norm_text(CombinedHeldoutIndex._row_text(base))
        h = hashlib.sha256(f"{task}:{canon_text}".encode()).hexdigest()
        if h in seen_hashes:
            dropped["duplicate"] += 1
            continue

        qs = _questions_for_row(base)
        raw_runs = [r.get("targets") for r in runs if r.get("targets") is not None]
        if raw_runs:
            targets = average_committee_targets(raw_runs, task, qs, eps=entropy_floor)
            if targets is None:
                dropped["invalid_targets"] += 1
                continue
            base["targets"] = targets
            base.setdefault("label_source", "neon_override")
        else:
            base["targets"] = None
            base.setdefault("label_source", "neon_synthetic")

        seen_hashes.add(h)
        accepted.append(base)

    # Stratified 80% train / 20% growing regression split by (task, archetype)
    rng = random.Random(seed)
    by_bucket = defaultdict(list)
    for r in accepted:
        by_bucket[(r.get("task", "ambient"), r.get("archetype", "default"))].append(r)

    train_twins, reg_twins = [], []
    for _, items in sorted(by_bucket.items()):
        rng.shuffle(items)
        if regression_frac <= 0.0 or len(items) < 2:
            train_twins.extend(items)
            continue
        n_reg = max(1, int(round(len(items) * regression_frac)))
        n_reg = min(n_reg, len(items) - 1)
        reg_twins.extend(items[:n_reg])
        train_twins.extend(items[n_reg:])

    all_reg = existing_reg_rows + reg_twins
    train_path = out_dir / "train_twins.jsonl"
    reg_path = out_dir / "regression_twins.jsonl"
    write_private(train_path, "\n".join(json.dumps(r, ensure_ascii=False) for r in train_twins) + ("\n" if train_twins else ""))
    write_private(reg_path, "\n".join(json.dumps(r, ensure_ascii=False) for r in all_reg) + ("\n" if all_reg else ""))

    summary = {
        "accepted": len(accepted),
        "train_twins": len(train_twins),
        "regression_twins": len(reg_twins),
        "total_regression_twins": len(all_reg),
        "dropped": dict(dropped),
        "train_path": str(train_path),
        "regression_path": str(reg_path),
    }
    write_private(out_dir / "merge_summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ghost Decision recursive flywheel miner & synthetic-twin merger")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mine = sub.add_parser("mine", help="Scrub local audit JSONL and emit a Neon synthetic-twin authoring bundle")
    p_mine.add_argument("--input", action="append", required=True, help="Local 0600 audit JSONL file (repeatable)")
    p_mine.add_argument("--shadow-audit", action="append", default=[], help="Optional JSON from `for-you decide audit --teacher --json` to include shadow disagreements")
    p_mine.add_argument("--out-dir", type=Path, required=True)
    p_mine.add_argument("--include-uncertain", action="store_true", help="Include borderline rows with probs in (0.15, 0.85)")
    p_mine.add_argument("--max-items", type=int, default=200)
    p_mine.add_argument("--pii-blocklist", type=Path, default=None, help="Optional local newline-delimited personal terms to scrub")

    p_merge = sub.add_parser("merge-twins", help="Validate & merge Neon-authored synthetic twins into 80/20 train + regression shards")
    p_merge.add_argument("--twins", action="append", default=[], help="Neon-authored JSONL shard (repeatable)")
    p_merge.add_argument("--committee", action="append", default=[], help="K-run Neon committee JSONL files to average by row id")
    p_merge.add_argument("--out-dir", type=Path, required=True)
    p_merge.add_argument("--entropy-floor", type=float, default=0.015)
    p_merge.add_argument("--regression-frac", type=float, default=0.20)
    p_merge.add_argument("--seed", type=int, default=20261218)
    p_merge.add_argument("--existing-regression", action="append", default=[])
    p_merge.add_argument("--pii-blocklist", type=Path, default=None)

    args = ap.parse_args(argv)
    blocklist = load_blocklist_terms(args.pii_blocklist)

    if args.cmd == "mine":
        payload, arch_p, prompt_p = mine_audit_logs(
            args.input,
            args.out_dir,
            include_uncertain=args.include_uncertain,
            max_items=args.max_items,
            blocklist_terms=blocklist,
            shadow_audit_paths=args.shadow_audit,
        )
        print(json.dumps({"stats": payload["stats"], "archetypes": len(payload["archetypes"]), "archetypes_file": str(arch_p), "prompt_file": str(prompt_p)}, indent=2))
    else:
        if not args.twins and not args.committee:
            ap.error("merge-twins requires at least one --twins or --committee file")
        summary = merge_synthetic_twins(
            args.twins,
            args.out_dir,
            committee_paths=args.committee,
            entropy_floor=args.entropy_floor,
            regression_frac=args.regression_frac,
            seed=args.seed,
            existing_regression_paths=args.existing_regression,
            blocklist_terms=blocklist,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
