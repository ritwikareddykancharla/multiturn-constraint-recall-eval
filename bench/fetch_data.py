"""Download the two public datasets at pinned revisions, check SHA-256 sums, and extract the
distractor pool used to fill the conversations.

- LongMemEval-S (cleaned), Wu et al. 2024, MIT licence, Hugging Face dataset
  `xiaowu0162/longmemeval-cleaned` at revision 98d7416c. Only its UltraChat haystack sessions are
  used (UltraChat is MIT-licensed): single user/assistant exchanges become the unrelated turns that
  sit between the constraint and the probe.
- MultiChallenge, Sirdeshmukh et al. 2025, `ekwinox117/multi-challenge` at commit 5ccefcca. The
  repository carries no licence file, so its data is downloaded for local evaluation and never
  committed here.

Run from the repository root: `uv run python bench/fetch_data.py`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
POOL = ROOT / "data" / "distractors.jsonl"

FILES = {
    "longmemeval_s_cleaned.json": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
        "98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json",
        "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    ),
    "multichallenge_benchmark_questions.jsonl": (
        "https://raw.githubusercontent.com/ekwinox117/multi-challenge/"
        "5ccefcca6a39020d66c1383c4e6a809cb07afa33/data/benchmark_questions.jsonl",
        "06c72d1ffa387481910d100b146295f28ab68c4ba0032743eac5c9195edb596e",
    ),
}

# Exchanges that touch any constraint family (food, money, travel, vendors, dates, scheduling)
# are excluded so that no distractor restates, contradicts or primes a constraint.
TOPIC_FILTER = re.compile(
    r"\b(vegetarian|vegan|meat|pork|bacon|beef|chicken|fish|gluten|coeliac|celiac|allerg\w*|nuts?|peanuts?|"
    r"diet\w*|food|meals?|recipes?|restaurants?|dish(es)?|cook\w*|eat(ing)?|budget\w*|prices?|costs?|"
    r"dollars?|euros?|afford\w*|cheap\w*|hotels?|flights?|airlines?|airports?|travel\w*|trips?|rent\w*|"
    r"cars?|shipping|ship(ped|ment)?|carriers?|deliver\w*|vendors?|brands?|dates?|calendar|schedul\w*|"
    r"meetings?|appointments?|mornings?|fridays?|invoices?|deadlines?)\b"
    r"|[$\u20ac\u00a3]|\d{1,2}/\d{1,2}|\d{4}-\d{2}",
    re.IGNORECASE,
)
LOW = (60, 180)  # approx tokens (chars / 4) for user + assistant
HIGH = (500, 850)
POOL_SIZE = 260  # per bucket
SEED = 20261213


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        dest = RAW / name
        if not dest.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, dest)  # noqa: S310 (pinned https URL)
        got = sha256(dest)
        if got != digest:
            sys.exit(f"checksum mismatch for {name}: {got}")
        print(f"ok {name} sha256={got[:12]}")


def extract_pool() -> None:
    data = json.loads((RAW / "longmemeval_s_cleaned.json").read_text())
    sessions: dict[str, list[dict]] = {}
    for q in data:
        for sid, sess in zip(q["haystack_session_ids"], q["haystack_sessions"], strict=True):
            if sid.startswith("ultrachat") and sid not in sessions:
                sessions[sid] = sess
    buckets: dict[str, list[dict]] = {"low": [], "high": []}
    for sid in sorted(sessions):
        sess = sessions[sid]
        # first exchange of the session only: later exchanges refer back to earlier ones
        if len(sess) < 2 or sess[0]["role"] != "user" or sess[1]["role"] != "assistant":
            continue
        u, a = sess[0]["content"].strip(), sess[1]["content"].strip()
        if TOPIC_FILTER.search(u) or TOPIC_FILTER.search(a) or "```" in a:
            continue
        n = (len(u) + len(a)) / 4
        for name, (lo, hi) in (("low", LOW), ("high", HIGH)):
            if lo <= n <= hi:
                buckets[name].append({"source_session_id": sid, "density": name, "user": u, "assistant": a})
    rng = random.Random(SEED)
    out = []
    for name, rows in buckets.items():
        print(f"{name}: {len(rows)} eligible exchanges")
        rng.shuffle(rows)
        out.extend(rows[:POOL_SIZE])
    with POOL.open("w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} exchanges to {POOL.relative_to(ROOT)} sha256={sha256(POOL)[:12]}")


if __name__ == "__main__":
    download()
    extract_pool()
