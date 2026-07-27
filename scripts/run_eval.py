"""Run the golden set and report accuracy, tier distribution, and latency.

This is what tells us whether a prompt change actually helped. Without it, tuning the
escalation ladder is guesswork — in particular, a change that quietly pushes every
request to Tier 3 looks like an accuracy win while tripling the bill.

    python scripts/run_eval.py [--file tests/evals/golden_set.jsonl] [--limit N]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.models import Status  # noqa: E402
from app.services.analyze import analyze_video  # noqa: E402


def _normalize(name: str | None) -> str:
    return "".join(c for c in (name or "").lower() if c.isalnum() or c.isspace()).strip()


def _name_matches(expected: str | None, actual: str | None) -> bool:
    """Loose match: real answers differ in punctuation, articles, and legal suffixes."""
    if expected is None:
        return actual is None
    if not actual:
        return False
    exp, act = _normalize(expected), _normalize(actual)
    return exp in act or act in exp


async def run_case(case: dict) -> dict:
    url = case["url"]
    try:
        result = await analyze_video(url, force_refresh=True)
    except Exception as exc:  # noqa: BLE001 - an eval run should survive one bad case
        return {"url": url, "error": f"{type(exc).__name__}: {exc}", "ok": False}

    actual_name = result.attraction.name if result.attraction else None
    expected = case.get("expected_name") or None

    return {
        "url": url,
        "expected": expected,
        "actual": actual_name,
        "name_ok": _name_matches(expected, actual_name),
        "tier": result.meta.tier_reached,
        "expected_tier": case.get("expected_tier"),
        "booking_url": result.booking.url if result.booking else None,
        "booking_verified": bool(result.booking and result.booking.verified),
        "status": result.status.value,
        "latency_ms": result.meta.latency_ms,
        "ok": True,
    }


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="tests/evals/golden_set.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    path = Path(args.file)
    cases = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = [c for c in cases if c.get("url")]  # skip unfilled TODO rows
    if args.limit:
        cases = cases[: args.limit]

    if not cases:
        print(f"No usable cases in {path}. Fill in the TODO rows first.")
        return 1

    print(f"Running {len(cases)} case(s)...\n")
    results = [await run_case(c) for c in cases]

    for r in results:
        if not r["ok"]:
            print(f"  ERROR  {r['url']}\n         {r['error']}")
            continue
        mark = "PASS" if r["name_ok"] else "FAIL"
        tier_note = ""
        if r["expected_tier"] and r["tier"] != r["expected_tier"]:
            tier_note = f"  (expected tier {r['expected_tier']})"
        print(
            f"  {mark}  tier {r['tier']}{tier_note}  {r['latency_ms']:>6}ms  "
            f"{r['actual'] or r['status']!r}  <- expected {r['expected']!r}"
        )
        if r["booking_url"]:
            flag = "verified" if r["booking_verified"] else "UNVERIFIED"
            print(f"         booking [{flag}]: {r['booking_url']}")

    completed = [r for r in results if r["ok"]]
    if not completed:
        print("\nAll cases errored.")
        return 1

    name_rate = sum(r["name_ok"] for r in completed) / len(completed)
    tiers = Counter(r["tier"] for r in completed)
    booked = [r for r in completed if r["booking_url"]]
    verified = sum(r["booking_verified"] for r in completed)
    latencies = [r["latency_ms"] for r in completed]
    not_identified = sum(r["status"] == Status.NOT_IDENTIFIED.value for r in completed)

    print("\n" + "=" * 62)
    print(f"  cases run          {len(completed)}/{len(results)}")
    print(f"  name accuracy      {name_rate:.0%}")
    print(f"  booking link found {len(booked)}/{len(completed)}  ({verified} verified)")
    print(f"  not_identified     {not_identified}")
    print("  tier distribution  " + "  ".join(f"T{t}={tiers.get(t, 0)}" for t in (1, 2, 3)))
    print(f"  latency  median {statistics.median(latencies):.0f}ms   max {max(latencies)}ms")
    print("=" * 62)
    print("\nWatch the tier distribution: a drift toward T3 means the escalation ladder")
    print("is leaking, and cost will climb even if accuracy looks fine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
