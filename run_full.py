"""Run the agent on the full GAIA 2023 validation set (levels 1-3, 165 tasks).

Usage:
    python run_full.py                      # all levels
    python run_full.py --levels 1           # only level 1
    python run_full.py --limit 10           # first 10 tasks (smoke test)
    python run_full.py --resume 20261208T060000Z   # continue a crashed run

Output files are compatible with make_report.py:
    traces/run_<RUN_ID>.jsonl, traces/summary_<RUN_ID>.csv
"""
import os
import re
import sys
import csv
import json
import time
import argparse
from datetime import datetime, timezone

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

# config first so LangSmith env vars are loaded before the SDK is imported
from config import OLLAMA_HOST, MODEL

from agent import run_agent
from tools.web_tools import check_health
from tools.data_loader import iter_level

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "traces")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# Scoring — mirrors the official GAIA scorer
# --------------------------------------------------
def _to_float(s: str) -> float | None:
    s = s.strip()
    for ch in ("$", "%", ",", " "):
        s = s.replace(ch, "")
    try:
        return float(s)
    except ValueError:
        return None


def _norm_str(s: str, remove_punct: bool = True) -> str:
    s = re.sub(r"\s", "", s).lower()
    if remove_punct:
        s = re.sub(r"[^\w]", "", s)
    return s


def _split_list(s: str) -> list[str]:
    return [x.strip() for x in re.split(r"[,;]", s)]


def is_correct(predicted, expected) -> bool:
    if expected is None:
        return False
    p = "" if predicted is None else str(predicted).strip()
    e = str(expected).strip()
    if not p:
        return False

    # Number
    e_num = _to_float(e)
    if e_num is not None and not any(c in e for c in ";") and (
            "," not in e or re.fullmatch(r"[\d,.\s$%-]+", e) and _to_float(p) is not None):
        p_num = _to_float(p)
        return p_num is not None and abs(p_num - e_num) < 1e-9

    # List
    if any(c in e for c in ",;"):
        e_items, p_items = _split_list(e), _split_list(p)
        if len(e_items) != len(p_items):
            return False
        for ei, pi in zip(e_items, p_items):
            en = _to_float(ei)
            if en is not None:
                pn = _to_float(pi)
                if pn is None or abs(pn - en) > 1e-9:
                    return False
            elif _norm_str(ei, False) != _norm_str(pi, False) and _norm_str(ei) != _norm_str(pi):
                return False
        return True

    # String
    return _norm_str(p) == _norm_str(e)


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def _make_collector():
    events: list[dict] = []
    def collect(step: str, payload: str, round_num: int) -> None:
        events.append({"step": step, "payload": str(payload), "round": round_num})
    return events, collect


def _load_done(jsonl_path: str) -> dict[str, dict]:
    done = {}
    if os.path.exists(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done[rec["task_id"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def _write_csv(rows: list[dict], path: str) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _print_summary(rows: list[dict]) -> None:
    def pct(a, b):
        return f"{a}/{b} ({a / b * 100:.1f}%)" if b else "n/a"

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    total = len(rows)
    print(f"Overall:        {pct(sum(r['correct'] for r in rows), total)}")
    for lvl in sorted({r["level"] for r in rows}):
        sub = [r for r in rows if r["level"] == lvl]
        print(f"Level {lvl}:        {pct(sum(r['correct'] for r in sub), len(sub))}")
    with_att = [r for r in rows if r["attachment"]]
    no_att = [r for r in rows if not r["attachment"]]
    print(f"With file:      {pct(sum(r['correct'] for r in with_att), len(with_att))}")
    print(f"No file:        {pct(sum(r['correct'] for r in no_att), len(no_att))}")
    by_ext: dict[str, list[dict]] = {}
    for r in with_att:
        by_ext.setdefault(os.path.splitext(r["attachment"])[1].lower(), []).append(r)
    for ext, sub in sorted(by_ext.items()):
        print(f"  {ext:<12} {pct(sum(r['correct'] for r in sub), len(sub))}")
    print(f"Errors:         {sum(1 for r in rows if r['error'])}")
    print(f"Empty answers:  {sum(1 for r in rows if not r['answer'])}")
    print(f"Total time:     {sum(r['elapsed_s'] for r in rows) / 60:.1f} min")


# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--limit", type=int, default=0, help="max tasks (0 = all)")
    ap.add_argument("--resume", type=str, default="", help="RUN_ID to continue")
    args = ap.parse_args()

    ok, msg = check_health()
    print(msg)
    if not ok:
        sys.exit(f"ABORT: {msg}")

    run_id = args.resume or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trace_jsonl = os.path.join(OUTPUT_DIR, f"run_{run_id}.jsonl")
    summary_csv = os.path.join(OUTPUT_DIR, f"summary_{run_id}.csv")

    tasks = []
    for lvl in args.levels:
        tasks.extend(iter_level(lvl))
    if args.limit:
        tasks = tasks[: args.limit]

    done = _load_done(trace_jsonl) if args.resume else {}

    print(f"Model:     {MODEL}")
    print(f"Host:      {OLLAMA_HOST}")
    print(f"Run ID:    {run_id}")
    print(f"Tasks:     {len(tasks)} (levels {args.levels}), already done: {len(done)}\n")

    rows = []
    with open(trace_jsonl, "a", encoding="utf-8") as trace_file:
        for i, ex in enumerate(tasks):
            task_id = ex["task_id"]
            if task_id in done:
                rec = done[task_id]
                # Re-score with the current scorer
                rec["correct"] = is_correct(rec.get("answer"), rec.get("expected"))
                rows.append(rec)
                continue

            question, expected, attachment = ex["question"], ex["answer"], ex["attachment"]
            level = int(ex["level"]) if ex.get("level") is not None else None

            print("\n" + "=" * 70)
            print(f"[{i + 1}/{len(tasks)}] L{level} {task_id}")
            print(f"Q: {question[:200]}")
            if attachment:
                print(f"Attachment: {attachment}")
            print(f"Expected: {expected}")
            print("-" * 70)

            started = time.time()
            events, collect = _make_collector()
            try:
                answer = run_agent(question, attachment, trace_callback=collect)
                error = None
            except Exception as e:
                answer = ""
                error = f"{type(e).__name__}: {e}"

            elapsed = round(time.time() - started, 2)
            correct = is_correct(answer, expected)

            print(f"Answer:   {answer!r}")
            print(f"Correct:  {correct}")
            print(f"Time:     {elapsed}s")
            if error:
                print(f"Error:    {error}")

            record = {
                "index": i + 1,
                "task_id": task_id,
                "level": level,
                "question": question,
                "attachment": attachment,
                "expected": expected,
                "answer": answer,
                "correct": correct,
                "elapsed_s": elapsed,
                "error": error,
                "model": MODEL,
                "run_id": run_id,
                "events": events,
            }
            trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            trace_file.flush()
            rows.append(record)

            # Keep the CSV current so make_report.py works mid-run.
            _write_csv(rows, summary_csv)

    _write_csv(rows, summary_csv)
    _print_summary(rows)
    print(f"\nTrace file:   {trace_jsonl}")
    print(f"Summary CSV:  {summary_csv}")
    print(f"Report:       python make_report.py {summary_csv}")


if __name__ == "__main__":
    main()