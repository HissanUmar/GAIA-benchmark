import os
import sys
import json
import time
from datetime import datetime, timezone

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

# config first so LangSmith env vars are loaded before the SDK is imported
from config import OLLAMA_HOST, MODEL

from agent import run_agent
from tools.data_loader import iter_level

# --------------------------------------------------
# Config
# --------------------------------------------------
NUM_TASKS = 20
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "traces")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
TRACE_JSONL = os.path.join(OUTPUT_DIR, f"run_{RUN_ID}.jsonl")
SUMMARY_CSV = os.path.join(OUTPUT_DIR, f"summary_{RUN_ID}.csv")


def _make_collector():
    events: list[dict] = []
    def collect(step: str, payload: str, round_num: int) -> None:
        events.append({"step": step, "payload": str(payload), "round": round_num})
    return events, collect


# --------------------------------------------------
# Scoring
# --------------------------------------------------
def _is_correct(predicted: str | None, expected: str | None) -> bool:
    p, e = _normalize(predicted), _normalize(expected)
    if not e:
        return False
    if p == e:
        return True

    # Numeric equivalence: "17.0" == "17", "1,000" == "1000"
    try:
        p_num = float(p.replace(",", "").strip())
        e_num = float(e.replace(",", "").strip())
        if p_num == e_num:
            return True
    except (ValueError, TypeError):
        pass

    # Substring fallback: expected answer appears inside the model's response
    # (handles "Final answer: THE CASTLE" and similar wrapping)
    # Only applied when the expected answer is short enough that containment
    # is meaningful — avoids "no" matching inside "not at all".
    if len(e) >= 3 and e in p:
        return True

    return False


# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    print(f"Model:     {MODEL}")
    print(f"Host:      {OLLAMA_HOST}")
    print(f"Traces:    {TRACE_JSONL}")
    print(f"Summary:   {SUMMARY_CSV}")
    print(f"Tasks:     {NUM_TASKS}\n")

    rows = []
    trace_file = open(TRACE_JSONL, "w", encoding="utf-8")

    try:
        for i, ex in enumerate(iter_level(1)):
            if i >= NUM_TASKS:
                break

            task_id = ex["task_id"]
            question = ex["question"]
            expected = ex["answer"]
            attachment = ex["attachment"]

            print("\n" + "=" * 70)
            print(f"[{i + 1}/{NUM_TASKS}] {task_id}")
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
            correct = _is_correct(answer, expected)

            print(f"Answer:   {answer!r}")
            print(f"Correct:  {correct}")
            print(f"Time:     {elapsed}s")
            if error:
                print(f"Error:    {error}")

            record = {
                "index": i + 1,
                "task_id": task_id,
                "question": question,
                "attachment": attachment,
                "expected": expected,
                "answer": answer,
                "correct": correct,
                "elapsed_s": elapsed,
                "error": error,
                "model": MODEL,
                "run_id": RUN_ID,
                "events": events,
            }
            trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            trace_file.flush()
            rows.append(record)

    finally:
        trace_file.close()

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------
    total = len(rows)
    correct_count = sum(1 for r in rows if r["correct"])
    error_count = sum(1 for r in rows if r["error"])
    empty_count = sum(1 for r in rows if not r["answer"])

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total tasks:     {total}")
    print(f"Correct:         {correct_count} ({correct_count / total * 100:.1f}%)" if total else "n/a")
    print(f"Errors:          {error_count}")
    print(f"Empty answers:   {empty_count}")

    # Write CSV summary
    import csv
    with open(SUMMARY_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nTrace file:   {TRACE_JSONL}")
    print(f"Summary CSV:  {SUMMARY_CSV}")


if __name__ == "__main__":
    main()