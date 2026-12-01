import os
import sys
import json
import csv
import glob
from html import escape

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
TRACES_DIR = os.path.join(PROJECT_ROOT, "traces")


def load_run(summary_path: str) -> list[dict]:
    rows = []
    with open(summary_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["correct"] = row["correct"].strip().lower() == "true"
            try:
                row["elapsed_s"] = float(row["elapsed_s"])
            except (ValueError, TypeError):
                row["elapsed_s"] = 0.0
            rows.append(row)
    return rows

def load_events(jsonl_path: str) -> dict[str, list[dict]]:
    """Map task_id -> list of step events, read from the per-task JSONL."""
    events_by_task: dict[str, list[dict]] = {}
    if not os.path.exists(jsonl_path):
        return events_by_task
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            tid = rec.get("task_id", "")
            if tid and "events" in rec:
                events_by_task[tid] = rec["events"]
    return events_by_task

def render_html(rows: list[dict], events: dict, run_id: str) -> str:
    total = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    empty = sum(1 for r in rows if not (r.get("answer") or "").strip())
    errored = sum(1 for r in rows if (r.get("error") or "").strip())
    pct = (correct / total * 100) if total else 0.0

    rows_html = []
    for r in rows:
        status = "correct" if r["correct"] else ("empty" if not (r.get("answer") or "").strip() else "wrong")
        answer = r.get("answer") or ""
        expected = r.get("expected") or ""
        question = r.get("question") or ""
        attachment = r.get("attachment") or ""
        error = r.get("error") or ""

        events_html = ""
        for ev in events.get(r["task_id"], []):
            events_html += f"""
            <div class="event">
              <div class="event-head">{escape(str(ev.get('step','')))}</div>
              <pre class="event-body">{escape(str(ev.get('payload','')))}</pre>
            </div>"""

        rows_html.append(f"""
        <details class="task {status}" data-status="{status}">
          <summary>
            <span class="badge {status}">{status.upper()}</span>
            <span class="idx">#{r.get('index','')}</span>
            <span class="q">{escape(question[:140])}</span>
            <span class="meta">{r.get('elapsed_s',0):.1f}s</span>
          </summary>
          <div class="task-body">
            <div class="field"><strong>Task ID</strong> <code>{escape(r.get('task_id',''))}</code></div>
            <div class="field"><strong>Question</strong><div class="prose">{escape(question)}</div></div>
            {f'<div class="field"><strong>Attachment</strong> <code>{escape(attachment)}</code></div>' if attachment else ''}
            <div class="field answer-row">
              <div><strong>Expected</strong><div class="prose expected">{escape(expected)}</div></div>
              <div><strong>Model answer</strong><div class="prose answer">{escape(answer)}</div></div>
            </div>
            {f'<div class="field error"><strong>Error</strong><div class="prose">{escape(error)}</div></div>' if error else ''}
            <div class="events">
              <h4>Trace events</h4>
              {events_html if events_html else '<div class="muted">No per-step events in this run. (LangSmith has the step tree.)</div>'}
            </div>
          </div>
        </details>""")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GAIA run {escape(run_id)}</title>
<style>
  :root {{
    --bg: #0f1115; --panel: #171a21; --panel-2: #1e222b; --border: #2a2f3a;
    --text: #e6e9ef; --muted: #8a93a3; --accent: #5b8def;
    --correct: #2ea043; --wrong: #d25454; --empty: #b58a2a; --error: #d25454;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font: 14px/1.45 system-ui, -apple-system, Segoe UI, sans-serif;
         background: var(--bg); color: var(--text); }}
  header {{ position: sticky; top: 0; z-index: 10; background: var(--panel);
           border-bottom: 1px solid var(--border); padding: 16px 24px; }}
  header h1 {{ margin: 0 0 8px; font-size: 18px; }}
  .stats {{ display: flex; gap: 18px; flex-wrap: wrap; font-size: 13px; }}
  .stat b {{ color: var(--accent); }}
  .controls {{ display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; align-items: center; }}
  .controls input[type=search] {{ flex: 1; min-width: 200px; padding: 7px 10px;
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; }}
  .controls button {{ padding: 7px 12px; background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; cursor: pointer; }}
  .controls button.active {{ border-color: var(--accent); color: var(--accent); }}
  main {{ max-width: 1100px; margin: 20px auto; padding: 0 16px; }}
  details.task {{ background: var(--panel); border: 1px solid var(--border);
    border-left: 4px solid var(--wrong); border-radius: 8px; margin-bottom: 10px; overflow: hidden; }}
  details.task.correct {{ border-left-color: var(--correct); }}
  details.task.empty {{ border-left-color: var(--empty); }}
  details.task > summary {{ list-style: none; cursor: pointer; padding: 10px 14px;
    display: flex; align-items: center; gap: 10px; }}
  details.task > summary::-webkit-details-marker {{ display: none; }}
  details.task > summary:hover {{ background: var(--panel-2); }}
  .badge {{ font-size: 11px; font-weight: 700; letter-spacing: .04em;
            padding: 3px 8px; border-radius: 999px; color: #fff; flex-shrink: 0; }}
  .badge.correct {{ background: var(--correct); }}
  .badge.wrong {{ background: var(--wrong); }}
  .badge.empty {{ background: var(--empty); color: #1a1a1a; }}
  .idx {{ color: var(--muted); flex-shrink: 0; }}
  .q {{ flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .meta {{ color: var(--muted); font-size: 12px; flex-shrink: 0; }}
  .task-body {{ padding: 14px 16px; border-top: 1px solid var(--border); background: var(--panel-2); }}
  .field {{ margin-bottom: 12px; }}
  .field strong {{ display: block; font-size: 12px; text-transform: uppercase;
                   letter-spacing: .05em; color: var(--muted); margin-bottom: 4px; }}
  .prose {{ white-space: pre-wrap; word-wrap: break-word; }}
  .answer-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .prose.expected {{ color: var(--correct); font-weight: 600; }}
  .prose.answer {{ color: var(--text); }}
  .field.error .prose {{ color: var(--error); }}
  code {{ background: var(--bg); padding: 2px 6px; border-radius: 4px; font-size: 12px; }}
  .events h4 {{ margin: 16px 0 8px; font-size: 13px; color: var(--muted);
                text-transform: uppercase; letter-spacing: .05em; }}
  .event {{ background: var(--bg); border: 1px solid var(--border);
            border-radius: 6px; margin-bottom: 8px; overflow: hidden; }}
  .event-head {{ padding: 5px 10px; font-size: 12px; font-weight: 600;
                 background: var(--panel); border-bottom: 1px solid var(--border); color: var(--accent); }}
  .event-body {{ margin: 0; padding: 10px; white-space: pre-wrap; word-wrap: break-word;
                 font: 12px/1.5 ui-monospace, monospace; color: var(--text); }}
  .muted {{ color: var(--muted); font-style: italic; }}
  @media (max-width: 700px) {{ .answer-row {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<header>
  <h1>GAIA run — {escape(run_id)}</h1>
  <div class="stats">
    <span class="stat">Total <b>{total}</b></span>
    <span class="stat">Correct <b>{correct}</b> ({pct:.1f}%)</span>
    <span class="stat">Wrong <b>{total - correct - empty - errored}</b></span>
    <span class="stat">Empty <b>{empty}</b></span>
    <span class="stat">Errors <b>{errored}</b></span>
  </div>
  <div class="controls">
    <input type="search" id="search" placeholder="Search question, answer, or task id…">
    <button data-filter="all" class="active">All</button>
    <button data-filter="correct">Correct</button>
    <button data-filter="wrong">Wrong</button>
    <button data-filter="empty">Empty</button>
    <button id="expand">Expand all</button>
    <button id="collapse">Collapse all</button>
  </div>
</header>
<main id="tasks">
{''.join(rows_html)}
</main>
<script>
  const tasks = [...document.querySelectorAll('details.task')];
  const search = document.getElementById('search');
  let activeFilter = 'all';

  function apply() {{
    const q = search.value.toLowerCase().trim();
    for (const t of tasks) {{
      const status = t.dataset.status;
      const text = t.innerText.toLowerCase();
      const statusOk = activeFilter === 'all' || status === activeFilter;
      const searchOk = !q || text.includes(q);
      t.style.display = (statusOk && searchOk) ? '' : 'none';
    }}
  }}

  search.addEventListener('input', apply);

  document.querySelectorAll('[data-filter]').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('[data-filter]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeFilter = btn.dataset.filter;
      apply();
    }});
  }});

  document.getElementById('expand').onclick = () => tasks.forEach(t => t.open = true);
  document.getElementById('collapse').onclick = () => tasks.forEach(t => t.open = false);
</script>
</body>
</html>"""


def main():
    if len(sys.argv) > 1:
        summary_path = sys.argv[1]
    else:
        candidates = sorted(glob.glob(os.path.join(TRACES_DIR, "summary_*.csv")))
        if not candidates:
            print(f"No summary CSV found in {TRACES_DIR}")
            sys.exit(1)
        summary_path = candidates[-1]

    run_id = os.path.basename(summary_path).replace("summary_", "").replace(".csv", "")
    jsonl_path = os.path.join(TRACES_DIR, f"run_{run_id}.jsonl")

    rows = load_run(summary_path)
    events = load_events(jsonl_path)

    html = render_html(rows, events, run_id)
    out_path = os.path.join(TRACES_DIR, f"report_{run_id}.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Loaded {len(rows)} tasks from {summary_path}")
    print(f"Events from {jsonl_path}: {'yes' if events else 'no'}")
    print(f"Report written to {out_path}")
    print(f"Open it in a browser: file:///{out_path.replace(os.sep, '/')}")


if __name__ == "__main__":
    main()