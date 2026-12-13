import os
import re
import sys
import json

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

from config import OLLAMA_HOST, MODEL
from langsmith import traceable
import ollama
from tools import TOOLS, TOOL_MAP
from tools import web_tools
from tools.data_loader import iter_level


# --------------------------------------------------
# ReAct system prompt
# --------------------------------------------------
REACT_SYSTEM = """You are a careful research assistant solving GAIA benchmark questions.

You have these tools:
- web_search(query): search the web. Returns titles, URLs, and snippets.
- fetch_webpage(url): fetch and read the full text of a web page.
- read_pdf(pdf_path): read a PDF file.
- read_docx(file_path): read a Word (.docx) document.
- read_excel(file_path): read a spreadsheet (.xlsx), including cell colors.
- read_image(image_path): extract text from an image via OCR.
- run_python(code): execute Python. Use for ALL arithmetic and data processing.
- transcribe_audio(audio_path): transcribe a speech audio file.

You MUST use this exact format for every step:

Thought: [reason about what to do next based on the question and observations so far]
Action: [tool_name]
Action Input: [tool arguments as valid JSON, e.g. {"query": "..."}]

The system will respond with:
Observation: [tool result]

Repeat Thought/Action/Observation as many times as needed.

When you have enough information, end with:
Thought: I now have enough information to answer.
Final Answer: [shortest correct answer]

CRITICAL RULES:
- ALWAYS write a Thought before every Action.
- NEVER call a tool without explaining why in the Thought.
- If a tool returns an error or useless results, reason about it in the next Thought and try a different approach. Do NOT give up.
- After web_search, if a result looks relevant, call fetch_webpage to read the
  full page before answering. Snippets alone are often insufficient — the answer
  may require reading the source document.
- If the answer requires calculation, use run_python.
- If unsure whether something exists, search for it before claiming it doesn't.
- GAIA answers are short: a word, a number, or a comma-separated list.
- Search results may be followed by an auto-fetched excerpt of the top page.
  Read it. If it does not contain the answer, fetch_webpage the next relevant URL.
- For logic puzzles, matching, counting, or anything with several entities
  (e.g. who gave what to whom), write the data out in run_python and solve it
  in code. Do not reason through it only in your head.
- Never answer "unknown" or "none" without trying at least two different search
  queries and reading at least one full page.
- Final Answer must be ONLY the answer: no explanation, no units unless asked,
  no thousands separators for numbers unless asked.

"""


_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".aiff"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".heic"}


def _attachment_hint(path: str) -> str:
    """Return a hint that names the correct file-reading tool for the extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return "An attachment (PDF) is available. Use read_pdf."
    if ext == ".docx":
        return "An attachment (Word document) is available. Use read_docx."
    if ext in {".xlsx", ".xls"}:
        return "An attachment (spreadsheet) is available. Use read_excel."
    if ext == ".csv":
        return "An attachment (CSV) is available. Use read_excel."
    if ext in _AUDIO_EXTS:
        return "An attachment (audio) is available. Use transcribe_audio."
    if ext in _IMAGE_EXTS:
        return "An attachment (image) is available. Use read_image for text extraction."
    return "An attachment is available."


def _noop_trace(step: str = "", payload: str = "", round_num: int = 0) -> None:
    pass


_GIVEUP = re.compile(
    r"^(unknown|none|n/?a|not found|cannot determine|can'?t determine|"
    r"no answer|not available|file not available|insufficient.*)\.?$",
    re.IGNORECASE,
)
_GIVEUP_PHRASES = ("cannot", "can't", "unable to", "not able to", "no information",
                   "not found", "not available", "insufficient")
MAX_ANSWER_CHARS = 120
AUTO_FETCH_CHARS = 3000
FETCH_MAX_CHARS = 6000
_STOP = set("the a an of to in on for and or is are was were be by with at from as "
            "that this which what who whom how many much does did do it its into "
            "than then if not no please your you use using give answer".split())


def _is_giveup(ans: str) -> bool:
    a = ans.strip().strip("\"'`").strip()
    if not a or _GIVEUP.match(a):
        return True
    low = a.lower()
    return len(a) < 200 and any(p in low for p in _GIVEUP_PHRASES)


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower())
            if len(w) > 2 and w not in _STOP}


def _relevant_excerpt(page: str, terms: set[str], limit: int) -> str:
    """Return the page if short, else the paragraphs that best match `terms`,
    kept in original order, up to `limit` chars."""
    if len(page) <= limit:
        return page
    paras = [p for p in re.split(r"\n\s*\n", page) if p.strip()]
    if len(paras) < 3:  # one giant block: chunk it
        paras = [page[i:i + 600] for i in range(0, len(page), 600)]
    scored = []
    for i, p in enumerate(paras):
        pt = _terms(p)
        scored.append((len(pt & terms), i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    head = paras[0][:400]
    chosen, used = set(), len(head)
    for score, i in scored:
        if i == 0:
            continue
        if used + len(paras[i]) > limit:
            continue
        chosen.add(i)
        used += len(paras[i])
    body = "\n\n".join(paras[i] for i in sorted(chosen))
    return f"{head}\n\n[... excerpt: most relevant parts of a {len(page)}-char page ...]\n\n{body}"


def _first_url(search_obs: str, skip: set[str]) -> str | None:
    """First result URL worth auto-fetching: not seen, not YouTube, and only
    returned as a snippet (the search service already fetched the others)."""
    for m in re.finditer(r"^URL:\s*(\S+)\nText \((snippet|page excerpt)\)",
                         search_obs, re.MULTILINE):
        url, kind = m.group(1), m.group(2)
        if kind == "page excerpt" or url in skip:
            continue
        if any(h in url for h in ("youtube.com", "youtu.be")):
            continue
        return url
    return None


def _clean_final(ans: str) -> str:
    """First non-empty line, stripped of wrapping quotes and trailing period."""
    for line in ans.splitlines():
        line = line.strip()
        if line:
            ans = line
            break
    else:
        return ""
    ans = re.sub(r"^\*+|\*+$", "", ans).strip()
    if ans.endswith(".") and len(ans.split()) <= 8:
        ans = ans[:-1].rstrip()
    if len(ans) > 1 and ans[0] == ans[-1] and ans[0] in "\"'`":
        ans = ans[1:-1].strip()
    return ans


def _parse_action(text: str) -> tuple[str | None, dict | None]:
    """Extract Action and Action Input from ReAct-formatted text."""
    action = None
    action_input = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Action:"):
            action = line[len("Action:"):].strip()
        elif line.startswith("Action Input:"):
            raw = line[len("Action Input:"):].strip()
            try:
                action_input = json.loads(raw)
            except json.JSONDecodeError:
                action_input = None
    return action, action_input


def _extract_final(text: str) -> str | None:
    """Return the text after 'Final Answer:' if present."""
    if "Final Answer:" in text:
        # Last occurrence: models sometimes revise mid-response.
        return text.rsplit("Final Answer:", 1)[1].strip()
    return None


@traceable(name="ollama_chat", run_type="llm",
           metadata={"ls_provider": "ollama", "ls_model_name": MODEL})
def _traced_chat(client, model, messages, tools):
    return client.chat(
        model=model,
        messages=messages,
        tools=tools,
        options={"stop": ["Observation:"]},
    )


@traceable(name="tool_call", run_type="tool")
def _traced_tool(fn_name: str, fn_args: dict):
    fn = TOOL_MAP.get(fn_name)
    if fn is None:
        return f"Unknown tool: {fn_name}"
    try:
        return str(fn(**fn_args))
    except Exception as e:
        return f"Tool failed: {type(e).__name__}: {e}"


# Tools whose first argument is the attachment path
_FILE_TOOL_ARG = {
    "read_pdf": "pdf_path",
    "read_docx": "file_path",
    "read_excel": "file_path",
    "read_image": "image_path",
    "transcribe_audio": "audio_path",
}


def run_agent(question: str, attachment_path: str | None = None,
              max_rounds: int = 12, trace_callback=_noop_trace) -> str:
    client = ollama.Client(host=OLLAMA_HOST)

    user_content = question
    if attachment_path:
        user_content += f"\n\n[{_attachment_hint(attachment_path)}]"

    messages = [
        {"role": "system", "content": REACT_SYSTEM},
        {"role": "user", "content": user_content},
    ]

    fetched: set[str] = set()
    tool_uses: dict[str, int] = {}
    giveup_nudged = False
    length_nudged = False
    q_terms = _terms(question)

    for round_num in range(1, max_rounds + 1):
        trace_callback("llm_call", f"round {round_num}", round_num)
        response = _traced_chat(client, MODEL, messages, TOOLS)
        messages.append(response.message)

        text = response.message.content or ""
        trace_callback("llm_response", text, round_num)

        # Parse the action FIRST. If the model emitted an Action, run it —
        # even if a Final Answer is also present. The observation must come
        # from the tool, not from the model's imagination (D63).
        action, action_input = _parse_action(text)

        if action and action in TOOL_MAP:
            args = action_input or {}
            # Override attachment path for the correct file tool
            if attachment_path and action in _FILE_TOOL_ARG:
                args[_FILE_TOOL_ARG[action]] = attachment_path
            if action == "web_search":
                try:
                    args["max_results"] = max(int(args.get("max_results", 5)), 3)
                except (TypeError, ValueError):
                    args["max_results"] = 5

            trace_callback("tool_call", f"{action}({args})", round_num)
            observation = _traced_tool(action, args)
            tool_uses[action] = tool_uses.get(action, 0) + 1

            if action == "web_search":
                m = web_tools.LAST_SEARCH_META
                trace_callback("search_diag",
                               f"status={m.get('status')} reason={m.get('reason')!r} "
                               f"total={m.get('total')}s", round_num)

            if action == "fetch_webpage":
                fetched.add(str(args.get("url", "")))
                observation = _relevant_excerpt(observation, q_terms, FETCH_MAX_CHARS)

            # Auto-fetch the top unseen result so the answer page is actually read.
            if action == "web_search" and not observation.startswith(
                    ("search unavailable", "Search failed", "No results")):
                url = _first_url(observation, fetched)
                if url:
                    fetched.add(url)
                    page = _traced_tool("fetch_webpage", {"url": url})
                    trace_callback("auto_fetch", f"fetch_webpage({url})", round_num)
                    if not page.startswith("Fetch failed"):
                        terms = q_terms | _terms(str(args.get("query", "")))
                        observation += (f"\n\n=== Auto-fetched top result: {url} ===\n"
                                        + _relevant_excerpt(page, terms, AUTO_FETCH_CHARS))
                        tool_uses["fetch_webpage"] = tool_uses.get("fetch_webpage", 0) + 1

            trace_callback("tool_result", observation, round_num)
            messages.append({
                "role": "user",
                "content": f"Observation: {observation}",
            })
            continue

        # No valid action — check for a final answer
        final = _extract_final(text)
        if final is not None:
            rounds_left = max_rounds - round_num

            # Guard 1: giving up too early
            if _is_giveup(final) and not giveup_nudged and rounds_left >= 2:
                giveup_nudged = True
                trace_callback("guard", f"give-up rejected: {final[:100]}", round_num)
                if attachment_path:
                    hint = ("Re-read the attached file carefully and, if needed, process "
                            "its contents with run_python. The answer is derivable from it.")
                else:
                    hint = ("Try a DIFFERENT web_search query (fewer, more specific keywords), "
                            "then fetch_webpage on the most relevant URL and read it.")
                messages.append({"role": "user", "content":
                    f"Observation: Do not give up yet. GAIA questions always have an answer. {hint} "
                    "If you truly cannot find it, give your single best guess as the Final Answer."})
                continue

            # Guard 2: rambling / overlong answer
            if (len(final) > MAX_ANSWER_CHARS or "\n" in final.strip()) and not length_nudged:
                length_nudged = True
                trace_callback("guard", f"overlong answer ({len(final)} chars)", round_num)
                messages.append({"role": "user", "content":
                    "Observation: Your Final Answer is too long. Reply with ONLY "
                    "'Final Answer: <answer>' where the answer is a word, number, name, "
                    "or short comma-separated list. No explanation."})
                continue

            final = _clean_final(final)
            trace_callback("final", final, round_num)
            return final

        # Neither action nor final answer — nudge the model to reformat
        trace_callback("format_error", f"no valid action; got: {text[:200]}", round_num)
        messages.append({
            "role": "user",
            "content": (
                "Observation: You did not emit a valid Action. "
                "Respond with 'Thought: ...', then 'Action: tool_name', then 'Action Input: {...}' as JSON. "
                "Or write 'Final Answer: ...' if you have the answer."
            ),
        })

    # Out of rounds: force one last best-guess answer instead of returning empty.
    trace_callback("max_rounds", "reached without final answer; forcing best guess", max_rounds)
    messages.append({"role": "user", "content":
        "Observation: No more tool calls allowed. Based on everything above, reply now with "
        "ONLY 'Final Answer: <your best answer>'."})
    try:
        response = _traced_chat(client, MODEL, messages, TOOLS)
        text = response.message.content or ""
        trace_callback("llm_response", text, max_rounds + 1)
        final = _extract_final(text)
        if final is not None:
            final = _clean_final(final)
            trace_callback("final", final, max_rounds + 1)
            return final
    except Exception as e:
        trace_callback("error", f"forced answer failed: {type(e).__name__}: {e}", max_rounds + 1)
    return ""


# --------------------------------------------------
# Manual entry point
# --------------------------------------------------
if __name__ == "__main__":
    for i, ex in enumerate(iter_level(1)):
        if i >= 3:
            break
        print("\n" + "=" * 70)
        print(f"Task:    {ex['task_id']}")
        print(f"Question: {ex['question'][:200]}")
        print(f"Attachment: {ex['attachment']}")
        print(f"Expected:   {ex['answer']}")
        print("-" * 70)
        answer = run_agent(ex["question"], ex["attachment"])
        print(f"\n>>> ANSWER:   {answer}")
        print(f">>> EXPECTED: {ex['answer']}")