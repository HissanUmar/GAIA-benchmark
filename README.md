# GAIA Agent — Local-First Agent for the GAIA Benchmark

An agent that solves GAIA benchmark questions by combining a remotely-hosted LLM (Ollama in Colab) with locally-executed tools for web search, PDF parsing, code execution, and audio transcription.

---

## What This Is

GAIA is a benchmark of 466 real-world questions that require multi-step reasoning, web browsing, file parsing, and tool use. Answers are short and exact-match scored. This project builds an agent to solve them.

The architecture is deliberately split:

- **LLM (reasoning + tool orchestration)** runs remotely in Colab via Ollama, exposed through a Cloudflare tunnel.
- **Tools (web search, PDF, code, audio)** run locally. The model proposes tool calls; local code executes them and feeds results back.

This keeps the remote endpoint minimal (text in, text out) and puts all file handling, computation, and preprocessing on the local machine.

---

## Architecture

```
                ┌──────────────────────────────┐
                │  Colab (GPU)                 │
                │  ┌────────────────────────┐  │
   HTTP  ──────►│  │ Ollama server          │  │
 /api/chat      │  │ - qwen3:4b (main)      │  │
                │  │ - glm-ocr (vision)     │  │
                │  └────────────────────────┘  │
                └──────────────────────────────┘
                       ▲
                       │ cloudflared tunnel
                       │
                ┌──────┴──────────────────────┐
                │  Local machine              │
                │  ┌────────────────────────┐ │
                │  │ agent loop             │ │
                │  │ - sends messages       │ │
                │  │ - receives tool_calls  │ │
                │  │ - executes tools       │ │
                │  │ - returns tool results │ │
                │  └────────────────────────┘ │
                │  ┌────────────────────────┐ │
                │  │ tools/                 │ │
                │  │ - web_search           │ │
                │  │ - fetch_webpage        │ │
                │  │ - read_pdf             │ │
                │  │ - run_python           │ │
                │  │ - transcribe_audio     │ │
                │  └────────────────────────┘ │
                └─────────────────────────────┘
```

The model never sees binary data. Audio is transcribed locally to text; PDFs are extracted locally to text; only text crosses the tunnel.

---

## Project Layout

```
GAIA-benchmark/
├── config.py                # centralized env-driven config
├── .env                     # local config (not committed)
├── .gitignore
├── requirements.txt
├── tools/
│   ├── __init__.py            # assembles TOOLS / TOOL_MAP
│   ├── web_tools.py           # web_search, fetch_webpage
│   ├── pdf_tools.py           # read_pdf (3-layer fallback)
│   ├── code_tools.py          # run_python (subprocess sandbox)
│   └── audio_tools.py         # transcribe_audio (faster-whisper)
├── tests/
│   ├── test_websearch.py
│   ├── test_read_pdf.py
│   ├── test_code_run.py
│   └── test_audio_transcribe.py
└── data/                    # GAIA dataset (not committed)
    └── 2023/
        └── validation/
            ├── metadata...
            └── <attachments>
```

---

## Setup

### 1. Install local dependencies

```bash
pip install -r requirements.txt
```

**System dependency:** `ffmpeg` must be on your PATH (used by `faster-whisper` to decode audio).

### 2. Configure `.env`

```env
OLLAMA_HOST=https://<your-tunnel>.trycloudflare.com
OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M
OLLAMA_OCR_MODEL=glm-ocr
```

`config.py` loads this once at import time. Every tool and test reads from `config`, never hardcodes the host or model name.

### 3. Start the Colab endpoint

Run the notebook cells that:

1. Install Ollama + cloudflared.
2. Start `ollama serve` with `OLLAMA_MAX_LOADED_MODELS=2` (allows `qwen3` and `glm-ocr` to co-reside).
3. Pull `qwen3:4b-instruct-2507-q4_K_M` and `glm-ocr`.
4. Start `cloudflared tunnel --url http://localhost:11434`.

Copy the printed `https://*.trycloudflare.com` URL into `.env`.

### 4. Download GAIA

The dataset lives under `data/`. Attachments must preserve their `file_path` layout so tools can resolve them.

---

## Tools

### `web_search(query, max_results)` / `fetch_webpage(url)`
DuckDuckGo search (via `ddgs`) and HTML-to-text extraction (via BeautifulSoup).

### `read_pdf(pdf_path)`
Three-layer fallback:
1. PyMuPDF fast text extraction.
2. pdfplumber tables + coordinate-based reordering for multi-column pages.
3. `glm-ocr` visual fallback for scanned/image PDFs (renders pages to images, calls the VLM).

### `run_python(code)`
Subprocess execution with a 30s timeout and a temp-dir working directory. The value of the last expression is auto-printed (REPL-style), so `17 ** 13` returns the answer without requiring `print()`. Output is capped at 4000 chars.

### `transcribe_audio(audio_path)`
Local speech-to-text via `faster-whisper` (`base` model, CPU, INT8). Model is lazy-loaded and cached on first call.

---

## Design Decisions

Key decisions are recorded as a numbered log; summaries:

| # | Decision |
|---|----------|
| D1 | Do not make the LLM natively understand voice/images. Use a preprocessing layer. |
| D2 | Colab endpoint accepts text only. No binary uploads. |
| D3 | Thin endpoint: orchestration and preprocessing stay local. |
| D6 | Tool priority: web > PDF/Excel > code > audio > image > video (deferred). |
| D7 | Plug-and-play tool registration via Ollama SDK's auto schema from type hints + docstrings. |
| D13/D15 | Docstring hints are ineffective on qwen3:4b. Model-side limitations are not prompt-fixable. |
| D16 | PDF three-layer strategy; VLM reserved as an independent tool. |
| D20 | Remove Docling; layers are PyMuPDF → pdfplumber → glm-ocr. |
| D21 | `ollama_host` is not a tool parameter. Host comes from env via `config.py`. |
| D22 | The agent supplies file paths from the GAIA example. The model never reproduces UUIDs. |
| D24 | Config centralized in `config.py`; no hardcoded hosts or model names anywhere. |
| D26 | `run_python` is a calculator, not a programming assistant. |
| D30 | `run_python` auto-prints the last expression (REPL behavior). |
| D31 | Trace pipeline: SQLite + Streamlit, self-built. Not LangSmith. |
| D32 | Audio: speech only, `faster-whisper base`/CPU/INT8, 120s timeout. |

---

## Known Limitations

- **qwen3:4b tool selection is unreliable.** It sometimes ignores explicit tool-use instructions, and will answer from memory when a tool fails. Mitigations (docstring hints) are ineffective; system-prompt guardrails are the next attempt; ultimately the model will need replacement for accuracy-critical runs.
- **`glm-ocr` requires `num_ctx=8192`.** The default 4096 causes crashes on image-heavy input.
- **`faster-whisper` needs `av<19`.** PyAV 19.x removed a parameter that faster-whisper 1.2.1 still passes.
- **Tunnel URL changes on Colab restart.** Update `.env`; no code changes needed (per D24).

---

## Testing

Each tool has a standalone test that can be run without the agent loop:

```bash
python -m tests.test_websearch
python -m tests.test_read_pdf
python -m tests.test_code_run
python -m tests.test_audio_transcribe
```

Tests that exercise the model require the Colab endpoint to be running and `OLLAMA_HOST` to be set in `.env`.

---

## Roadmap

- [x] Web search + fetch tools
- [x] PDF parsing (text + tables + OCR fallback)
- [x] Python code execution (REPL-style)
- [x] Audio transcription
- [ ] Consolidated agent loop (`agent.py`) with system prompt
- [ ] GAIA metadata loader
- [ ] Trace pipeline (SQLite + Streamlit)
- [ ] Small GAIA Level 1 evaluation run
- [ ] Model replacement decision (based on evaluation results)

---

## Notes & Licensing

- **Git Ignore:** Ensure `.env`, `data/`, `__pycache__/`, `*.sqlite`, and `.venv/` are listed in `.gitignore`.
- **License Note:** PyMuPDF is licensed under **AGPL**. If distributing this project as a product or hosted service, comply with AGPL terms or replace it with an alternative such as `pypdfium2`.