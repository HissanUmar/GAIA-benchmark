# config.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.environ.get("MODEL", "qwen3:4b-instruct-2507-q4_K_M")
OCR_MODEL = os.environ.get("OLLAMA_OCR_MODEL", "glm-ocr")


def _warmup_ocr() -> None:
    """Load glm-ocr into VRAM so the first OCR call doesn't time out."""
    try:
        r = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OCR_MODEL,
                "prompt": "hi",
                "stream": False,
                "options": {"num_ctx": 8192},
                "keep_alive": "10m",
            },
            timeout=120,
        )
        r.raise_for_status()
        print(f"[config] glm-ocr warmed up ({len(r.text)} bytes response)")
    except Exception as e:
        # Do not swallow silently — the model will time out later if this failed.
        print(f"[config] glm-ocr warmup failed: {type(e).__name__}: {e}")


# Warm up ONLY when actually running the agent, not on every import
# (e.g., a test importing `MODEL` shouldn't trigger a 120s HTTP call).
if os.environ.get("WARMUP_OCR", "1") == "1":
    _warmup_ocr()


# LangSmith tracing — SDK reads these from os.environ directly.
LANGSMITH_TRACING = os.environ.get("LANGSMITH_TRACING", "false")
LANGSMITH_API_KEY = os.environ.get("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT = os.environ.get("LANGSMITH_PROJECT", "GAIA-Agent")

os.environ.setdefault("LANGSMITH_TRACING", LANGSMITH_TRACING)
os.environ.setdefault("LANGSMITH_API_KEY", LANGSMITH_API_KEY)
os.environ.setdefault("LANGSMITH_PROJECT", LANGSMITH_PROJECT)