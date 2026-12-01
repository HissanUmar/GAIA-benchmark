import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import ollama
from config import OLLAMA_HOST, MODEL
from tools.audio_tools import transcribe_audio

# ---- Config: point to a real audio file ----
AUDIO_REL_PATH = "data/2023/validation/1f975693-876d-457b-a649-393859e79bf3.mp3"   # adjust
AUDIO_PATH = os.path.join(PROJECT_ROOT, AUDIO_REL_PATH)


# --------------------------------------------------
# Test 1: direct transcription (does the tool work?)
# --------------------------------------------------
def test_direct_transcription() -> bool:
    print("\n" + "=" * 60)
    print("TEST 1: direct transcription")
    print("=" * 60)
    print(f"Audio: {AUDIO_PATH}")
    print(f"Exists: {os.path.exists(AUDIO_PATH)}\n")

    if not os.path.exists(AUDIO_PATH):
        print("[FAIL] Audio file not found.")
        return False

    text = transcribe_audio(AUDIO_PATH)
    print(f"Length: {len(text)} chars")
    print(f"First 500 chars:\n{text[:500]}\n")

    if text.startswith("Transcription failed") or text.startswith("File not found"):
        print("[FAIL] Tool returned an error.")
        return False
    if len(text.strip()) < 10:
        print("[FAIL] Transcription is suspiciously short.")
        return False

    print("[PASS] Direct transcription produced text.")
    return True


# --------------------------------------------------
# Test 2: model tool selection (does qwen3 call transcribe_audio?)
# --------------------------------------------------
def test_model_tool_selection() -> bool:
    print("\n" + "=" * 60)
    print("TEST 2: model tool selection")
    print("=" * 60)

    client = ollama.Client(host=OLLAMA_HOST)
    TOOLS = [transcribe_audio]
    TOOL_MAP = {"transcribe_audio": transcribe_audio}

    # The question refers to "the attached audio", without giving the path.
    # The agent overrides audio_path with the known-good path, per D22 pattern.
    QUESTION = (
        "The attached audio file contains a spoken question or request. "
        "Listen to it and answer based on its content."
    )

    messages = [{"role": "user", "content": QUESTION}]
    tool_called = False

    for round_num in range(4):
        print(f"\n--- Round {round_num + 1} ---")
        response = client.chat(model=MODEL, messages=messages, tools=TOOLS)
        messages.append(response.message)

        if not response.message.tool_calls:
            print("[Final Answer]")
            print(response.message.content)
            break

        for tc in response.message.tool_calls:
            fn_name = tc.function.name
            fn_args = tc.function.arguments
            print(f"  Tool call: {fn_name} | Args: {fn_args}")

            if fn_name == "transcribe_audio":
                tool_called = True
                fn_args["audio_path"] = AUDIO_PATH   # override model's path

            fn = TOOL_MAP.get(fn_name)
            result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
            print(f"  Tool result (first 300): {str(result)[:300]}")
            messages.append({"role": "tool", "tool_name": fn_name, "content": str(result)})

    print("\n--- Checks ---")
    print(f"Model called transcribe_audio: {tool_called}")
    if not tool_called:
        print("[FAIL] Model did not call the audio tool.")
        return False

    print("[PASS] Model invoked transcribe_audio.")
    return True


if __name__ == "__main__":
    ok = test_direct_transcription()
    if not ok:
        print("\n[SKIP] Direct transcription failed — skipping tool-selection test.")
    else:
        test_model_tool_selection()