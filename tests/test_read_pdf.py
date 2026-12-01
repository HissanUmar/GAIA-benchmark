import sys, os

# Resolve project root (tests/ -> ..)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import ollama
from tools.pdf_tools import read_pdf

from config import OLLAMA_HOST, MODEL


# --------------------------------------------------
# Config
# --------------------------------------------------
MODEL = "qwen3:4b-instruct-2507-q4_K_M"

PDF_REL_PATH = "data/2023/validation/67e8878b-5cef-4375-804e-e6291fdbe78a.pdf"
PDF_PATH = os.path.join(PROJECT_ROOT, PDF_REL_PATH)

# QUESTION = (
#     "The attached PDF lists accommodations in the resort community of Seahorse Island. "
#     "Which type of accommodation has a higher average rating in Seahorse Island? "
#     f"The PDF file is at: {PDF_REL_PATH}"
# )
EXPECTED = "Hotels"

# The agent knows the attached file from the GAIA example
KNOWN_PDF_PATH = "data/2023/validation/67e8878b-5cef-4375-804e-e6291fdbe78a.pdf"

QUESTION = (
    "The attached PDF lists accommodations in the resort community of Seahorse Island. "
    "Which type of accommodation has a higher average rating in Seahorse Island?"
)  # no path in the prompt



# --------------------------------------------------
# Test 2 (run first): does read_pdf extract the PDF?
# --------------------------------------------------
def test_read_pdf_extraction() -> bool:
    print("\n" + "=" * 60)
    print("TEST: read_pdf extraction")
    print("=" * 60)

    if not os.path.exists(PDF_PATH):
        print(f"[FAIL] PDF not found at: {PDF_PATH}")
        return False

    print(f"PDF: {PDF_PATH}")
    print(f"Size: {os.path.getsize(PDF_PATH)} bytes")

    content = read_pdf(PDF_PATH)

    print(f"\nExtracted length: {len(content)} chars")
    print("=== First 1500 chars ===")
    print(content[:1500])
    print("\n=== Last 300 chars ===")
    print(content[-300:])

    has_hotel = "hotel" in content.lower()
    has_rental = "rental" in content.lower()
    is_ocr = "--- Page" in content

    print("\n--- Checks ---")
    print(f"Contains 'hotel':  {has_hotel}")
    print(f"Contains 'rental': {has_rental}")
    print(f"OCR path used:     {is_ocr}")

    if len(content) < 100:
        print("[FAIL] Extraction returned near-empty content.")
        return False
    if not (has_hotel or has_rental):
        print("[FAIL] Neither 'hotel' nor 'rental' found — content may be garbage.")
        return False

    print("[PASS] Extraction looks usable.")
    return True

# --------------------------------------------------
# Test 1 (run second): does the model call read_pdf?
# --------------------------------------------------
def test_model_tool_selection() -> bool:
    print("\n" + "=" * 60)
    print("TEST: model tool selection")
    print("=" * 60)

    client = ollama.Client(host=OLLAMA_HOST)
    TOOLS = [read_pdf]
    TOOL_MAP = {"read_pdf": read_pdf}

    messages = [{"role": "user", "content": QUESTION}]
    called_pdf_tool = False

    for round_num in range(4):
        print(f"\n--- Round {round_num + 1} ---")
        response = client.chat(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )
        messages.append(response.message)

        # No tool calls -> final answer
        if not response.message.tool_calls:
            print("[Final Answer]")
            print(response.message.content)
            break

        # Execute each tool call, overriding the path for read_pdf
        for tc in response.message.tool_calls:
            fn_name = tc.function.name
            fn_args = tc.function.arguments
            print(f"  Tool call: {fn_name} | Args: {fn_args}")

            if fn_name == "read_pdf":
                called_pdf_tool = True
                fn_args["pdf_path"] = KNOWN_PDF_PATH  # override model's path

            fn = TOOL_MAP.get(fn_name)
            result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
            print(f"  Tool result (first 200 chars): {str(result)[:200]}...")
            messages.append({
                "role": "tool",
                "tool_name": fn_name,
                "content": str(result),
            })

    print("\n--- Checks ---")
    print(f"Model called read_pdf: {called_pdf_tool}")
    if not called_pdf_tool:
        print("[FAIL] Model did not call read_pdf.")
        return False

    print("[PASS] Model invoked the PDF tool.")
    return True

# --------------------------------------------------
# Runner
# --------------------------------------------------
if __name__ == "__main__":
    extraction_ok = test_read_pdf_extraction()

    if not extraction_ok:
        print("\n[SKIP] Extraction failed — skipping tool-selection test.")
    else:
        test_model_tool_selection()