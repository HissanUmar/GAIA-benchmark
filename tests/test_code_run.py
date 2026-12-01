import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import ollama
from config import OLLAMA_HOST, MODEL
from tools.code_tools import run_python

TOOLS = [run_python]
TOOL_MAP = {"run_python": run_python}

# A computation the model cannot do in its head reliably:
# 17^13 is a 16-digit number.
QUESTION = (
    "What is 17 raised to the power of 13? "
    "Give the exact integer. Use the run_python tool to compute it."
)
EXPECTED = str(17 ** 13)   # 9904578032905937

def run_agent(question: str, max_rounds: int = 4):
    client = ollama.Client(host=OLLAMA_HOST)
    messages = [{"role": "user", "content": question}]
    tool_called = False

    for round_num in range(max_rounds):
        print(f"\n--- Round {round_num + 1} ---")
        response = client.chat(model=MODEL, messages=messages, tools=TOOLS)
        messages.append(response.message)

        if not response.message.tool_calls:
            print("[Final Answer]")
            print(response.message.content)
            return response.message.content, tool_called

        for tc in response.message.tool_calls:
            fn_name = tc.function.name
            fn_args = tc.function.arguments
            print(f"  Tool call: {fn_name} | Args: {fn_args}")
            if fn_name == "run_python":
                tool_called = True
            fn = TOOL_MAP.get(fn_name)
            result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
            print(f"  Tool result: {str(result)[:300]}")
            messages.append({"role": "tool", "tool_name": fn_name, "content": str(result)})

    return None, tool_called

if __name__ == "__main__":
    print(f"Question: {QUESTION}")
    print(f"Expected: {EXPECTED}\n")

    answer, tool_called = run_agent(QUESTION)

    print("\n=== Summary ===")
    print(f"Tool called:      {tool_called}")
    print(f"Model answer:     {answer}")
    print(f"Expected answer:  {EXPECTED}")
    if answer and EXPECTED in answer.replace(",", ""):
        print("[PASS] Correct answer — computation succeeded.")
    elif tool_called:
        print("[PARTIAL] Tool was called, but final answer incorrect.")
    else:
        print("[FAIL] Tool not called; model computed mentally.")