import ollama

# --------------------------------------------------
# 1. Import your existing tool(s)
# --------------------------------------------------
from tools.web_tools import web_search, TOOLS, TOOL_MAP  # adjust path to your actual module

# --------------------------------------------------
# 2. Configure client (your cloudflared URL)
# --------------------------------------------------
client = ollama.Client(host="https://isp-plans-gnu-cargo.trycloudflare.com/")

# --------------------------------------------------
# 3. Agent loop
# --------------------------------------------------
def run_agent(user_query: str, max_rounds: int = 5):
    messages = [{"role": "user", "content": user_query}]

    for round_num in range(max_rounds):
        print(f"\n--- Round {round_num + 1} ---")
        response = client.chat(
            model="qwen3:4b-instruct-2507-q4_K_M",
            messages=messages,
            tools=TOOLS,
        )
        messages.append(response.message)

        if not response.message.tool_calls:
            print("\n[Final Answer]")
            print(response.message.content)
            return response.message.content

        for tc in response.message.tool_calls:
            fn_name = tc.function.name
            fn_args = tc.function.arguments
            print(f"  Tool call: {fn_name} | Args: {fn_args}")

            fn = TOOL_MAP.get(fn_name)
            result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"

            print(f"  Tool result (truncated): {str(result)[:200]}...")
            messages.append({
                "role": "tool",
                "tool_name": fn_name,
                "content": str(result),
            })

    print("\n[Max rounds reached without final answer]")
    return None

# --------------------------------------------------
# 4. Run a sample question
# --------------------------------------------------
if __name__ == "__main__":
    sample_question = (
        "Who is the current CEO of the company that developed the Transformer architecture? "
        "Answer with just the name."
    )
    print(f"Question: {sample_question}\n")
    run_agent(sample_question)