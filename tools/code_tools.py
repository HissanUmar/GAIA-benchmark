import subprocess, sys, tempfile, os

TIMEOUT_SECONDS = 30
MAX_OUTPUT_CHARS = 4000

_RUNNER = r"""
import ast, sys, traceback
src = open(sys.argv[1], 'r', encoding='utf-8').read()
try:
    tree = ast.parse(src)
except SyntaxError:
    traceback.print_exc()
    sys.exit(1)

if tree.body and isinstance(tree.body[-1], ast.Expr):
    last = ast.Expression(tree.body.pop().value)
    try:
        exec(compile(tree, '<user>', 'exec'), globals())
        result = eval(compile(last, '<user>', 'eval'), globals())
        print(result)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
else:
    try:
        exec(compile(tree, '<user>', 'exec'), globals())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
"""

def run_python(code: str) -> str:
    """Execute Python code and return stdout + stderr + exit code.
    The value of the last expression is printed automatically.

    Args:
        code: Python code to execute.
    """
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            user_file = os.path.join(tmpdir, "user_code.py")
            with open(user_file, "w", encoding="utf-8") as f:
                f.write(code)

            result = subprocess.run(
                [sys.executable, "-c", _RUNNER, user_file],
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
                cwd=tmpdir,
            )

        parts = []
        if result.stdout.strip():
            parts.append(f"STDOUT:\n{result.stdout.strip()}")
        if result.stderr.strip():
            parts.append(f"STDERR:\n{result.stderr.strip()}")
        parts.append(f"EXIT CODE: {result.returncode}")
        output = "\n\n".join(parts)

        if len(output) > MAX_OUTPUT_CHARS:
            output = output[:MAX_OUTPUT_CHARS] + f"\n... (truncated, {len(output)} chars total)"
        return output

    except subprocess.TimeoutExpired:
        return f"ERROR: Code execution timed out after {TIMEOUT_SECONDS}s."
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"