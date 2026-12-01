# find_search_questions.py
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

from tools.data_loader import iter_level


# Keywords that strongly suggest a question needs web search
SEARCH_KEYWORDS = [
    "wikipedia", "who ", "what year", "which year", "when did", "when was",
    "how many", "what is the name", "what was the", "what does",
    "according to", "published", "released", "founded", "born", "died",
    "author", "paper", "article", "journal", "book", "novel",
    "ceo", "president", "prime minister", "director", "album", "song",
    "film", "movie", "series", "episode", "character",
]

def looks_like_search_question(question: str) -> bool:
    q = question.lower()
    return any(kw in q for kw in SEARCH_KEYWORDS)

def main(n: int = 10):
    found = []
    for ex in iter_level(1):
        # Skip tasks that have an attachment — we want pure search tasks
        if ex.get("attachment"):
            continue
        if not looks_like_search_question(ex["question"]):
            continue
        found.append(ex)
        if len(found) >= n:
            break

    if not found:
        print("No search-like questions found.")
        return

    print(f"Found {len(found)} search-related questions from Level 1 validation:\n")
    for i, ex in enumerate(found, 1):
        print("=" * 70)
        print(f"[{i}] task_id: {ex['task_id']}")
        print(f"    expected: {ex['answer']!r}")
        print(f"    question: {ex['question']}")
        print()

if __name__ == "__main__":
    main(10)