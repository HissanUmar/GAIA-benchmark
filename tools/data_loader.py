import os
import pandas as pd

DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
VALIDATION_DIR = os.path.join(DATA_ROOT, "2023", "validation")

_LEVEL_FILES = {
    1: "metadata.level1.parquet",
    2: "metadata.level2.parquet",
    3: "metadata.level3.parquet",
}

def load_level(level: int) -> pd.DataFrame:
    if level not in _LEVEL_FILES:
        raise ValueError(f"level must be 1, 2, or 3, got {level}")
    path = os.path.join(VALIDATION_DIR, _LEVEL_FILES[level])
    if not os.path.exists(path):
        raise FileNotFoundError(f"Metadata not found: {path}")
    return pd.read_parquet(path)


def resolve_attachment(row, base_dir: str = DATA_ROOT) -> str | None:
    fp = row.get("file_path")
    if not fp or (isinstance(fp, float) and pd.isna(fp)):
        return None
    return os.path.join(base_dir, fp)

def iter_level(level: int):
    df = load_level(level)
    for _, row in df.iterrows():
        yield {
            "task_id": row["task_id"],
            "question": row["Question"],
            "answer": row.get("Final answer"),
            "level": row.get("Level"),
            "attachment": resolve_attachment(row, DATA_ROOT),
            "file_name": row.get("file_name"),
        }