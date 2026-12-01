import os
from dotenv import load_dotenv
from datasets import load_dataset
from huggingface_hub import snapshot_download

load_dotenv()
GAIA_TOKEN = os.getenv("GAIA_TOKEN")

# 1. Download all raw repository files & attachments locally
data_dir = snapshot_download(
    repo_id="gaia-benchmark/GAIA",
    repo_type="dataset",
    token=GAIA_TOKEN
)

# 2. Load the full 2023_all dataset (contains 'validation' and 'test' splits)
dataset = load_dataset(data_dir, "2023_all")

# 3. Iterate over a specific split ('validation' has ground-truth answers; 'test' does not)
for example in dataset["validation"]:
    question = example["Question"]
    file_path = os.path.join(data_dir, example["file_path"]) if example["file_path"] else None
    print("Question:", question)
    print("Attachment:", file_path)
    print("-" * 40)
