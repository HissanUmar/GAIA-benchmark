from tools.data_loader import iter_level

for i, ex in enumerate(iter_level(1)):
    if i >= 3:
        break
    print(ex["task_id"], "|", ex["question"][:80])
    print("  attachment:", ex["attachment"])