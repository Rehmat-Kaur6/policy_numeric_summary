"""
Splits manually annotated training data into train/validation sets, converts BIO tags to integer ID.
Creates label mapping and HuggingFace Dataset objects ready for tokenization.
"""

import json
import os
from sklearn.model_selection import train_test_split
from datasets import Dataset

os.makedirs("data", exist_ok=True)

with open("annotations/training_data.json", encoding="utf-8") as f:
    data = json.load(f)

if len(data) == 0:
    raise ValueError("No annotated data found")

print(f"{len(data)} annotated windows")

labels = set()
for item in data:
    labels.update(item["tags"])

label_list = sorted(list(labels))
label2id = {label: i for i, label in enumerate(label_list)}
id2label = {i: label for label, i in label2id.items()}

print(f"Labels: {label_list}")

train_data, val_data = train_test_split(data, test_size=0.15, random_state=42)

def prepare_example(item):
    return {
        "tokens": item["tokens"],
        "tags": [label2id[tag] for tag in item["tags"]]
    }

train_examples = [prepare_example(item) for item in train_data]
val_examples = [prepare_example(item) for item in val_data]

train_dataset = Dataset.from_list(train_examples)
val_dataset = Dataset.from_list(val_examples)

train_dataset.save_to_disk("data/train")
val_dataset.save_to_disk("data/val")

with open("data/label_map.json", "w") as f:
    json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)

print(f"Train: {len(train_dataset)} examples")
print(f"Val: {len(val_dataset)} examples")
print(f"Saved to data/")