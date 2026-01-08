"""
Tokenizes pre-annotated text using BERT tokenize. matches tokens with BIO labels.
Follows HuggingFace token classification tutorial https://huggingface.co/docs/transformers/tasks/token_classification
"""

import json
from datasets import load_from_disk
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

train_dataset = load_from_disk("data/train")
val_dataset = load_from_disk("data/val")

def tokenize_and_align(examples):
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=512
    )
    
    labels = []
    for i, label in enumerate(examples["tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        label_ids = []
        previous_word_idx = None
        
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        
        labels.append(label_ids)
    
    tokenized["labels"] = labels
    return tokenized

train_tokenized = train_dataset.map(
    tokenize_and_align,
    batched=True,
    remove_columns=train_dataset.column_names
)

val_tokenized = val_dataset.map(
    tokenize_and_align,
    batched=True,
    remove_columns=val_dataset.column_names
)

train_tokenized.save_to_disk("data/train_tokenized")
val_tokenized.save_to_disk("data/val_tokenized")

print(f"Tokenized {len(train_tokenized)} train examples")
print(f"Tokenized {len(val_tokenized)} val examples")