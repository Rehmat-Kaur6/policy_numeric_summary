"""
Fine-tunes BERT-base-uncased on annotated policy text to extract metrics and values.
Uses standard HuggingFace Trainer API best practice.
"""

import json
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import DataCollatorForTokenClassification, TrainingArguments, Trainer
import numpy as np

with open("data/label_map.json") as f:
    label_map = json.load(f)

label2id = {k: int(v) for k, v in label_map["label2id"].items()}
id2label = {int(k): v for k, v in label_map["id2label"].items()}

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

train_dataset = load_from_disk("data/train_tokenized")
val_dataset = load_from_disk("data/val_tokenized")

model = AutoModelForTokenClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id
)

data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=2)
    
    true_preds = []
    true_labels = []
    
    for pred, label in zip(predictions, labels):
        for p, l in zip(pred, label):
            if l != -100:
                true_preds.append(id2label[p])
                true_labels.append(id2label[l])
    
    correct = sum(p == l for p, l in zip(true_preds, true_labels))
    total = len(true_labels)
    
    return {"accuracy": correct / total if total > 0 else 0}

training_args = TrainingArguments(
    output_dir="models/bert-ner",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=1e-5,  
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=5, 
    weight_decay=0.01,
    logging_steps=50,
    save_total_limit=2,
    load_best_model_at_end=True,
    no_cuda=True  
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

print("Started training")
trainer.train()

trainer.save_model("models/bert-ner-final")

print("Training complete")