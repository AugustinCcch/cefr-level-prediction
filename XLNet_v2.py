# xlnet_cefr_train_infer.py
import os
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

from transformers import (
    AutoTokenizer,
    XLNetForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)

# ---------------------------
# Reproducibility & device
# ---------------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ---------------------------
# Data loading
# ---------------------------
train_df = pd.read_csv("X_y_train.csv")  # expects columns: text, level
assert {"text", "level"}.issubset(train_df.columns), "X_y_train.csv must have 'text' and 'level' columns"

# Stratified split to keep label balance; seed for reproducibility
train_part, eval_part = train_test_split(
    train_df, test_size=0.2, stratify=train_df["level"], random_state=SEED
)

# Optional: drop exact duplicate texts to reduce leakage risk (keep first)
train_part = train_part.drop_duplicates(subset=["text"]).reset_index(drop=True)
eval_part  = eval_part.drop_duplicates(subset=["text"]).reset_index(drop=True)

# ---------------------------
# Labels & tokenizer
# ---------------------------
tokenizer = AutoTokenizer.from_pretrained("xlnet-base-cased")
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(train_part["level"])
y_eval  = label_encoder.transform(eval_part["level"])

NUM_LABELS = len(label_encoder.classes_)
MAX_LENGTH = 128

# ---------------------------
# Datasets
# ---------------------------
class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,  # no padding here; collator will pad dynamically
        )
        enc["labels"] = int(self.labels[idx])
        return enc

class InferenceDataset(torch.utils.data.Dataset):
    def __init__(self, texts, tokenizer, max_length=128):
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
        )

train_ds = TextDataset(train_part["text"], y_train, tokenizer, MAX_LENGTH)
eval_ds  = TextDataset(eval_part["text"],  y_eval,  tokenizer, MAX_LENGTH)

# ---------------------------
# Model
# ---------------------------
model = XLNetForSequenceClassification.from_pretrained(
    "xlnet-base-cased",
    num_labels=NUM_LABELS,
)

# ---------------------------
# Metrics
# ---------------------------
def compute_metrics(eval_pred):
    predictions = getattr(eval_pred, "predictions", eval_pred[0])
    labels = getattr(eval_pred, "label_ids", eval_pred[1])
    preds = predictions.argmax(-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }

# ---------------------------
# TrainingArguments
# ---------------------------
args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    learning_rate=5e-5,
    weight_decay=0.01,
    warmup_ratio=0.06,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_steps=25,
    load_best_model_at_end=True,
    metric_for_best_model="f1_weighted",
    greater_is_better=True,
    fp16=torch.cuda.is_available(),
    seed=SEED,
)

collator = DataCollatorWithPadding(tokenizer=tokenizer)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    data_collator=collator,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

# ---------------------------
# Train
# ---------------------------
trainer.train()
metrics = trainer.evaluate()
print("Eval metrics:", metrics)

# ---------------------------
# Predict on test data
# ---------------------------
if os.path.exists("X_test.csv"):
    test_df = pd.read_csv("X_test.csv")  # expects column: text
    assert "text" in test_df.columns, "X_test.csv must have a 'text' column"

    test_ds = InferenceDataset(test_df["text"], tokenizer, MAX_LENGTH)
    pred = trainer.predict(test_ds)
    pred_labels = pred.predictions.argmax(-1)
    decoded = label_encoder.inverse_transform(pred_labels)

    sub = pd.DataFrame({"Id": test_df.index, "level": decoded})
    sub.to_csv("XLNet_submission.csv", index=False)
    print("Saved: XLNet_submission.csv")

np.save("label_classes.npy", label_encoder.classes_)
print("Saved: label_classes.npy")
