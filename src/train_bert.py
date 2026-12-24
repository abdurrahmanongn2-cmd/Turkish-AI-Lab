import os
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Tekrarlanabilir sonuçlar
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

MODEL_NAME = "dbmdz/bert-base-turkish-cased"
MODEL_DIR = "models/bert_sentiment"

labels = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

# Cihaz seçimi
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Kullanılan cihaz:", device)

# Veriyi oku
df = pd.read_csv("data/reviews.csv")
df = df.dropna(subset=["text", "label"])
df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df = df[df["label"].isin(labels)]
df = df.drop_duplicates(subset=["text"])

df["label_id"] = df["label"].map(labels)

print("Toplam veri:", len(df))
print(df["label"].value_counts())

# Eğitim ve test ayrımı
X_train, X_test, y_train, y_test = train_test_split(
    df["text"].tolist(),
    df["label_id"].tolist(),
    test_size=0.20,
    random_state=SEED,
    stratify=df["label_id"]
)

# Tokenizer
print("\nBERTurk indiriliyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class SentimentDataset(Dataset):
    def __init__(self, texts, targets):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": self.targets[index]
        }

train_dataset = SentimentDataset(X_train, y_train)
test_dataset = SentimentDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset, batch_size=8, shuffle=True
)

test_loader = DataLoader(
    test_dataset, batch_size=8
)

# Sınıflandırma modeli
print("\nBERT sınıflandırma modeli yükleniyor...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label={v: k for k, v in labels.items()},
    label2id=labels
)

model.to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)

# Eğitim
EPOCHS = 3

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for batch in train_loader:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)

        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        "Ortalama eğitim kaybı:",
        round(total_loss / len(train_loader), 4)
    )

# Test
print("\nModel test ediliyor...")
model.eval()

all_predictions = []
all_targets = []

with torch.no_grad():
    for batch in test_loader:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(**batch)
        predictions = torch.argmax(outputs.logits, dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_targets.extend(batch["labels"].cpu().tolist())

print("\nAccuracy:", accuracy_score(all_targets, all_predictions))
print("Macro F1:", f1_score(
    all_targets, all_predictions, average="macro"
))

print("\nSınıflandırma raporu:")
print(classification_report(
    all_targets,
    all_predictions,
    labels=[0, 1, 2],
    target_names=["negative", "neutral", "positive"],
    zero_division=0
))

# Modeli kaydet
os.makedirs(MODEL_DIR, exist_ok=True)
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)

print("\nBERT modeli başarıyla kaydedildi:", MODEL_DIR)
