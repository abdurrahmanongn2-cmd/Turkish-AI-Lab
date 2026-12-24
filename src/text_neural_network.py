import re
import pickle
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

torch.manual_seed(42)

# 1. Verileri yükle
data = pd.read_csv("data/reviews.csv")

X_train, X_test, y_train, y_test = train_test_split(
    data["text"],
    data["label"],
    test_size=0.30,
    random_state=42,
    stratify=data["label"]
)

labels = ["negative", "neutral", "positive"]
label_to_id = {label: i for i, label in enumerate(labels)}

# 2. Metinleri kelimelere ayır
def tokenize(text):
    return re.findall(
        r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+",
        text.lower()
    )

# 3. Kelime sözlüğü oluştur
vocab = {"<PAD>": 0, "<UNK>": 1}

for sentence in X_train:
    for word in tokenize(sentence):
        if word not in vocab:
            vocab[word] = len(vocab)

MAX_LEN = 20

def encode(sentence):
    words = tokenize(sentence)
    ids = [vocab.get(word, 1) for word in words]
    ids = ids[:MAX_LEN]
    ids += [0] * (MAX_LEN - len(ids))
    return ids

X_train_tensor = torch.tensor(
    [encode(s) for s in X_train], dtype=torch.long
)

X_test_tensor = torch.tensor(
    [encode(s) for s in X_test], dtype=torch.long
)

y_train_tensor = torch.tensor(
    [label_to_id[v] for v in y_train], dtype=torch.long
)

y_test_tensor = torch.tensor(
    [label_to_id[v] for v in y_test], dtype=torch.long
)

# 4. Sinir ağımız
class TurkishNeuralNetwork(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, 32, padding_idx=0
        )

        self.network = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3)
        )

    def forward(self, x):
        embedded = self.embedding(x)

        mask = (x != 0).unsqueeze(-1)
        summed = (embedded * mask).sum(dim=1)

        counts = mask.sum(dim=1).clamp(min=1)
        averaged = summed / counts

        return self.network(averaged)

# 5. Modeli hazırla
model = TurkishNeuralNetwork(len(vocab))

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 6. Eğitim
print("Türkçe sinir ağı eğitiliyor...")

for epoch in range(200):

    model.train()

    predictions = model(X_train_tensor)
    loss = criterion(predictions, y_train_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 40 == 0:
        print(
            f"Epoch {epoch+1}/200 | "
            f"Loss: {loss.item():.4f}"
        )

# 7. Test
model.eval()

with torch.no_grad():
    outputs = model(X_test_tensor)
    predicted = outputs.argmax(dim=1)

accuracy = accuracy_score(
    y_test_tensor.numpy(),
    predicted.numpy()
)

print("\nTest doğruluğu:", accuracy)
print("\nSınıflandırma raporu:")

print(classification_report(
    y_test_tensor.numpy(),
    predicted.numpy(),
    target_names=labels,
    zero_division=0
))

# 8. Modeli kaydet
torch.save({
    "model_state": model.state_dict(),
    "vocab": vocab,
    "labels": labels,
    "max_len": MAX_LEN
}, "models/turkish_neural_network.pth")

print("\nTürkçe sinir ağı kaydedildi!")
