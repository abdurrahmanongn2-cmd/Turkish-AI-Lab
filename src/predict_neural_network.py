import re
import torch
import torch.nn as nn

checkpoint = torch.load(
    "models/turkish_neural_network.pth",
    map_location="cpu",
    weights_only=False
)

vocab = checkpoint["vocab"]
labels = checkpoint["labels"]
max_len = checkpoint["max_len"]

def tokenize(text):
    return re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", text.lower())

def encode(sentence):
    words = tokenize(sentence)
    ids = [vocab.get(word, 1) for word in words]
    ids = ids[:max_len]
    ids += [0] * (max_len - len(ids))
    return ids

class TurkishNeuralNetwork(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=0)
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

model = TurkishNeuralNetwork(len(vocab))
model.load_state_dict(checkpoint["model_state"])
model.eval()

print("Türkçe AI hazır! Çıkmak için q yaz.")

while True:
    sentence = input("\nCümle: ")

    if sentence.lower() == "q":
        break

    x = torch.tensor([encode(sentence)])

    with torch.no_grad():
        output = model(x)
        probabilities = torch.softmax(output, dim=1)[0]

    prediction = probabilities.argmax().item()

    print("Tahmin:", labels[prediction])

    for i, label in enumerate(labels):
        print(f"{label}: %{probabilities[i].item() * 100:.2f}")



