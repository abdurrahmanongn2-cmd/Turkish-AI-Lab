import torch
import torch.nn as nn
import torch.optim as optim

# Tekrarlanabilir sonuçlar
torch.manual_seed(42)

# Eğitim verileri: XOR problemi
X = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])

y = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0]
])

# Sinir ağı mimarisi
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.layers(x)

# Modeli oluştur
model = NeuralNetwork()

# Hata fonksiyonu ve optimizasyon
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.03)

# Eğitim
for epoch in range(5000):
    predictions = model(X)
    loss = criterion(predictions, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 1000 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")

# Test
print("\nModel tahminleri:")

with torch.no_grad():
    for sample in X:
        result = model(sample.unsqueeze(0)).item()
        print(f"{sample.tolist()} -> {result:.4f}")

# Kaydet
torch.save(model.state_dict(), "models/neural_network.pth")

print("\nSinir ağı başarıyla eğitildi!")
