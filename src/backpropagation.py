import numpy as np

np.random.seed(42)

# XOR eğitim verileri
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)

# Aktivasyon fonksiyonları
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Ağırlıklar ve bias
W1 = np.random.randn(2, 8)
b1 = np.zeros((1, 8))

W2 = np.random.randn(8, 1)
b2 = np.zeros((1, 1))

learning_rate = 0.5

# Eğitim
for epoch in range(20000):

    # Forward propagation
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)

    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    # Hata
    error = a2 - y
    loss = np.mean(error ** 2)

    # Backpropagation
    delta2 = error * sigmoid_derivative(a2)
    delta1 = (delta2 @ W2.T) * sigmoid_derivative(a1)

    # Gradyanlar
    dW2 = a1.T @ delta2 / len(X)
    db2 = np.mean(delta2, axis=0, keepdims=True)

    dW1 = X.T @ delta1 / len(X)
    db1 = np.mean(delta1, axis=0, keepdims=True)

    # Ağırlıkları güncelle
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if (epoch + 1) % 4000 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss:.6f}")

print("\nModel tahminleri:")
print(a2.round(4))

np.savez(
    "models/manual_neural_network.npz",
    W1=W1, b1=b1, W2=W2, b2=b2
)

print("\nKendi sinir ağımız başarıyla kaydedildi!")
