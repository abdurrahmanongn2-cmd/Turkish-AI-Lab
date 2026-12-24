import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "models/bert_sentiment"

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Model yükleniyor...")
print("Cihaz:", device)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()

print("\nTürkçe BERT hazır!")
print("Çıkmak için q yaz.\n")

while True:
    text = input("Bir cümle yaz: ").strip()

    if text.lower() == "q":
        print("Görüşürüz!")
        break

    if not text:
        continue

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    prediction = torch.argmax(probabilities).item()
    label = model.config.id2label[prediction]

    print("\nTahmin:", label)

    for i, probability in enumerate(probabilities):
        class_name = model.config.id2label[i]
        print(f"{class_name}: %{probability.item() * 100:.2f}")

    print()
