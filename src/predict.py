import pickle

with open("models/sentiment_model.pkl", "rb") as file:
    model = pickle.load(file)

print("\nTURKISH AI LAB")
print("Çıkmak için q yaz.")

while True:
    text = input("\nBir cümle yaz: ").strip()

    if text.lower() == "q":
        print("Görüşürüz!")
        break

    if not text:
        print("Lütfen boş olmayan bir cümle yaz.")
        continue

    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]

    print("\nYapay zekânın tahmini:", prediction)

    for label, probability in zip(model.classes_, probabilities):
        print(f"{label}: %{probability * 100:.2f}")

    confidence = max(probabilities) * 100

    if confidence < 50:
        print("Uyarı: Model bu tahminden yeterince emin değil.")

