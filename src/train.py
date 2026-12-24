import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# 1. Verileri yükle
from pathlib import Path\n\nROOT = Path(__file__).resolve().parents[1]\nEXPANDED_PATH = ROOT / "data" / "expanded_reviews.csv"\nLOCAL_PATH = ROOT / "data" / "reviews.csv"\nDATA_PATH = EXPANDED_PATH if EXPANDED_PATH.exists() else LOCAL_PATH\ndata = pd.read_csv(DATA_PATH)

data = data.dropna(subset=["text", "label"])
data["text"] = data["text"].astype(str).str.strip()\ndata["label"] = data["label"].astype(str).str.strip().str.lower()\ndata = data[(data["text"] != "") & data["label"].isin(["negative", "neutral", "positive"])]\ndata = data.drop_duplicates(subset=["text"])\nprint("Kullanılan dosya:", DATA_PATH)

print("Toplam veri:", len(data))
print("\nSınıf dağılımı:")
print(data["label"].value_counts())

# 2. Eğitim ve test verilerine ayır
X_train, X_test, y_train, y_test = train_test_split(
    data["text"],
    data["label"],
    test_size=0.25,
    random_state=42,
    stratify=data["label"]
)

# 3. Kelime ve karakter özelliklerini birleştir
features = FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("char", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True
    ))
])

# 4. Model oluştur
model = Pipeline([
    ("features", features),
    ("classifier", LogisticRegression(
        max_iter=2000,
        C=2.0,
        class_weight="balanced"
    ))
])

# 5. Eğit
print("\nModel eğitiliyor...")
model.fit(X_train, y_train)

# 6. Test et
predictions = model.predict(X_test)

print("\nDoğruluk:", accuracy_score(y_test, predictions))
print("Macro F1:", f1_score(y_test, predictions, average="macro"))

print("\nSınıflandırma raporu:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nKarışıklık matrisi:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=["negative", "neutral", "positive"]
))

# 7. Modeli kaydet
with open("models/sentiment_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel başarıyla kaydedildi!")
