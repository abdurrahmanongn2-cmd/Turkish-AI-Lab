from pathlib import Path

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PATH = ROOT / "data" / "reviews.csv"
OUTPUT_PATH = ROOT / "data" / "expanded_reviews.csv"
DATASET_ID = "maydogan/Turkish_SentimentAnalysis_TRSAv1"

LABEL_MAP = {
    "positive": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "olumlu": "positive",
    "olumsuz": "negative",
    "nötr": "neutral",
    "notr": "neutral",
}


def clean_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    frame = frame[["text", "label"]].copy()
    frame["text"] = frame["text"].fillna("").astype(str).str.strip()
    frame["label"] = (
        frame["label"].fillna("").astype(str).str.strip().str.lower()
    )
    frame["label"] = frame["label"].map(LABEL_MAP)
    frame = frame[(frame["text"] != "") & frame["label"].notna()]
    frame["source"] = source
    return frame


def main():
    print("Mevcut yerel veri seti okunuyor...")
    local = pd.read_csv(LOCAL_PATH)
    local = clean_frame(local, "local")

    print(f"Hugging Face veri seti indiriliyor: {DATASET_ID}")
    remote = load_dataset(DATASET_ID, split="train").to_pandas()
    remote = remote.rename(columns={"review": "text", "score": "label"})
    remote = clean_frame(remote, "TRSAv1")

    combined = pd.concat([local, remote], ignore_index=True)
    combined["dedupe_key"] = (
        combined["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    )
    before = len(combined)
    combined = combined.drop_duplicates(subset=["dedupe_key"], keep="first")
    combined = combined.drop(columns=["dedupe_key"])
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined[["text", "label", "source"]].to_csv(
        OUTPUT_PATH, index=False, encoding="utf-8"
    )

    print("\nVeri hazırlama tamamlandı.")
    print(f"Yerel örnek: {len(local):,}")
    print(f"TRSAv1 örnek: {len(remote):,}")
    print(f"Tekilleştirme öncesi: {before:,}")
    print(f"Son veri seti: {len(combined):,}")
    print("\nSınıf dağılımı:")
    print(combined["label"].value_counts())
    print(f"\nDosya: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
