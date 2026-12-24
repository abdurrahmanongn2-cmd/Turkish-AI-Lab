from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "reviews.csv"

st.set_page_config(
    page_title="Turkish AI Lab | Duygu Analizi",
    page_icon="🇹🇷",
    layout="centered",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 850px; padding-top: 2.5rem; padding-bottom: 3rem;}
      .hero {padding: 1.6rem; border: 1px solid rgba(128,128,128,.25);
             border-radius: 18px; margin-bottom: 1.2rem;}
      .muted {opacity: .72; font-size: .94rem;}
      div[data-testid="stMetric"] {background: rgba(128,128,128,.08);
        border: 1px solid rgba(128,128,128,.18); padding: 14px; border-radius: 14px;}
    </style>
    """,
    unsafe_allow_html=True,
)

LABELS = {
    "positive": ("Olumlu", "🟢"),
    "neutral": ("Nötr", "🟡"),
    "negative": ("Olumsuz", "🔴"),
}

ADVICE = {
    "positive": {
        "title": "Bu güzel enerjiyi koru!",
        "suggestion": (
            "Sana iyi gelen şeyleri fark etmeye çalış. Bugün seni mutlu eden "
            "bir şeyi not alabilir ve bu deneyimi sevdiklerinle paylaşabilirsin."
        ),
        "motivation": "Güzel anların kıymetini bil; küçük başarılar da ilerlemedir. 🌟",
    },
    "neutral": {
        "title": "Küçük bir adım belirle.",
        "suggestion": (
            "Şu an belirgin bir olumlu veya olumsuz duygu görünmüyor. "
            "İstersen bugün tamamlamak istediğin küçük ve gerçekçi bir hedef seç."
        ),
        "motivation": "Her gün büyük bir değişim yaşamak zorunda değilsin. İstikrarlı ilerle. 💡",
    },
    "negative": {
        "title": "Kendine biraz zaman ayır.",
        "suggestion": (
            "Seni zorlayan konuyu acele etmeden düşün. Kısa bir yürüyüş, mola "
            "vermek veya güvendiğin biriyle konuşmak iyi gelebilir. Sorun devam "
            "ediyorsa destek istemekten çekinme."
        ),
        "motivation": "Zor bir gün, her şeyin kötü gideceği anlamına gelmez. Kendine karşı nazik ol. 💚",
    },
}


@st.cache_resource(show_spinner="Türkçe duygu modeli hazırlanıyor…")
def load_model():
    if not DATA_PATH.exists():
        raise FileNotFoundError("data/reviews.csv dosyası bulunamadı.")

    data = pd.read_csv(DATA_PATH)
    required = {"text", "label"}
    if not required.issubset(data.columns):
        raise ValueError("Veri dosyasında 'text' ve 'label' sütunları bulunmalı.")

    data = data.dropna(subset=["text", "label"]).copy()
    data["text"] = data["text"].astype(str).str.strip()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data = data[(data["text"] != "") & data["label"].isin(LABELS)]
    data = data.drop_duplicates(subset=["text"])

    if len(data) < 10 or data["label"].nunique() < 2:
        raise ValueError("Modeli eğitmek için yeterli ve çeşitli etiketli veri yok.")

    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), sublinear_tf=True
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
        )),
    ])

    model = Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            max_iter=2000, C=2.0, class_weight="balanced"
        )),
    ])
    model.fit(data["text"], data["label"])
    return model, len(data)


st.markdown(
    """
    <div class="hero">
      <div class="muted">AÇIK KAYNAK · TÜRKÇE NLP PROJESİ</div>
      <h1>🇹🇷 Turkish AI Lab</h1>
      <h3>Bir cümlenin duygusunu keşfet.</h3>
      <p class="muted">Türkçe metnini yaz. Makine öğrenmesi modelimiz
      cümleni olumlu, nötr veya olumsuz olarak sınıflandırsın.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model, sample_count = load_model()
except Exception as error:
    st.error(f"Model yüklenemedi: {error}")
    st.stop()

left, right = st.columns(2)
left.metric("Eğitim cümlesi", f"{sample_count}")
right.metric("Duygu sınıfı", "3")

st.subheader("Metnini analiz et")
if "example_text" not in st.session_state:
    st.session_state.example_text = ""

example_cols = st.columns(3)
examples = [
    ("Olumlu örnek", "Bugün harika bir gün geçiriyorum."),
    ("Nötr örnek", "Toplantı saat üçte başlayacak."),
    ("Olumsuz örnek", "Bu hizmetten hiç memnun kalmadım."),
]
for col, (label, example) in zip(example_cols, examples):
    if col.button(label, use_container_width=True):
        st.session_state.example_text = example

with st.form("sentiment_form"):
    sentence = st.text_area(
        "Türkçe cümlen",
        key="example_text",
        height=120,
        max_chars=1000,
        placeholder="Örn. Ürün beklediğimden çok daha iyi çıktı…",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button(
        "✨ Duyguyu analiz et", type="primary", use_container_width=True
    )

if submitted:
    cleaned = sentence.strip()
    if not cleaned:
        st.warning("Lütfen önce analiz edilecek bir cümle yaz.")
    else:
        prediction = model.predict([cleaned])[0]
        scores = model.predict_proba([cleaned])[0]
        classes = model.named_steps["classifier"].classes_
        score_map = dict(zip(classes, scores))

        title, emoji = LABELS[prediction]
        st.divider()
        st.subheader("Analiz sonucu")
        st.markdown(f"## {emoji} {title}")
        st.write(f"**Analiz edilen metin:** {cleaned}")
        st.caption("Aşağıdaki değerler model skorlarıdır; kesin olasılık veya güven garantisi değildir.")

        for label in ("positive", "neutral", "negative"):
            if label in score_map:
                display, icon = LABELS[label]
                score = float(score_map[label])
                st.write(f"{icon} **{display}**")
                st.progress(score, text=f"%{score * 100:.1f}")

        advice = ADVICE[prediction]
        st.divider()
        st.subheader("💡 Sana küçük bir önerimiz var")
        st.markdown(f"**{advice['title']}**")
        st.write(advice["suggestion"])
        st.info(f"✨ {advice['motivation']}")
        st.caption(
            "Bu öneriler duygu sınıfına göre hazırlanmış genel önerilerdir; "
            "kişisel veya profesyonel danışmanlık yerine geçmez."
        )

        st.warning("Model; ironi, alay, argo ve bağlam içeren cümlelerde yanılabilir.")

st.divider()
st.markdown(
    """
    <div class="muted">
      Eğitim ve araştırma amaçlı açık kaynak proje.
      <a href="https://github.com/abdurrahmanongn2-cmd/Turkish-AI-Lab"
      target="_blank">Kaynak kodunu GitHub'da incele ↗</a>
    </div>
    """,
    unsafe_allow_html=True,
)
