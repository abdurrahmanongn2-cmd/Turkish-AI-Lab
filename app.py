from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "reviews.csv"

st.set_page_config(
    page_title="Sezgin AI | Türkçe Duygu Analizi",
    page_icon="🧠",
    layout="centered",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
      .stApp {font-family: 'DM Sans', sans-serif;}
      .block-container {max-width: 850px; padding-top: 2.2rem; padding-bottom: 2.5rem;}
      .hero {
        position: relative; overflow: hidden; padding: 2rem;
        border: 1px solid rgba(128,145,255,.28); border-radius: 24px;
        margin-bottom: 1.5rem;
        background: radial-gradient(circle at 90% 10%, rgba(93,119,255,.22), transparent 34%),
                    linear-gradient(135deg, rgba(35,48,92,.10), rgba(80,180,170,.08));
      }
      .brand-row {display:flex; align-items:center; gap:13px; margin-bottom:1.1rem;}
      .brand-mark {
        width:48px; height:48px; border-radius:16px; display:flex;
        align-items:center; justify-content:center; font-size:25px;
        background:linear-gradient(135deg,#667eea,#36c5b4);
        box-shadow:0 8px 24px rgba(87,112,225,.25);
      }
      .brand-name {font-size:1.8rem; font-weight:800; letter-spacing:-.06em; line-height:1;}
      .brand-name span {color:#7189f5;}
      .eyebrow {font-size:.72rem; font-weight:700; letter-spacing:.16em; opacity:.68;}
      .hero h2 {font-size:clamp(1.55rem,4vw,2.25rem); letter-spacing:-.045em; margin:.5rem 0;}
      .muted {opacity:.72; font-size:.94rem;}
      .section-label {font-weight:700; letter-spacing:-.02em;}
      .footer {
        text-align:center; padding:1.2rem .5rem .2rem; opacity:.72;
        font-size:.86rem; line-height:1.8;
      }
      .footer strong {opacity:1; color:inherit;}
      div[data-testid="stMetric"] {background:rgba(128,128,128,.08);
        border:1px solid rgba(128,128,128,.18); padding:14px; border-radius:14px;}
      div.stButton > button, div.stFormSubmitButton > button {border-radius:12px;}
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


@st.cache_resource(show_spinner="Sezgin AI hazırlanıyor…")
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
      <div class="brand-row">
        <div class="brand-mark">🧠</div>
        <div>
          <div class="brand-name">SEZGİN <span>AI</span></div>
          <div class="eyebrow">TÜRKÇE YAPAY ZEKÂ</div>
        </div>
      </div>
      <h2>Duygularını anlar. Sana yol gösterir.</h2>
      <p class="muted">Aklından geçenleri yaz. Sezgin AI, cümlendeki duyguyu
      analiz etsin ve sana küçük bir öneri sunsun.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model, _ = load_model()
except Exception as error:
    st.error(f"Model yüklenemedi: {error}")
    st.stop()

st.markdown('<div class="section-label">✍️ Metnini analiz et</div>', unsafe_allow_html=True)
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
        placeholder="Bugün neler hissediyorsun? Buraya yaz…",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button(
        "✨ Duygumu keşfet", type="primary", use_container_width=True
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
    <div class="footer">
      <strong>SEZGİN AI</strong><br>
      Abdurrahman Öngün tarafından geliştirilmiştir.<br>
      <a href="https://github.com/abdurrahmanongn2-cmd/Turkish-AI-Lab"
      target="_blank">Kaynak kodunu GitHub'da incele ↗</a>
    </div>
    """,
    unsafe_allow_html=True,
)
