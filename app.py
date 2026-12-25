from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "reviews.csv"

st.set_page_config(
    page_title="SEZGİN AI — Türkçe Duygu Analizi",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
      --ink: #edf3ff;
      --muted: #9ba9c4;
      --line: rgba(151, 174, 220, .16);
      --panel: rgba(16, 27, 49, .78);
      --cyan: #64e5d3;
      --violet: #9b8cff;
    }
    .stApp {
      background:
        radial-gradient(ellipse at 12% 0%, rgba(59, 100, 180, .22), transparent 34%),
        radial-gradient(ellipse at 92% 14%, rgba(89, 65, 170, .20), transparent 30%),
        linear-gradient(160deg, #080f1d 0%, #0b1425 48%, #0a1020 100%);
      color: var(--ink);
      font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { max-width: 1120px; padding: 2.1rem 2rem 2.5rem; }
    h1, h2, h3, p, label { font-family: 'DM Sans', sans-serif; }
    .topline {
      display:flex; align-items:center; justify-content:space-between;
      margin-bottom:2.3rem; gap:1rem;
    }
    .brand { display:flex; align-items:center; gap:.8rem; }
    .brand-icon {
      width:46px; height:46px; display:grid; place-items:center;
      border-radius:15px; font-size:1.35rem;
      background:linear-gradient(140deg,#5de2d0,#8276ff);
      box-shadow:0 8px 30px rgba(87, 132, 255, .28);
    }
    .brand-title {
      font-family:'Space Grotesk',sans-serif; font-weight:700;
      letter-spacing:-.06em; font-size:1.35rem; color:#f5f7ff;
    }
    .brand-title span { color:#7fe6d9; }
    .top-pill {
      border:1px solid rgba(111, 224, 207, .25);
      background:rgba(58, 187, 166, .08); color:#9af0df;
      border-radius:999px; padding:.45rem .8rem; font-size:.76rem;
      letter-spacing:.04em; font-weight:700;
    }
    .hero {
      position:relative; overflow:hidden; padding:3.1rem 3.2rem;
      border:1px solid var(--line); border-radius:28px;
      background:
        radial-gradient(circle at 84% 20%, rgba(116, 103, 255, .22), transparent 28%),
        radial-gradient(circle at 72% 100%, rgba(68, 215, 194, .12), transparent 34%),
        linear-gradient(120deg, rgba(20, 36, 65, .96), rgba(16, 25, 49, .91));
      box-shadow:0 24px 80px rgba(0,0,0,.20);
      margin-bottom:2rem;
    }
    .hero-kicker {
      color:#83e8dc; font-size:.74rem; font-weight:800;
      letter-spacing:.19em; text-transform:uppercase; margin-bottom:1rem;
    }
    .hero h1 {
      color:#f4f7ff; font-family:'Space Grotesk',sans-serif;
      font-size:clamp(2.3rem,5vw,4.15rem); line-height:1.06;
      letter-spacing:-.065em; margin:0 0 1rem; max-width:720px;
    }
    .hero h1 span {
      background:linear-gradient(90deg,#77e8d7,#a89bff);
      -webkit-background-clip:text; background-clip:text; color:transparent;
    }
    .hero-copy { color:#b4c1d8; font-size:1.05rem; line-height:1.8; max-width:650px; }
    .hero-orb {
      position:absolute; width:190px; height:190px; border-radius:50%;
      border:1px solid rgba(132, 154, 255, .18); right:7%; top:18%;
      box-shadow:0 0 0 24px rgba(132,154,255,.025), 0 0 0 50px rgba(132,154,255,.02);
      pointer-events:none;
    }
    .section-head { margin:2rem 0 1rem; }
    .section-kicker { color:#7edfd2; font-size:.72rem; font-weight:800; letter-spacing:.16em; }
    .section-title {
      color:#f0f4ff; font-family:'Space Grotesk',sans-serif;
      font-size:1.55rem; letter-spacing:-.045em; font-weight:700; margin-top:.25rem;
    }
    .section-desc { color:#9ba9c4; font-size:.92rem; margin-top:.25rem; }
    div[data-testid="stTextArea"] textarea {
      background:rgba(10, 19, 36, .92) !important;
      color:#f2f6ff !important; border:1px solid rgba(137, 160, 211, .25) !important;
      border-radius:18px !important; padding:1.1rem 1.2rem !important;
      font-size:1rem !important; line-height:1.7 !important;
      box-shadow:inset 0 1px 0 rgba(255,255,255,.025);
    }
    div[data-testid="stTextArea"] textarea:focus {
      border-color:#67dccc !important;
      box-shadow:0 0 0 3px rgba(103,220,204,.10) !important;
    }
    div[data-testid="stTextArea"] label { color:#c6d2e8 !important; font-weight:600; }
    .stButton > button {
      border-radius:12px !important; border:1px solid rgba(139,161,210,.20) !important;
      background:rgba(29,43,70,.76) !important; color:#dce7fa !important;
      font-weight:600 !important; transition:all .2s ease !important;
    }
    .stButton > button:hover {
      border-color:rgba(103,220,204,.6) !important;
      background:rgba(38,67,83,.9) !important; color:#fff !important;
      transform:translateY(-1px);
    }
    div[data-testid="stFormSubmitButton"] button {
      min-height:3.2rem; border:0 !important; border-radius:13px !important;
      color:#071521 !important; font-weight:800 !important; font-size:1rem !important;
      background:linear-gradient(100deg,#72e6d5,#9a91ff) !important;
      box-shadow:0 10px 30px rgba(92, 190, 190, .18);
    }
    div[data-testid="stFormSubmitButton"] button:hover { filter:brightness(1.06); }
    .result-shell {
      border:1px solid rgba(139,161,210,.18); border-radius:22px;
      background:linear-gradient(145deg,rgba(19,32,56,.96),rgba(13,23,42,.96));
      padding:1.5rem 1.6rem; margin-top:1.4rem;
      box-shadow:0 18px 55px rgba(0,0,0,.18);
    }
    .result-label { color:#9eacc7; font-size:.75rem; font-weight:800; letter-spacing:.15em; }
    .result-value {
      font-family:'Space Grotesk',sans-serif; color:#f5f7ff;
      font-size:2rem; font-weight:700; letter-spacing:-.05em; margin:.45rem 0 .35rem;
    }
    .result-note { color:#a9b7d0; font-size:.9rem; line-height:1.6; }
    .score-card, .advice-card {
      border:1px solid rgba(139,161,210,.16); border-radius:18px;
      background:rgba(15,27,48,.78); padding:1.25rem 1.35rem;
      height:100%;
    }
    .score-heading { color:#e8efff; font-weight:700; margin-bottom:.8rem; }
    .score-row { display:flex; justify-content:space-between; color:#b7c4dc; font-size:.9rem; margin:.8rem 0 .35rem; }
    .score-track { height:7px; border-radius:99px; background:rgba(155,174,213,.13); overflow:hidden; }
    .score-fill { height:100%; border-radius:99px; background:linear-gradient(90deg,#65dfd0,#9c91ff); }
    .advice-title { color:#f2f5ff; font-size:1.1rem; font-weight:700; margin:.35rem 0 .6rem; }
    .advice-copy { color:#b4c1d8; font-size:.93rem; line-height:1.75; }
    .footer {
      border-top:1px solid rgba(139,161,210,.13); margin-top:3.2rem;
      padding-top:1.35rem; display:flex; justify-content:space-between;
      gap:1rem; flex-wrap:wrap; color:#8190ac; font-size:.82rem;
    }
    .footer strong { color:#cbd6ec; }
    .footer a { color:#83e5d7; text-decoration:none; }
    .stAlert { border-radius:14px; }
    @media (max-width: 700px) {
      .block-container { padding:1.2rem 1rem 2rem; }
      .hero { padding:2rem 1.4rem; border-radius:22px; }
      .hero-orb { right:-75px; top:25%; }
      .topline { margin-bottom:1.4rem; }
      .top-pill { font-size:.65rem; }
      .footer { flex-direction:column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LABELS = {
    "positive": ("Olumlu", "✦", "#62dec9"),
    "neutral": ("Nötr", "◈", "#f0c875"),
    "negative": ("Olumsuz", "✕", "#ff8294"),
}

ADVICE = {
    "positive": {
        "title": "Bu güzel enerjiyi koru.",
        "suggestion": (
            "Sana iyi gelen şeyleri fark etmeye çalış. Bugün seni mutlu eden "
            "bir şeyi not alabilir ve bu deneyimi sevdiklerinle paylaşabilirsin."
        ),
        "motivation": "Güzel anların kıymetini bil; küçük başarılar da ilerlemedir.",
    },
    "neutral": {
        "title": "Küçük bir adım belirle.",
        "suggestion": (
            "Cümlende belirgin bir olumlu veya olumsuz duygu öne çıkmıyor. "
            "İstersen bugün tamamlamak istediğin küçük ve gerçekçi bir hedef seç."
        ),
        "motivation": "Her gün büyük bir değişim yaşamak zorunda değilsin. İstikrarlı ilerle.",
    },
    "negative": {
        "title": "Kendine biraz zaman ayır.",
        "suggestion": (
            "Seni zorlayan konuyu acele etmeden düşün. Kısa bir yürüyüş, mola "
            "vermek veya güvendiğin biriyle konuşmak iyi gelebilir. Sorun devam "
            "ediyorsa destek istemekten çekinme."
        ),
        "motivation": "Zor bir gün, her şeyin kötü gideceği anlamına gelmez. Kendine karşı nazik ol.",
    },
}


@st.cache_resource(show_spinner="SEZGİN AI hazırlanıyor…")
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


# Header
st.markdown(
    """
    <div class="topline">
      <div class="brand">
        <div class="brand-icon">✳</div>
        <div class="brand-title">SEZGİN <span>AI</span></div>
      </div>
      <div class="top-pill">● TÜRKÇE DUYGU ANALİZİ</div>
    </div>
    <div class="hero">
      <div class="hero-orb"></div>
      <div class="hero-kicker">YAZ • KEŞFET • ANLA</div>
      <h1>Duygularını anlar.<br><span>Sana yol gösterir.</span></h1>
      <div class="hero-copy">
        Aklından geçenleri kendi kelimelerinle yaz. SEZGİN AI,
        metnindeki duygu tonunu analiz etsin ve sana küçük bir öneri sunsun.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model, _ = load_model()
except Exception as error:
    st.error(f"Model yüklenemedi: {error}")
    st.stop()

st.markdown(
    """
    <div class="section-head">
      <div class="section-kicker">01 / METNİNİ PAYLAŞ</div>
      <div class="section-title">Şu an ne hissediyorsun?</div>
      <div class="section-desc">Bir cümle ya da kısa bir paragraf yaz. Gerisini SEZGİN'e bırak.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "example_text" not in st.session_state:
    st.session_state.example_text = ""

st.markdown('<div style="color:#aab8d1;font-size:.83rem;font-weight:700;margin-bottom:.5rem">HIZLI ÖRNEKLER</div>', unsafe_allow_html=True)
example_cols = st.columns(3)
examples = [
    ("✦  Olumlu", "Bugün kendimi çok iyi ve enerjik hissediyorum."),
    ("◈  Nötr", "Bugün işlerimi tamamladım ve eve geldim."),
    ("✕  Olumsuz", "Ne yaptıysam hiçbir şey yolunda gitmedi."),
]
for col, (label, example) in zip(example_cols, examples):
    if col.button(label, use_container_width=True):
        st.session_state.example_text = example

with st.form("sentiment_form"):
    sentence = st.text_area(
        "Analiz edilecek metin",
        key="example_text",
        height=155,
        max_chars=1000,
        placeholder="Örneğin: Bugün uzun zamandır beklediğim haberi aldım ve çok mutlu oldum...",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("✧  DUYGUMU ANALİZ ET", type="primary", use_container_width=True)

if submitted:
    cleaned = sentence.strip()
    if not cleaned:
        st.warning("Analiz için önce bir cümle yazmalısın.")
    else:
        prediction = model.predict([cleaned])[0]
        scores = model.predict_proba([cleaned])[0]
        classes = model.named_steps["classifier"].classes_
        score_map = dict(zip(classes, scores))
        display, symbol, accent = LABELS[prediction]
        advice = ADVICE[prediction]

        st.markdown(
            f"""
            <div class="section-head">
              <div class="section-kicker">02 / ANALİZ TAMAMLANDI</div>
              <div class="section-title">Duygu sonucun</div>
            </div>
            <div class="result-shell">
              <div class="result-label">SEZGİN'İN TAHMİNİ</div>
              <div class="result-value" style="color:{accent}">{symbol} &nbsp;{display}</div>
              <div class="result-note">“{cleaned.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')}”</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        left, right = st.columns([1, 1], gap="large")
        with left:
            score_html = ['<div class="score-card"><div class="score-heading">Duygu dağılımı</div>']
            for key in ("positive", "neutral", "negative"):
                if key in score_map:
                    label, icon, color = LABELS[key]
                    value = float(score_map[key]) * 100
                    score_html.append(
                        f'<div class="score-row"><span>{icon} &nbsp;{label}</span><strong>{value:.1f}%</strong></div>'
                        f'<div class="score-track"><div class="score-fill" style="width:{value:.1f}%;background:{color}"></div></div>'
                    )
            score_html.append(
                '<p style="color:#8291ad;font-size:.75rem;line-height:1.6;margin:1rem 0 0">'
                'Bu yüzdeler modelin sınıflar için ürettiği skorları gösterir; kesin olasılık veya güven garantisi değildir.'
                '</p></div>'
            )
            st.markdown("\n".join(score_html), unsafe_allow_html=True)

        with right:
            st.markdown(
                f"""
                <div class="advice-card">
                  <div class="section-kicker">SANA KÜÇÜK BİR NOT</div>
                  <div class="advice-title">{advice['title']}</div>
                  <div class="advice-copy">{advice['suggestion']}</div>
                  <div style="height:1px;background:rgba(139,161,210,.15);margin:1rem 0"></div>
                  <div style="color:#85e2d5;font-size:.88rem;line-height:1.6">✧ &nbsp;{advice['motivation']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            "SEZGİN AI bir metin sınıflandırma aracıdır. İroni, alay, argo ve bağlam içeren "
            "cümlelerde yanılabilir. Öneriler geneldir; profesyonel danışmanlık yerine geçmez."
        )

st.markdown(
    """
    <div class="footer">
      <div><strong>SEZGİN AI</strong> &nbsp;·&nbsp; Türkçe yapay zekâ projesi</div>
      <div><a href="https://github.com/abdurrahmanongn2-cmd/Turkish-AI-Lab" target="_blank">GitHub kaynak kodu ↗</a></div>
      <div>prod by Abdurrahman Öngün</div>
    </div>
    """,
    unsafe_allow_html=True,
)
