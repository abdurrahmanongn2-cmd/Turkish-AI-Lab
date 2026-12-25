from pathlib import Path
import json
import html
import requests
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

# SEZGİN AI tema kontrolü
if "sezgin_light_theme" not in st.session_state:
    st.session_state.sezgin_light_theme = False

def toggle_sezgin_theme():
    st.session_state.sezgin_light_theme = not st.session_state.sezgin_light_theme

theme_col, _ = st.columns([1, 5])
with theme_col:
    theme_label = "🌙 Koyu temaya geç" if st.session_state.sezgin_light_theme else "☀️ Açık temaya geç"
    st.button(
        theme_label,
        key="sezgin_theme_button",
        use_container_width=True,
        on_click=toggle_sezgin_theme,
        help="SEZGİN AI görünümünü açık ve koyu tema arasında değiştirir.",
    )

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
      --ink: var(--text-color, #f7f5ff);
      --muted: var(--text-color, #c1c5e8);
      --line: color-mix(in srgb, var(--text-color, #c1c5e8) 22%, transparent);
      --panel: var(--secondary-background-color, rgba(25, 24, 62, .86));
      --cyan: #16cdb7;
      --violet: #9562ed;
    }
    .stApp {
      background:
        radial-gradient(ellipse at 8% 4%, rgba(0, 226, 255, .14), transparent 34%),
        radial-gradient(ellipse at 92% 12%, rgba(170, 65, 255, .16), transparent 32%),
        radial-gradient(ellipse at 52% 100%, rgba(255, 54, 160, .08), transparent 38%),
        var(--background-color, #101426);
      color: var(--text-color, var(--ink));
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
      background:linear-gradient(135deg,#24f0d0 0%,#5b8cff 52%,#d66bff 100%);
      box-shadow:0 8px 34px rgba(113, 92, 255, .48);
    }
    .brand-title {
      font-family:'Space Grotesk',sans-serif; font-weight:700;
      letter-spacing:-.06em; font-size:1.35rem; color:var(--text-color, #f5f7ff);
    }
    .brand-title span { color:#7fe6d9; }
    .top-pill {
      border:1px solid rgba(111, 224, 207, .25);
      background:rgba(20, 235, 205, .14); color:#8effe9;
      border-radius:999px; padding:.45rem .8rem; font-size:.76rem;
      letter-spacing:.04em; font-weight:700;
    }
    .hero {
      position:relative; overflow:hidden; padding:3.1rem 3.2rem;
      border:1px solid var(--line); border-radius:28px;
      background:
        radial-gradient(circle at 84% 18%, rgba(190, 78, 255, .34), transparent 30%),
        radial-gradient(circle at 72% 100%, rgba(0, 239, 214, .22), transparent 36%),
        radial-gradient(circle at 8% 0%, rgba(57, 130, 255, .24), transparent 38%),
        linear-gradient(120deg, rgba(24, 31, 77, .98), rgba(31, 20, 70, .96));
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
      background:linear-gradient(90deg,#35f4d5 0%,#64a1ff 48%,#e18aff 100%);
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
      color:var(--text-color, #f0f4ff); font-family:'Space Grotesk',sans-serif;
      font-size:1.55rem; letter-spacing:-.045em; font-weight:700; margin-top:.25rem;
    }
    .section-desc { color:#9ba9c4; font-size:.92rem; margin-top:.25rem; }
    div[data-testid="stTextArea"] textarea {
      background:var(--secondary-background-color, rgba(10, 19, 36, .92)) !important;
      color:var(--text-color, #f2f6ff) !important; border:1px solid var(--line) !important;
      border-radius:18px !important; padding:1.1rem 1.2rem !important;
      font-size:1rem !important; line-height:1.7 !important;
      box-shadow:inset 0 1px 0 rgba(255,255,255,.025);
    }
    div[data-testid="stTextArea"] textarea:focus {
      border-color:#67dccc !important;
      box-shadow:0 0 0 3px rgba(103,220,204,.10) !important;
    }
    div[data-testid="stTextArea"] label { color:var(--text-color, #c6d2e8) !important; font-weight:600; }
    .stButton > button {
      border-radius:12px !important; border:1px solid rgba(139,161,210,.20) !important;
      background:rgba(29,43,70,.76) !important; color:var(--text-color, #dce7fa) !important;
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
      background:linear-gradient(100deg,#27f0cf 0%,#6c8dff 52%,#d879ff 100%) !important;
      box-shadow:0 12px 34px rgba(125, 92, 255, .34);
    }
    div[data-testid="stFormSubmitButton"] button:hover { filter:brightness(1.06); }
    .result-shell {
      border:1px solid rgba(139,161,210,.18); border-radius:22px;
      background:var(--secondary-background-color, linear-gradient(145deg,rgba(34,35,91,.97),rgba(22,27,67,.97)));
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
      background:var(--secondary-background-color, linear-gradient(145deg,rgba(32,39,91,.88),rgba(30,25,76,.88))); padding:1.25rem 1.35rem;
      height:100%;
    }
    .score-heading { color:var(--text-color, #e8efff); font-weight:700; margin-bottom:.8rem; }
    .sentiment-score-card {
      min-height:112px; padding:1rem 1.1rem; border-radius:17px;
      border:1px solid rgba(139,161,210,.19);
      background:linear-gradient(145deg,rgba(32,39,75,.78),rgba(27,31,65,.78));
      box-shadow:0 10px 28px rgba(0,0,0,.10);
    }
    .sentiment-score-top { display:flex; justify-content:space-between; align-items:center; gap:.6rem; margin-bottom:1rem; }
    .sentiment-score-label { color:#c4cfe3; font-size:.92rem; font-weight:700; }
    .sentiment-score-value { color:#f4f6ff; font-family:'Space Grotesk',sans-serif; font-size:1.45rem; font-weight:700; letter-spacing:-.04em; white-space:nowrap; }
    .sentiment-score-value small { font-family:'DM Sans',sans-serif; font-size:.78rem; margin-left:2px; }
    .sentiment-score-track { height:9px; border-radius:99px; overflow:hidden; background:rgba(155,174,213,.16); }
    .sentiment-score-fill { height:100%; border-radius:99px; min-width:2px; }
    .score-row { display:flex; justify-content:space-between; color:#b7c4dc; font-size:.9rem; margin:.8rem 0 .35rem; }
    .score-track { height:7px; border-radius:99px; background:rgba(155,174,213,.13); overflow:hidden; }
    .score-fill { height:100%; border-radius:99px; background:linear-gradient(90deg,#25efd0 0%,#668dff 55%,#d27bff 100%); }
    .advice-title { color:var(--text-color, #f2f5ff); font-size:1.1rem; font-weight:700; margin:.35rem 0 .6rem; }
    .advice-copy { color:#b4c1d8; font-size:.93rem; line-height:1.75; }
    .recommendation-panel {
      position:relative; overflow:hidden; border:1px solid rgba(112,220,211,.24);
      border-radius:22px; padding:1.35rem 1.45rem; margin:.6rem 0 1rem;
      background:linear-gradient(135deg,rgba(24,54,77,.76),rgba(43,35,83,.78));
      box-shadow:0 14px 38px rgba(0,0,0,.13);
    }
    .recommendation-panel:before {
      content:""; position:absolute; width:150px; height:150px; right:-65px; top:-75px;
      border-radius:50%; background:rgba(41,222,199,.10); pointer-events:none;
    }
    .recommendation-eyebrow { color:#76dfd2; font-size:.7rem; font-weight:800; letter-spacing:.15em; }
    .recommendation-heading { color:#f3f6ff; font-family:'Space Grotesk',sans-serif; font-size:1.25rem; font-weight:700; margin:.45rem 0 .65rem; }
    .recommendation-body { color:#c0cbe0; font-size:.94rem; line-height:1.8; }
    .step-card {
      display:flex; align-items:flex-start; gap:.8rem; padding:.9rem 1rem;
      margin:.55rem 0; border:1px solid rgba(139,161,210,.17);
      border-radius:15px; background:rgba(255,255,255,.035);
    }
    .step-number {
      flex:0 0 30px; width:30px; height:30px; display:grid; place-items:center;
      border-radius:10px; color:#082a31; font-weight:800; font-size:.82rem;
      background:linear-gradient(135deg,#45e6cf,#8b9cff);
    }
    .step-text { color:#d5def0; font-size:.91rem; line-height:1.65; padding-top:.18rem; }
    .motivation-strip {
      border-left:3px solid #55d9ca; border-radius:0 14px 14px 0;
      background:rgba(47,196,181,.09); padding:1rem 1.1rem;
      color:#aeece3; font-size:.92rem; line-height:1.7; margin-top:.9rem;
    }
    .book-card {
      height:100%; min-height:245px; border:1px solid rgba(139,161,210,.2);
      border-radius:19px; padding:1.25rem; background:linear-gradient(145deg,rgba(38,48,91,.76),rgba(37,30,77,.8));
      box-shadow:0 12px 32px rgba(0,0,0,.11);
    }
    .book-number { color:#86e6db; font-size:.72rem; font-weight:800; letter-spacing:.14em; }
    .book-title { color:#f4f6ff; font-family:'Space Grotesk',sans-serif; font-size:1.18rem; font-weight:700; line-height:1.35; margin:.65rem 0 .3rem; }
    .book-author { color:#8de4d9; font-size:.86rem; font-weight:700; margin-bottom:.85rem; }
    .book-reason { color:#c0cbe0; font-size:.9rem; line-height:1.7; }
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

if st.session_state.sezgin_light_theme:
    st.markdown(
        """
        <style>
        .stApp {
          background:
            radial-gradient(ellipse at 8% 4%, rgba(0, 205, 190, .13), transparent 34%),
            radial-gradient(ellipse at 92% 12%, rgba(160, 100, 255, .13), transparent 32%),
            linear-gradient(145deg, #f4f7ff 0%, #edf3ff 52%, #fbf0ff 100%) !important;
          color: #202747 !important;
        }
        .hero {
          background:
            radial-gradient(circle at 84% 18%, rgba(190, 78, 255, .20), transparent 30%),
            radial-gradient(circle at 72% 100%, rgba(0, 190, 170, .16), transparent 36%),
            linear-gradient(120deg, #ffffff, #e9edff) !important;
          border-color: rgba(105, 116, 180, .24) !important;
          box-shadow: 0 24px 70px rgba(70, 82, 150, .12) !important;
        }
        .hero h1 { color: #202747 !important; }
        .hero-copy, .section-desc { color: #56617f !important; }
        .section-title { color: #202747 !important; }
        .section-kicker, .hero-kicker { color: #087f78 !important; }
        .top-pill { color: #087f78 !important; background: rgba(25, 190, 170, .12) !important; }
        div[data-testid="stTextArea"] textarea {
          background: #ffffff !important; color: #202747 !important;
          border-color: #cbd4ec !important;
        }
        div[data-testid="stTextArea"] label { color: #34405f !important; }
        .stButton > button {
          background: #ffffff !important; color: #273252 !important;
          border-color: #cbd4ec !important;
        }
        .stButton > button:hover { background: #e8f8f6 !important; color: #172746 !important; }
        .result-shell, .score-card, .advice-card {
          background: rgba(255,255,255,.94) !important;
          border-color: #d5dcef !important;
          box-shadow: 0 16px 45px rgba(70,82,150,.09) !important;
        }
        .result-label, .result-note, .score-row, .advice-copy {
          color: #56617f !important;
        }
        .result-value, .score-heading, .advice-title { color: #202747 !important; }
        .recommendation-panel, .book-card {
          background:linear-gradient(145deg,rgba(255,255,255,.98),rgba(239,245,255,.98)) !important;
          border-color:#d5dcef !important; box-shadow:0 14px 35px rgba(70,82,150,.08) !important;
        }
        .recommendation-heading, .book-title { color:#202747 !important; }
        .sentiment-score-card {
          background:linear-gradient(145deg,#ffffff,#f2f5ff) !important;
          border-color:#d5dcef !important; box-shadow:0 10px 26px rgba(70,82,150,.07) !important;
        }
        .sentiment-score-label { color:#53617e !important; }
        .sentiment-score-value { color:#202747 !important; }
        .sentiment-score-track { background:#e4e9f5 !important; }
        .recommendation-body, .step-text, .book-reason { color:#53617e !important; }
        .motivation-strip { color:#176f69 !important; background:rgba(35,184,166,.10) !important; }
        .footer { color: #66718e !important; border-color: #d7deef !important; }
        .footer strong { color: #303b5b !important; }
        .footer a { color: #087f78 !important; }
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
        "title": "Bu güzel enerjiyi büyüt ve koru.",
        "suggestion": (
            "Olumlu bir duygu taşıyan bir ifade kullandın. Bu hissin kaynağını "
            "fark etmek, onu günlük hayatında daha sık yaşayabilmene yardımcı olabilir."
        ),
        "steps": [
            "Bugün seni mutlu eden bir olayı veya başarıyı birkaç cümleyle not et.",
            "Sana iyi gelen bir kişiyle bu güzel anı paylaş.",
            "Enerjini uzun zamandır ertelediğin küçük bir hedefe yönlendir.",
            "Kendine kısa bir mola vererek bu anın tadını çıkar."
        ],
        "motivation": "Güzel anların kıymetini bil. Küçük mutluluklar da büyük bir güç verebilir.",
    },
    "neutral": {
        "title": "Kendine yeni bir yön belirle.",
        "suggestion": (
            "Metninde belirgin bir olumlu veya olumsuz duygu öne çıkmıyor. "
            "Bu, sakin ve dengeli bir ruh hâlini ya da yalnızca bilgi veren bir anlatımı "
            "yansıtıyor olabilir. İstersen bu zamanı küçük bir hedef belirlemek için kullan."
        ),
        "steps": [
            "Bugün tamamlayabileceğin tek ve gerçekçi bir hedef seç.",
            "Hedefini 10-15 dakikalık küçük bir başlangıca böl.",
            "Kısa bir yürüyüş veya sevdiğin bir etkinlikle zihnini tazele.",
            "Günün sonunda neleri tamamladığını gözden geçir."
        ],
        "motivation": "Her gün yoğun duygular yaşamak zorunda değilsin. İstikrarlı küçük adımlar da ilerlemedir.",
    },
    "negative": {
        "title": "Önce kendine iyi davran.",
        "suggestion": (
            "Metninde zorlayıcı veya olumsuz bir duygu tonu olabilir. Bunun tek başına "
            "bütün ruh hâlini ya da yaşadıklarını tanımlamadığını unutma. Şu an önemli "
            "olan, kendine yüklenmeden küçük ve destekleyici bir adım atmak."
        ),
        "steps": [
            "Biraz dur, yavaşça nefes al ve kendine kısa bir mola ver.",
            "Mümkünse kısa bir yürüyüş yap, su iç veya sakin bir ortamda dinlen.",
            "Seni zorlayan konuyu güvendiğin biriyle paylaşmayı düşün.",
            "Sorun uzun sürüyor veya günlük hayatını etkiliyorsa güvendiğin bir kişiden ya da uzmandan destek iste."
        ],
        "motivation": "Zor bir an, her şeyin kötü gideceği anlamına gelmez. Kendine karşı nazik ol; destek istemek güçlü bir adımdır.",
    },
}


# Cümledeki konuya göre seçilen, editör tarafından hazırlanmış kitap kataloğu.
# Anahtar kelimeler yalnızca öneri eşleştirmesi içindir; psikolojik teşhis değildir.
BOOK_CATALOG = [
    {
        "title": "Atomik Alışkanlıklar", "author": "James Clear",
        "keywords": ["ertele", "disiplin", "alışkanlık", "hedef", "çalış", "odak", "başla", "başaram", "üretken"],
        "reason": "Büyük hedefleri küçük ve sürdürülebilir alışkanlıklara dönüştürmeye odaklanır.",
        "why": "Cümlende hedef, çalışma veya bir şeyi sürdürmekte zorlanma teması öne çıktığı için."
    },
    {
        "title": "İnsanın Anlam Arayışı", "author": "Viktor E. Frankl",
        "keywords": ["anlam", "amaç", "boşluk", "umutsuz", "hayat", "yaşam", "zor", "kaybet", "gelecek"],
        "reason": "Zor koşullarda anlam ve kişisel tutum üzerine düşündüren bir eser.",
        "why": "Yazdıklarında hayatın yönü, anlamı veya zor bir dönemle baş etme teması sezildiği için."
    },
    {
        "title": "Duygusal Zekâ", "author": "Daniel Goleman",
        "keywords": ["öfke", "sinir", "duygu", "kızgın", "üzgün", "stres", "anla", "kontrol"],
        "reason": "Duyguları tanıma, anlama ve ilişkilerde yönetme konularını ele alır.",
        "why": "Cümlende duyguları tanıma ve yönetme konusu öne çıktığı için."
    },
    {
        "title": "Kusurların Hediyeleri", "author": "Brené Brown",
        "keywords": ["yetersiz", "özgüven", "kendimi", "beğen", "kıyas", "başkaları", "hata", "kusur", "utan"],
        "reason": "Kusursuz olma baskısı, kendini kabul etme ve cesaret üzerine odaklanır.",
        "why": "Kendine yönelik beklentiler ve kendini başkalarıyla kıyaslama teması bulunduğu için."
    },
    {
        "title": "Simyacı", "author": "Paulo Coelho",
        "keywords": ["kararsız", "gelece", "hayal", "hayalim", "yolumu", "seçim", "hedefim", "ne yapacağ"],
        "reason": "Hayallerin peşinden gitmek ve kendi yolunu aramak üzerine bir roman.",
        "why": "Cümlende gelecek, seçim yapma veya kendi yönünü bulma konusu öne çıktığı için."
    },
    {
        "title": "İnsan İlişkilerinde Kendini Açma", "author": "Sidney M. Jourard",
        "keywords": ["yalnız", "arkadaş", "ilişki", "aile", "konuşam", "anlaşıl", "iletişim", "insanlar"],
        "reason": "Kendini ifade etme ve kişiler arası yakınlık üzerine düşündürür.",
        "why": "Yazdıklarında iletişim, yakınlık veya anlaşılma ihtiyacı teması bulunduğu için."
    },
    {
        "title": "Mutluluk Tuzağı", "author": "Russ Harris",
        "keywords": ["kaygı", "endişe", "korku", "panik", "takıntı", "düşünceler", "rahatlayam", "gergin"],
        "reason": "Zor düşünce ve duygularla mücadele etmek yerine onlarla daha esnek ilişki kurmayı anlatır.",
        "why": "Cümlende kaygı, endişe veya zihnini meşgul eden düşünceler öne çıktığı için."
    },
    {
        "title": "Şükür Günlüğü", "author": "Janice Kaplan",
        "keywords": ["mutlu", "şükür", "minnet", "güzel", "başardım", "sevindim", "harika", "iyi ki"],
        "reason": "Günlük hayattaki olumlu ayrıntıları fark etme ve takdir etme pratiğine odaklanır.",
        "why": "Cümlende olumlu bir olay veya memnuniyet hissi öne çıktığı için."
    },
]


# Cümledeki yaşam konusunu duygu sınıfından bağımsız belirle.
TOPIC_RULES = {
    "exam": ["sınav", "vize", "final", "ders", "notum", "not alam", "ödev", "üniversite", "okul", "test"],
    "confidence": ["özgüven", "yetersiz", "başaram", "becerem", "kendime güven", "kendimi değersiz", "kıyas", "başkaları benden"],
    "future": ["gelecek", "kararsız", "hangi yolu", "ne yapacağ", "meslek", "kariyer", "hayatımın yönü", "seçim yap"],
    "loneliness": ["yalnız", "kimsem yok", "anlaşılm", "arkadaşım yok", "dışlan", "tek başıma", "sohbet edecek"],
    "relationship": ["sevgilim", "ilişkim", "ayrıld", "terk etti", "ailem", "annem", "babam", "arkadaşım", "tartışt"],
    "stress": ["stres", "kaygı", "endişe", "panik", "yetiştirem", "bunald", "çok yoruldum", "uyuyam"],
    "motivation": ["isteksiz", "motivasyon", "ertele", "başlayam", "üşen", "sıkıldım", "aynı şeyleri"],
    "success": ["başardım", "kazandım", "terfi", "mezun oldum", "kabul edildim", "başarı", "hedefime ulaştım"],
}

TOPIC_ADVICE = {
    "exam": {
        "title": "Bütün yükü aynı anda taşımaya çalışma.",
        "suggestion": "Sınav ve ders baskısı yaşıyor olabilirsin. Şu an tüm konuları bitirmeyi düşünmek yerine, en çok zorlandığın tek konuyu belirleyip küçük bir çalışma oturumu yap.",
        "steps": ["En çok zorlandığın konuyu tek cümleyle yaz.", "25 dakika yalnızca o konuya çalış; sonra 5 dakika ara ver.", "Çalışmanın sonunda kitaba bakmadan 3 soru çöz veya konuyu kendine anlat.", "Yanlışlarını başarısızlık değil, bir sonraki çalışma için yol haritası olarak kullan."],
        "motivation": "Bir sınav sonucu senin kapasitenin tamamını ölçmez."
    },
    "confidence": {
        "title": "Kendini tek bir ölçüte göre değerlendirme.",
        "suggestion": "Kendine güveninin sarsıldığını anlatıyorsun. Başkalarının ilerleyişiyle kendi başlangıç noktanı karşılaştırmak adil değil. Bugün kendi gelişimini gösterecek küçük ve somut bir kanıt bul.",
        "steps": ["Son bir ayda öğrendiğin veya daha iyi yaptığın bir şeyi yaz.", "Kendini kıyasladığın kişiden bir süreliğine uzaklaşıp kendi hedefini belirle.", "Yapabildiğin küçük bir işi tamamla ve bunu küçümseme.", "Seni sürekli değersiz hissettiren düşüncenin kanıtlarını ve karşı kanıtlarını ayrı ayrı yaz."],
        "motivation": "Değerin, bugün ne kadar başarılı olduğuna bağlı değil."
    },
    "future": {
        "title": "Şimdilik bütün hayatını değil, sıradaki adımı seç.",
        "suggestion": "Geleceğin belirsiz görünmesi karar vermeyi zorlaştırabilir. Kesin bir yaşam planı bulmak zorunda değilsin; seçenekleri küçük denemelerle tanımak daha gerçekçi olabilir.",
        "steps": ["Aklındaki iki seçeneği ve her birinin seni neden çektiğini yaz.", "Her seçenek için bu hafta yapabileceğin küçük bir araştırma veya deneme belirle.", "Güvendiğin ve o alanı tanıyan biriyle konuş.", "Karar için kendine bir tarih koy; o zamana kadar bilgi topla."],
        "motivation": "Yolunu bulmak için tüm yolu şimdiden görmek zorunda değilsin."
    },
    "loneliness": {
        "title": "Bağ kurmak için küçük bir kapı arala.",
        "suggestion": "Yalnız veya anlaşılmamış hissetmek ağır gelebilir. Büyük bir sosyal çevre kurmaya çalışmak yerine, iletişim kurabileceğin tek bir güvenilir kişiden başlamak daha kolay olabilir.",
        "steps": ["Aklına gelen güvendiğin bir kişiye kısa bir mesaj gönder.", "Konuşurken çözüm beklemeden nasıl hissettiğini açıkça söyle.", "İlgi duyduğun bir etkinlikte veya toplulukta küçük bir katılım hedefi koy.", "Bu duygu uzun sürüyor ve günlük hayatını etkiliyorsa destek almayı düşün."],
        "motivation": "Yakınlık, kalabalıkta değil güvenli ve samimi bağlarda büyür."
    },
    "relationship": {
        "title": "Önce neye ihtiyaç duyduğunu netleştir.",
        "suggestion": "Cümlende bir ilişki veya yakın çevre konusu öne çıkıyor. Hemen karşı tarafın ne düşündüğünü çözmeye çalışmak yerine, seni neyin incittiğini ve neye ihtiyaç duyduğunu belirlemek işe yarayabilir.",
        "steps": ["Seni rahatsız eden olayı yorum katmadan tarif et.", "Bu olayın sende oluşturduğu duyguyu ve ihtiyacını belirle.", "Uygun olduğunda suçlayıcı olmayan, açık bir dille konuş.", "Kendi sınırlarını ve karşılıklı saygı beklentini gözden geçir."],
        "motivation": "Sağlıklı iletişim, kendi ihtiyacını da karşı tarafı da duyabilmekle başlar."
    },
    "stress": {
        "title": "Zihnindeki yükü parçalara ayır.",
        "suggestion": "Kaygı veya yoğun baskı yaşadığında her şeyi aynı anda çözmeye çalışmak yükü artırabilir. Önce şu an kontrol edebileceğin tek noktayı ayır.",
        "steps": ["Aklını meşgul edenleri kâğıda dök.", "Kontrol edebildiklerinin yanına bir işaret koy.", "Bugün için yalnızca bir küçük adım seç.", "Uyku, dinlenme ve günlük düzenin belirgin biçimde bozuluyorsa güvendiğin birinden veya uzmandan destek al."],
        "motivation": "Her şeyi bugün çözmek zorunda değilsin."
    },
    "motivation": {
        "title": "Başlamak için istek gelmesini bekleme.",
        "suggestion": "Erteleme veya isteksizlik yaşıyor olabilirsin. Büyük bir hedef gözünde büyüyorsa, başlangıcı o kadar küçült ki yapmak için uzun bir hazırlık gerektirmesin.",
        "steps": ["Yapman gereken işi 5 dakikalık ilk adıma indir.", "Telefonunu ve dikkat dağıtıcıları kısa süreliğine uzaklaştır.", "Beş dakika sonunda devam edip etmeyeceğine yeniden karar ver.", "Tamamladığın küçük ilerlemeleri görünür biçimde işaretle."],
        "motivation": "Motivasyon bazen başlamadan önce değil, başladıktan sonra gelir."
    },
    "success": {
        "title": "Başarının sende bıraktığı şeyi fark et.",
        "suggestion": "Güzel bir gelişme yaşadığını anlatıyorsun. Bu başarının arkasındaki davranışları fark etmek, benzer sonuçları gelecekte de oluşturabilmene yardımcı olabilir.",
        "steps": ["Bu sonuca ulaşmanda etkili olan iki davranışı yaz.", "Bu başarıyı değer verdiğin biriyle paylaş.", "Kendine küçük ve anlamlı bir kutlama yap.", "Bir sonraki hedefini belirlemeden önce bu anın tadını çıkar."],
        "motivation": "Başarını fark etmek, bir sonraki adımın için sağlam bir temel oluşturur."
    }
}

TOPIC_BOOKS = {
    "exam": ["Atomik Alışkanlıklar", "Duygusal Zekâ"],
    "confidence": ["Kusurların Hediyeleri", "Mutluluk Tuzağı"],
    "future": ["Simyacı", "İnsanın Anlam Arayışı"],
    "loneliness": ["İnsan İlişkilerinde Kendini Açma", "Duygusal Zekâ"],
    "relationship": ["İnsan İlişkilerinde Kendini Açma", "Duygusal Zekâ"],
    "stress": ["Mutluluk Tuzağı", "Duygusal Zekâ"],
    "motivation": ["Atomik Alışkanlıklar", "İnsanın Anlam Arayışı"],
    "success": ["Atomik Alışkanlıklar", "Şükür Günlüğü"],
}

def detect_topic(sentence):
    normalized = sentence.casefold()
    scores = {
        topic: sum(1 for keyword in keywords if keyword in normalized)
        for topic, keywords in TOPIC_RULES.items()
    }
    best_topic = max(scores, key=scores.get)
    return best_topic if scores[best_topic] > 0 else None


def recommend_books(sentence, sentiment, limit=2, topic=None):
    normalized = sentence.casefold()
    ranked = []
    for index, book in enumerate(BOOK_CATALOG):
        score = sum(1 for word in book["keywords"] if word in normalized)
        if score:
            ranked.append((score, index, book))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected = [item[2] for item in ranked[:limit]]
    if topic in TOPIC_BOOKS:
        topic_titles = TOPIC_BOOKS[topic]
        selected = [next(book for book in BOOK_CATALOG if book["title"] == title)
                    for title in topic_titles if any(book["title"] == title for book in BOOK_CATALOG)]

    if len(selected) < limit:
        fallback = {
            "positive": ["Şükür Günlüğü", "Atomik Alışkanlıklar"],
            "neutral": ["Atomik Alışkanlıklar", "Simyacı"],
            "negative": ["Mutluluk Tuzağı", "Kusurların Hediyeleri"],
        }.get(sentiment, [])
        for title in fallback:
            match = next((book for book in BOOK_CATALOG if book["title"] == title), None)
            if match and match not in selected:
                selected.append(match)
            if len(selected) >= limit:
                break
    return selected



def generate_personalized_guidance(sentence, sentiment):
    """Metni yalnızca onay sonrası Neon AI Gateway'e gönderir; ham metni kaydetmez."""
    try:
        token = st.secrets["NEON_AI_GATEWAY_TOKEN"]
        base_url = st.secrets["NEON_AI_GATEWAY_BASE_URL"].rstrip("/")
    except Exception:
        return None, "AI bağlantı bilgileri henüz eklenmemiş."

    catalog = [
        {"title": book["title"], "author": book["author"], "reason": book["reason"]}
        for book in BOOK_CATALOG
    ]
    prompt = f"""
Sen SEZGİN AI için Türkçe, dikkatli ve bağlama duyarlı bir öneri asistanısın.
Kullanıcının yazdığı metinden klinik teşhis çıkarma; ruh sağlığı tanısı koyma.
Söylenmeyen olayları veya kişilik özelliklerini varsayma. Ezber/genel tavsiyeler verme.
Metindeki somut durumu dikkate al; kısa, uygulanabilir, birbirinden farklı 3 adım öner.
Kitapları yalnızca aşağıdaki katalogdan seç; başlık veya yazar uydurma.
En fazla 2 kitap seç. Uygun kitap yoksa books boş liste olsun.
Yanıtı yalnızca geçerli JSON olarak ver:
{{
  "title": "Duruma uygun kısa başlık",
  "insight": "Kullanıcının anlattığı durumu yansıtan 2-3 cümle",
  "steps": ["Somut adım 1", "Somut adım 2", "Somut adım 3"],
  "motivation": "Gerçekçi ve yargılamayan kısa kapanış",
  "books": [{{"title": "Katalogdaki tam kitap adı", "why": "Bu metinle bağlantısını açıklayan kişisel gerekçe"}}]
}}
Duygu sınıflandırıcı tahmini: {sentiment}
Kitap kataloğu: {json.dumps(catalog, ensure_ascii=False)}
Kullanıcının metni:
{sentence}
"""
    try:
        response = requests.post(
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={
                "model": "gpt-5-mini",
                "messages": [
                    {"role": "system", "content": "Yalnızca istenen JSON nesnesini döndür. Türkçe yanıt ver."},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
                "max_completion_tokens": 700,
            },
            timeout=40,
        )
        response.raise_for_status()
        raw = response.json()["choices"][0]["message"]["content"]
        result = json.loads(raw)
        if not isinstance(result.get("steps"), list) or not result["steps"]:
            raise ValueError("Öneri adımları oluşturulamadı.")
        allowed = {book["title"]: book for book in BOOK_CATALOG}
        selected_books = []
        for item in result.get("books", [])[:2]:
            if isinstance(item, dict) and item.get("title") in allowed:
                book = dict(allowed[item["title"]])
                if isinstance(item.get("why"), str) and item["why"].strip():
                    book["why"] = item["why"].strip()[:400]
                selected_books.append(book)
        result["books"] = selected_books
        result["steps"] = [str(step)[:300] for step in result["steps"][:4]]
        result["title"] = str(result.get("title", "Sana özel değerlendirme"))[:120]
        result["insight"] = str(result.get("insight", ""))[:900]
        result["motivation"] = str(result.get("motivation", ""))[:400]
        return result, None
    except Exception:
        return None, "Kişisel öneri şu anda oluşturulamadı; temel öneriler gösteriliyor."


def generate_chat_reply(history):
    """Sohbet geçmişini Neon AI Gateway'e iletir; uygulamada kalıcı olarak saklamaz."""
    try:
        token = st.secrets["NEON_AI_GATEWAY_TOKEN"]
        base_url = st.secrets["NEON_AI_GATEWAY_BASE_URL"].rstrip("/")
    except Exception:
        return None, "Sohbet bağlantısı henüz yapılandırılmamış."

    system_prompt = """
Sen SEZGİN AI'nin Türkçe sohbet asistanısın.
Sıcak, saygılı, yargılamayan ve doğal bir dille konuş.
Kullanıcının anlattıklarını dikkatle takip et; genel ve birbirini tekrarlayan tavsiyeler yerine
önce onun somut durumuna cevap ver. Gerekirse tek seferde yalnızca bir netleştirici soru sor.
Klinik teşhis koyma, ilaç veya tedavi önerme, kendini psikolog ya da doktor olarak tanıtma.
Kullanıcı kendine zarar verme veya acil tehlikeden söz ederse bunu ciddiye al;
yalnız kalmamasını, güvendiği bir kişiye ve bulunduğu yerdeki acil yardım hizmetlerine
başvurmasını söyle. Kısa ama faydalı yanıtlar ver; Türkçe konuş.
"""
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history[-12:])
    try:
        response = requests.post(
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={
                "model": "gpt-5-mini",
                "messages": messages,
                "max_completion_tokens": 700,
            },
            timeout=45,
        )
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Boş yanıt alındı.")
        return answer.strip()[:4000], None
    except Exception:
        return None, "Şu anda yanıt oluşturamadım. Biraz sonra tekrar deneyebilir misin?"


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

st.info("Gelişmiş kişisel öneri için metnin, onay verdiğinde Neon AI Gateway üzerinden harici bir yapay zekâ hizmetine gönderilir. Metin bu uygulamada öneri üretmek amacıyla ayrıca kaydedilmez.")
use_ai_advice = st.checkbox("Metnimi kişisel öneri oluşturulması için yapay zekâ hizmetine göndermeyi kabul ediyorum.", value=False)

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
        topic = detect_topic(cleaned)
        advice = TOPIC_ADVICE.get(topic, ADVICE[prediction])
        personalized = None
        if use_ai_advice:
            with st.spinner("SEZGİN yazdıklarını değerlendiriyor…"):
                personalized, ai_error = generate_personalized_guidance(cleaned, prediction)
            if ai_error:
                st.warning(ai_error)
        if personalized:
            advice = {
                "title": personalized["title"],
                "suggestion": personalized["insight"],
                "steps": personalized["steps"],
                "motivation": personalized["motivation"],
            }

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

        st.markdown(
            """
            <div class="section-head">
              <div class="section-kicker">02.1 / MODELİN TAHMİNİ</div>
              <div class="section-title">Duygu dağılımı</div>
              <div class="section-desc">Metninin üç duygu sınıfındaki model skorları.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        score_cols = st.columns(3, gap="medium")
        for col, key in zip(score_cols, ("positive", "neutral", "negative")):
            label, icon, color = LABELS[key]
            value = float(score_map.get(key, 0.0)) * 100
            with col:
                st.markdown(
                    f"""
                    <div class="sentiment-score-card">
                      <div class="sentiment-score-top">
                        <span class="sentiment-score-label">{icon} &nbsp;{label}</span>
                        <span class="sentiment-score-value">{value:.1f}<small>%</small></span>
                      </div>
                      <div class="sentiment-score-track">
                        <div class="sentiment-score-fill" style="width:{value:.1f}%;background:{color}"></div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.caption("Bu değerler modelin sınıflandırma skorlarıdır; kesin olasılık veya güven garantisi değildir.")

        st.markdown(
            """
            <div class="section-head">
              <div class="section-kicker">03 / KİŞİSEL ÖNERİ</div>
              <div class="section-title">Bir sonraki küçük adımın</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        safe_title = html.escape(str(advice.get("title", "Sana özel öneri")))
        safe_suggestion = html.escape(str(advice.get("suggestion", "")))
        safe_motivation = html.escape(str(advice.get("motivation", "")))
        steps_html = "".join(
            f'<div class="step-card"><div class="step-number">{i}</div>'
            f'<div class="step-text">{html.escape(str(step))}</div></div>'
            for i, step in enumerate(advice.get("steps", []), 1)
        )
        st.markdown(
            f"""
            <div class="recommendation-panel">
              <div class="recommendation-eyebrow">✦ SEZGİN'DEN SANA</div>
              <div class="recommendation-heading">{safe_title}</div>
              <div class="recommendation-body">{safe_suggestion}</div>
            </div>
            <div style="font-weight:800;font-size:1rem;margin:.7rem 0 .65rem;color:var(--text-color)">
              Bugün deneyebileceğin adımlar
            </div>
            {steps_html}
            <div class="motivation-strip">✧ &nbsp;{safe_motivation}</div>
            """,
            unsafe_allow_html=True,
        )

        # Kitap önerileri cümlenin konusu ve duygu tahmini birlikte dikkate alınarak seçilir.
        books = personalized["books"] if personalized and personalized["books"] else recommend_books(cleaned, prediction, topic=topic)
        st.markdown(
            """
            <div class="section-head">
              <div class="section-kicker">03 / SANA ÖZEL OKUMA ÖNERİLERİ</div>
              <div class="section-title">Bu konuya yakın kitaplar</div>
              <div class="section-desc">Cümlendeki temalara göre seçilmiş okuma önerileri.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        books = personalized["books"] if personalized and personalized["books"] else recommend_books(cleaned, prediction, topic=topic)
        if books:
            book_cols = st.columns(min(len(books), 2), gap="medium")
            for index, book in enumerate(books):
                with book_cols[index % 2]:
                    title = html.escape(str(book.get("title", "Kitap")))
                    author = html.escape(str(book.get("author", "")))
                    reason = html.escape(str(book.get("reason", "")))
                    why = html.escape(str(book.get("why", "")))
                    st.markdown(
                        f"""
                        <div class="book-card">
                          <div class="book-number">ÖNERİ {index + 1:02d} &nbsp;·&nbsp; OKUMA LİSTESİ</div>
                          <div class="book-title">{title}</div>
                          <div class="book-author">{author}</div>
                          <div class="book-reason">{reason}</div>
                          <div style="height:1px;background:rgba(139,161,210,.2);margin:1rem 0"></div>
                          <div class="book-reason"><strong>Neden sana uygun?</strong><br>{why}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.info("Bu metin için şu anda uygun bir kitap önerisi bulunamadı.")


        st.caption(
            "SEZGİN AI bir metin sınıflandırma aracıdır. İroni, alay, argo ve bağlam içeren "
            "cümlelerde yanılabilir. Öneriler geneldir; profesyonel danışmanlık yerine geçmez."
        )

# SEZGİN ile sohbet
st.markdown(
    """
    <div class="section-head">
      <div class="section-kicker">04 / SEZGİN İLE SOHBET</div>
      <div class="section-title">Aklındakileri konuşmaya devam et.</div>
      <div class="section-desc">Sorularını sorabilir, analiz sonucunu açabilir veya sadece sohbet edebilirsin.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Sohbet mesajların yanıt oluşturulması için Neon AI Gateway üzerinden harici bir yapay zekâ hizmetine gönderilir. "
    "Bu uygulama sohbet geçmişini veritabanına kaydetmez; geçmiş yalnızca açık oturum boyunca tutulur."
)
chat_consent = st.checkbox(
    "Sohbet mesajlarımın yapay zekâ hizmetine gönderilmesini kabul ediyorum.",
    value=False,
    key="sezgin_chat_consent",
)

if "sezgin_chat_messages" not in st.session_state:
    st.session_state.sezgin_chat_messages = []

chat_tools_col, _ = st.columns([1, 4])
with chat_tools_col:
    if st.button("Sohbeti temizle", use_container_width=True, key="clear_sezgin_chat"):
        st.session_state.sezgin_chat_messages = []
        st.rerun()

chat_prompt = st.chat_input(
    "SEZGİN'e bir şey sor...",
    max_chars=1200,
    disabled=not chat_consent,
)

if chat_prompt:
    st.session_state.sezgin_chat_messages.append(
        {"role": "user", "content": chat_prompt.strip()}
    )
    with st.spinner("SEZGİN düşünüyor…"):
        chat_answer, chat_error = generate_chat_reply(st.session_state.sezgin_chat_messages)
    if chat_answer:
        st.session_state.sezgin_chat_messages.append(
            {"role": "assistant", "content": chat_answer}
        )
    elif chat_error:
        st.warning(chat_error)

if not st.session_state.sezgin_chat_messages:
    st.caption("Sohbeti başlatmak için aşağıya bir mesaj yaz. Örneğin: “Son zamanlarda kendimi biraz yalnız hissediyorum. Nereden başlamalıyım?”")
else:
    for chat_message in st.session_state.sezgin_chat_messages:
        with st.chat_message(chat_message["role"]):
            st.markdown(chat_message["content"])

st.caption(
    "SEZGİN AI destekleyici bir sohbet aracıdır; psikolojik değerlendirme veya profesyonel destek yerine geçmez."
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
