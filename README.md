# 🇹🇷 Turkish AI Lab — Türkçe Duygu Analizi

Türkçe cümlelerin duygusunu analiz eden açık kaynaklı bir makine öğrenmesi projesi. Bir cümle yazın; model metni **positive (olumlu)**, **neutral (nötr)** veya **negative (olumsuz)** olarak sınıflandırsın.

## 🚀 Canlı demoyu dene

**Canlı demo henüz yayınlanmadı.** Uygulamayı ücretsiz yayınlamak için [Streamlit Community Cloud](https://share.streamlit.io/) üzerinden bu depoyu seçip ana dosya olarak `app.py` belirtin. Yayınlandıktan sonra oluşan uygulama adresini buraya ekleyin.

## Özellikler

- Türkçe metinlerde üç sınıflı duygu analizi
- Kelime ve karakter n-gram özelliklerini kullanan TF-IDF
- Logistic Regression sınıflandırıcısı
- Tahmin sınıfı ve sınıflara göre model skorları
- BERTurk ile ayrıca fine-tuning denemeleri

## Nasıl çalışır?

1. Kullanıcı bir Türkçe cümle girer.
2. Metin, kelime ve karakter tabanlı TF-IDF özelliklerine dönüştürülür.
3. Logistic Regression modeli duygu sınıfını tahmin eder.
4. Arayüz tahmini ve model skor dağılımını gösterir.

## Yerel kurulum

Python 3.10–3.12 önerilir.

```bash
git clone https://github.com/abdurrahmanongn2-cmd/Turkish-AI-Lab.git
cd Turkish-AI-Lab

python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate

pip install -r requirements.txt
streamlit run app.py
```

Tarayıcıda açılan yerel adresten uygulamayı kullanabilirsiniz. BERTurk eğitim ve tahmin betikleri için ek olarak `pip install -r requirements-bert.txt` komutunu çalıştırın.

## Veri ve değerlendirme

Proje, `data/reviews.csv` dosyasındaki etiketli Türkçe cümlelerle çalışır. Veri kümesi şu sınıfları içerir:

- `positive`
- `neutral`
- `negative`

Daha önceki deneylerde TF-IDF + Logistic Regression modeli yaklaşık **%82,47 doğruluk**, BERTurk fine-tuning denemesi ise küçük test kümesinde **%96,15 doğruluk** elde etti. Bu değerler farklı deney bölünmelerinden geldiği için doğrudan karşılaştırılmamalıdır. Veri kümesi küçüktür; sonuçlar gerçek dünyadaki tüm Türkçe metinlere genellenemez.

## Proje yapısı

```text
Turkish-AI-Lab/
├── app.py
├── data/
│   └── reviews.csv
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── train_bert.py
│   └── predict_bert.py
├── requirements.txt
└── README.md
```

## Teknolojiler

Python · Pandas · scikit-learn · TF-IDF · Logistic Regression · PyTorch · Transformers · Streamlit

## Sorumluluk reddi

Bu proje eğitim ve araştırma amacıyla geliştirilmiştir. Model çıktıları kesin duygu tespiti değildir; ironi, argo, bağlam ve yazım hatalarında yanılabilir. Skorlar kalibre edilmiş olasılıklar olarak yorumlanmamalıdır.

## Katkı

Hata bildirimi, öneri ve katkılar için GitHub Issues bölümünü kullanabilirsiniz.

---

**Geliştirme aşamasında — açık kaynak öğrenme projesi.**
