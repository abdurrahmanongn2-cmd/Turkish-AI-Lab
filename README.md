# SEZGİN AI — Türkçe Duygu Analizi

**“Duygularını anlar. Sana yol gösterir.”**

Sezgin AI, Türkçe cümlelerdeki duyguyu olumlu, nötr veya olumsuz olarak sınıflandıran ve duygu sınıfına göre genel öneriler sunan bir makine öğrenmesi uygulamasıdır.

**Geliştirici:** Abdurrahman Öngün

## Özellikler

- Türkçe metinlerde üç sınıflı duygu analizi
- Kelime ve karakter n-gram özelliklerini kullanan TF-IDF
- Logistic Regression sınıflandırıcısı
- Tahmin sınıfı ve model skorları
- Duygu sınıfına göre öneri ve motivasyon mesajı
- BERTurk ile ayrıca fine-tuning denemeleri

## Nasıl çalışır?

1. Kullanıcı bir Türkçe cümle girer.
2. Metin, kelime ve karakter tabanlı TF-IDF özelliklerine dönüştürülür.
3. Logistic Regression modeli duygu sınıfını tahmin eder.
4. Arayüz tahmini, model skorlarını ve ilgili genel öneriyi gösterir.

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

BERTurk eğitim ve tahmin betikleri için ek olarak `pip install -r requirements-bert.txt` komutunu çalıştırın.

## Veri ve değerlendirme

Proje, `data/reviews.csv` dosyasındaki etiketli Türkçe cümlelerle çalışır. Veri kümesi `positive`, `neutral` ve `negative` sınıflarını içerir.

Daha önceki deneylerde TF-IDF + Logistic Regression modeli yaklaşık **%82,47 doğruluk**, BERTurk fine-tuning denemesi ise küçük test kümesinde **%96,15 doğruluk** elde etti. Bu değerler farklı deney bölünmelerinden geldiği için doğrudan karşılaştırılmamalıdır. Veri kümesi küçüktür; sonuçlar gerçek dünyadaki tüm Türkçe metinlere genellenemez.

## Teknolojiler

Python · Pandas · scikit-learn · TF-IDF · Logistic Regression · PyTorch · Transformers · Streamlit

## Sorumluluk reddi

Bu proje eğitim ve araştırma amacıyla geliştirilmiştir. Model çıktıları kesin duygu tespiti değildir; ironi, argo, bağlam ve yazım hatalarında yanılabilir. Skorlar kalibre edilmiş olasılıklar olarak yorumlanmamalıdır. Öneriler genel bilgilendirme amaçlıdır; kişisel veya profesyonel danışmanlık yerine geçmez.

---

**Sezgin AI, Abdurrahman Öngün tarafından geliştirilmiştir.**
