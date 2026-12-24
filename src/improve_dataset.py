import pandas as pd

new_data = {
    "positive": [
        "Beklentilerimin çok üzerinde bir ürün",
        "Beklediğimden çok daha iyi çıktı",
        "Sonuç tam istediğim gibi oldu",
        "Bu gelişme beni çok mutlu etti",
        "Her açıdan başarılı buldum",
        "Gerçekten değerli bir deneyimdi",
        "Hayal ettiğimden daha güzel oldu",
        "Bu ürünü almakla doğru karar vermişim",
        "Performansı beni şaşırttı",
        "Son derece başarılı bir sonuç aldım",
        "Bundan daha iyi olamazdı",
        "İstediğim her şeyi karşılıyor",
        "Çok olumlu bir gelişme yaşandı",
        "Bu haber içimi rahatlattı",
        "Sonuçtan fazlasıyla memnunum",
        "Her şey beklediğimden güzel ilerledi",
        "Bu karar bana çok şey kazandırdı",
        "İşler sonunda istediğim gibi gidiyor",
        "Gerçekten başarılı bir seçim yaptım",
        "Bu deneyimden çok memnun kaldım"
    ],
    "negative": [
        "Beklentilerimin çok altında kaldı",
        "Hiçbir şey istediğim gibi gitmedi",
        "Bu sonuç beni hiç mutlu etmedi",
        "Beklediğimden çok daha kötü çıktı",
        "Bu kararı verdiğime pişmanım",
        "Hiçbir faydasını göremedim",
        "Her açıdan başarısız bir ürün",
        "Bu gelişme beni çok üzdü",
        "Sonuç tam bir hayal kırıklığı",
        "İstediğim hiçbir şeyi karşılamıyor",
        "Bundan daha kötüsü olamazdı",
        "Hiç memnun edici bir durum değil",
        "İşler tamamen tersine gitti",
        "Bu haber moralimi bozdu",
        "Gerçekten yanlış bir seçim yaptım",
        "Bu deneyim beni rahatsız etti",
        "Beklediğim kaliteyi bulamadım",
        "Sonuçtan hiç memnun değilim",
        "Her şey düşündüğümden kötü oldu",
        "Bu durum beni hayal kırıklığına uğrattı"
    ],
    "neutral": [
        "Henüz bir karar vermedim",
        "Bu konuda fikrim bulunmuyor",
        "Ürünü bugün satın aldım",
        "Yarın yeni bir toplantı yapılacak",
        "Bilgisayarın özelliklerini inceliyorum",
        "Saat üçte dersim başlayacak",
        "Bu konu hakkında araştırma yapıyorum",
        "Henüz sonuçlar açıklanmadı",
        "Yeni bir proje üzerinde çalışıyorum",
        "Bugün üniversiteye gittim",
        "Dosyayı bilgisayara kaydettim",
        "Toplantı yarına ertelendi",
        "Ürünün fiyatı iki bin lira",
        "Yeni bir telefon modeli tanıtıldı",
        "Bugün hava sıcaklığı yirmi derece",
        "Kitabın üçüncü bölümünü okuyorum",
        "Henüz herhangi bir açıklama yapılmadı",
        "Ders programı internet sitesinde yayınlandı",
        "Bilgisayarın belleği on altı gigabayt",
        "Araştırma sonuçları rapora eklendi"
    ]
}

df = pd.read_csv("data/reviews.csv")

rows = []
for label, sentences in new_data.items():
    for sentence in sentences:
        rows.append({"text": sentence, "label": label})

df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
df = df.drop_duplicates(subset=["text"])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv("data/reviews.csv", index=False)

print("Yeni veri seti hazır!")
print("Toplam:", len(df))
print(df["label"].value_counts())
