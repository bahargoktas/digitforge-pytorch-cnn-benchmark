# DigitForge — Türkçe Teknik Öğrenme Rehberi

## 1. Projenin amacı

8×8 gri tonlamalı el yazısı rakam görüntülerini 0–9 arasında sınıflandırıyoruz. İki farklı derin öğrenme mimarisi kullanıyoruz: **Multilayer Perceptron (MLP)** ve **Convolutional Neural Network (CNN)**. İki modeli aynı veri bölümünde, aynı random seed ile ve aynı epoch sayısıyla karşılaştırıyoruz. Kod Python + PyTorch + scikit-learn ile yazıldı.

## 2. Ön koşullar

- Python: fonksiyon, sınıf, paket, komut satırı argümanları.
- NumPy: indeksleme, şekil (shape), dtype.
- Matris-vektör çarpımı, türev ve zincir kuralı.
- Eğitim, doğrulama ve test bölümlerinin farklı amaçları.

## 3. MLP'nin matematiksel mantığı

Görüntüde 64 piksel var. MLP, 8×8 matrisi 64 boyutlu vektöre dönüştürür. Yoğun bir katmanda önce **z = Wx + b** hesaplanır. Ardından **ReLU(z) = max(0,z)** etkinleştirme fonksiyonu uygulanır. Burada ağın genişliği **64 → 128 → 64 → 10** şeklindedir. Modelin sonundaki 10 değer logit olarak adlandırılır; olasılık değildir.

## 4. CNN'nin matematiksel mantığı

Evrişim, ortak ağırlıklı küçük filtrelerin görüntü üzerinde kaydırılmasıdır. Her çıkış elemanı için yerel piksellerle 3×3 filtre ağırlıklarının çarpımları toplanır; bir bias eklenir. İlk evrişim 1 giriş kanalından 16 özellik haritası, ikinci evrişim 16 kanaldan 32 özellik haritası oluşturur. İki adet **MaxPool2d(2)** katmanı, boyutu **8×8 → 4×4 → 2×2** indirir. Sonrasında düzleştirme ve yoğun sınıflandırıcı kullanılır.

## 5. Kayıp fonksiyonu, optimizasyon ve metrikler

**Cross Entropy:** Doğru sınıf y ve logit vektörü z için **L = -log(exp(z_y) / sum_j(exp(z_j)))**. PyTorch CrossEntropyLoss, softmax hesabını içeride yapar; modele ayrıca softmax eklenmez.

**Adam:** Gradyanların birinci ve ikinci momentlerini takip ederek ağırlıkları günceller. Başlangıç learning rate = 0.001.

**Accuracy:** Doğru tahmin / toplam örnek.

**Macro-F1:** Her sınıf için precision ve recall değerlerinden F1 hesaplanır; 10 sınıfın F1 değeri eşit ağırlıkla ortalanır.

**Confusion matrix:** Satır gerçek sınıfı, sütun tahmini temsil eder.

## 6. Veri sızıntısından korunma

Veriler normalizasyon için sabit olarak 16'ya bölünür. Stratified train_test_split yöntemiyle önce %70 train ayrılır, kalan %30 ikiye bölünerek yaklaşık %15 validation + %15 test elde edilir. Indeksler birbiriyle çakışmaz. İki model aynı indeksleri kullanır.

Eğitim sırasında yalnızca train verisiyle gradyan hesabı ve optimizasyon yapılır. Her epoch sonunda validation doğruluğuna bakılır, en iyi epoch'un ağırlıkları saklanır. Test skoru, checkpoint seçimi bittikten sonra hesaplanır.

**Uyarı:** Bu veri kümesinde yazar kimliği bazlı split yapılmamıştır. Test setine tekrar tekrar bakarak mimari ayarlamak deneysel leakage yaratabilir.

## 7. Kodun dosya dosya açıklaması

- **data.py:** load_digits fonksiyonunu çağırır, pikselleri float32 değerlerine dönüştürür, normalizasyon ve stratified indeks ayırımı yapar.
- **models.py:** MLP, CNN ve make_model factory fonksiyonunu içerir.
- **engine.py:** Seed, DataLoader, forward pass, loss/backprop, validation checkpoint seçimi, test skorları ve checkpoint kaydını yönetir.
- **cli.py:** Komut satırı parametrelerini okur; modelleri eğitir, JSON metrik ve grafik üretir.
- **test_pipeline.py:** Veri aralığı, split ayrıklığı, deterministik split, model çıkış boyutları, geçersiz parametre ve uçtan uca eğitim testleri içerir.
- **ci.yml:** GitHub üzerinde Python 3.11 ile temiz kurulum, pytest ve kısa eğitim gerçekleştirir.

## 8. Projeyi çalıştırma

~~~bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m digitforge --epochs 18 --seed 42 --output reports
~~~

reports/metrics.json dosyası accuracy, macro-F1, seçilen epoch ve confusion matrix değerlerini; reports/model_comparison.png ise grafiği içerir. Modelin .pt uzantılı ağırlıkları Git'e eklenmez, eğitim tekrar çalıştırılarak elde edilir.

## 9. Deney sonuçlarının yorumu

18 epoch, seed 42 ve CPU ile yeniden çalıştırılan deneyde **MLP %97,04**, **CNN %95,56** test doğruluğu elde etti. Bu sonuç CNN'lerin genel olarak daha kötü olduğunu göstermez. Örnek sayısı, 8×8 gibi küçük görüntü boyutları, model kapasitesi, optimizasyon, seed ve eğitim süresi sonuçları etkiler. Bu sonuçlar, yeni yazarlar ve gerçek dünya OCR ortamları için bir performans garantisi değildir.

## 10. Daha güçlü deneyler

1. Seed = 42, 7, 123 ile tekrar yapıp ortalama ve standart sapmayı hesapla.
2. MLP dropout 0 / 0.15 / 0.4 değerleri için validation skorlarını kıyasla.
3. CNN kanallarını 8/16 ve 16/32 olarak değiştir; toplam parametre sayısını hesapla.
4. 5, 18 ve 40 epoch için validation öğrenme eğrisi çıkar.
5. Başka bir veri kümesinde harici test yap; yazar bazlı bölmenin etkisini incele.

## 11. Mülakat soruları ve örnek cevaplar

**CNN ve MLP arasındaki fark nedir?** CNN komşuluk bilgisini ve paylaşılan filtreleri kullanır; MLP tüm pikselleri düzleştirerek işler.

**Neden softmax katmanı eklenmemiş?** CrossEntropyLoss logitlere uygun, sayısal olarak kararlı hesap yapar.

**Neden stratified split?** Her sınıfın yaklaşık oranını veri bölümlerinde korur.

**Neden üç farklı veri bölümü?** Train öğrenmek, validation model/epoch seçmek, test nihai genelleme ölçmek içindir.

**Overfitting'i nasıl anlarsın?** Train performansı artarken validation başarısı düşüyorsa model eğitim verisine aşırı uyum sağlayabilir.

**CI geçtiyse model gerçek dünyada iyi midir?** Hayır. CI yazılımı test eder; yeni veri dağılımına genelleme ayrı değerlendirilmelidir.

**Sonuçlar orijinal UCI benchmark ile karşılaştırılabilir mi?** Hayır. scikit-learn'in bundling ve bizim rastgele yeniden bölme protokolümüz farklıdır.
