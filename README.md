# Sesİzi

**Adaptif sinyal işleme ve yapay zekâ tabanlı Türkçe anahtar kelime tespit sistemi**

Çoklu Ortam dersi için geliştirilen Sesİzi, kayıt içindeki aranan ifadelerin
başlangıç ve bitiş zamanlarını tahmin eder. Uygulama ilk ortak proje
altyapısından geliştirilmiştir; bu sürümde adaptif çift analiz, kelime düzeyinde
birleştirme ve bağımsız Sesİzi arayüz/analiz özellikleri bulunur.

**Python 3.12 · Streamlit · Faster-Whisper · RapidFuzz · librosa**

Bu dağıtım uygulamayı, testleri ve örnek kelime verisini içerir. Kişisel kayıtlar, ders raporları ve değerlendirme veri setleri dağıtıma dahil değildir.

## Çalıştırma (Windows)

Sanal ortam ve bağımlılıklar hazırsa uygulamayı başlatın.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

İlk kurulum için Python 3.12 önerilir. Proje klasöründe:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

İlk gerçek analizde Faster-Whisper Small modeli indirilir; önceden indirilmiş
model varsa mevcut önbellek kullanılır. CPU ve INT8 kullanılır. Mikrofon
özelliği için tarayıcının mikrofon izni gerekir. İnternet bağlantısı ilk model
indirmesinde gerekli olabilir. Paket sürümleri önceki proje ortamından korunmuştur.

## Kullanım

1. WAV, MP3, FLAC, M4A yükleyin veya **Mikrofon** seçeneğiyle kayıt alın.
2. **Sesi Analiz Et** düğmesine basın. Kayıt süresini, akustik göstergeleri,
   tahmini SNR'yi ve analiz süresini inceleyin.
3. Virgülle ayrılmış anahtar kelimeler girin, **Kelimeleri Ara** düğmesine basın.
4. Tam/yaklaşık eşleşmeleri, metin vurgularını, sıklık grafiğini ve zaman
   çizelgesini inceleyin. Bulunamayan ifadeler ayrıca gösterilir.
5. Bir eşleşmeyi seçip dinleyin, ilgili ses parçasını WAV ya da tüm eşleşmeleri
   CSV olarak indirin.
6. Ses laboratuvarında işlenmiş/orijinal sürümleri dinleyin; dalga formu,
   spektrogram ve yakınlaştırılabilen dalga zarfını inceleyin.

## Yöntem

```
Dosya / mikrofon
    -> 16 kHz mono ses çözme
    -> 20 ms pencerelerde enerji ve yaklaşık SNR
    -> Orijinal kayıt: Faster-Whisper Small / CPU INT8 / VAD
    -> Otomatik modda SNR < 15 dB ise gürültü azaltılmış ikinci çözümleme
    -> Zaman/metin uyumu ve güven ile temel analiz seçimi
    -> Türkçe normalizasyon, tam/yaklaşık eşleştirme
    -> Uygun alternatif tam eşleşmeleri zaman örtüşmesi ve güvenle birleştirme
    -> Grafik, metin vurgusu, zaman damgası, dinleme, CSV ve WAV
```

Gürültü azaltma `noisereduce`, kelime benzerliği RapidFuzz, görseller
Matplotlib/librosa ve Altair, arayüz Streamlit ile gerçekleştirilir.
Sesİzi'nin yeni `src/session_insights.py` modülü RMS/tepe dBFS, tam ölçeğe yakın
örnek oranı, WAV kodlama, sıklık, güvenli metin vurgusu ve min/maks dalga zarfı
hesaplarını içerir. 

## Dosya yapısı

| Dosya | İşlev |
|---|---|
| `app.py` | Sesİzi arayüzü ve analiz akışı |
| `src/audio_processing.py` | Ses çözme ve ön işleme |
| `src/adaptive_processing.py` | Yaklaşık SNR ve gürültü kararı |
| `src/transcription.py` | Faster-Whisper ve kelime zamanları |
| `src/keyword_search.py` | Türkçe tam ve yaklaşık arama |
| `src/comparison.py` | Çift analiz seçimi ve kelime birleştirme |
| `src/session_insights.py` | Sesİzi'nin ek ses ve sonuç analizleri |
| `src/results.py` | Tablolar, istatistik ve CSV |
| `src/visualization.py` | Dalga formu, spektrogram |
| `tests/` | Birim ve entegrasyon testleri |

Testler:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Sınırlılıklar ve değerlendirme

- Modelin güven skoru ve benzerlik oranı ölçülmüş doğruluk değildir.
- Yaklaşık SNR, 20 ms pencere enerjilerinin yüzdeliklerine dayanır; kontrollü
  eklenen gürültünün gerçek SNR değeri ile aynı değildir.
- Seçim/birleştirme eşikleri deneysel kurallardır. Gürültü azaltma bazı seslerde
  fayda sağlarken bazılarında konuşmayı bozabilir.
- Zaman damgaları model tahminidir; özellikle yakın kelimeler ve gürültüde
  manuel referanstan sapabilir. WAV klipleri her iki tarafta 0,1 saniye pay içerir.
- Akustik seviye göstergeleri ölçülmüş konuşma kalitesi veya doğruluk puanı değildir.
- Bu sürüm için büyük veri seti değerlendirmesi gerçekleştirilmiş gibi bir sonuç
  sunulmaz. Demo kayıtları ve gerçek test sonuçları ayrı raporlanmalıdır.
