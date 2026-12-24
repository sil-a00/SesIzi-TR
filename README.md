# Sesİzi

**Adaptif sinyal işleme ve yapay zekâ tabanlı Türkçe anahtar kelime tespit sistemi**

Çoklu Ortam dersi için geliştirilen Sesİzi, kayıt içindeki aranan ifadelerin
başlangıç ve bitiş zamanlarını tahmin eder. Uygulama ilk ortak proje
altyapısından geliştirilmiştir; bu sürümde adaptif çift analiz, kelime düzeyinde
birleştirme ve bağımsız Sesİzi arayüz/analiz özellikleri bulunur.

**Python 3.12 · Streamlit · Faster-Whisper · RapidFuzz · librosa**

Bu dağıtım uygulamayı, testleri ve örnek kelime verisini içerir. Kişisel kayıtlar, ders raporları ve değerlendirme veri setleri dağıtıma dahil değildir.

[150 kayıtlık deney](#türkçe-fleurs-deneyi) · [Testler](tests/) · [Örnek veri](data/mock_data.json)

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

### Yazılım testleri

Python 3.12 ile 199 test geçti. Testler arasında ses ön işleme, Türkçe arama, eşleşme birleştirme ve arayüz kontrolleri bulunur. Test sayısı model başarısını ölçmez. Örnek açıklama dosyası sentetiktir.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Türkçe FLEURS deneyi

16 Aralık 2026 tarihinde [Google FLEURS](https://huggingface.co/datasets/google/fleurs) Türkçe test bölümünden 150 farklı cümle kimliği seçildi. Her kayıt için iki tek sözcük, bir ardışık sözcük çifti ve kayıtta geçmeyen iki sözcük arandı. Bu 750 sorguda referanstaki toplam geçiş sayısı 454'tü.

| Arama | TP | FP | FN | Kesinlik | Duyarlılık | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Tam eşleşme | 389 | 2 | 65 | %99,49 | %85,68 | %92,07 |
| Tam ve yaklaşık eşleşme adayları | 427 | 12 | 27 | %97,27 | %94,05 | %95,63 |

Yaklaşık adaylar 38 ek doğru tespit ve 10 ek yanlış pozitif getirdi. Daha az eşleşme kaçırmak için adaylar incelenebilir. Yanlış pozitiflerin maliyeti yüksekse yalnızca tam eşleşmeler tercih edilebilir.

Her sorguda doğru tespit sayısı, referans ve tahmin sayılarının küçüğüdür. Fazla tahminler FP, eksik tahminler FN olarak toplanır. F1, tüm sorguların toplamlarıyla hesaplanır. **Bu ölçüm anahtar kelime sayımını değerlendirir.** Zaman damgalarının doğruluğu ölçülmedi. Aynı örneklemde orijinal transkripsiyonun normalize edilmiş sözcük hata oranı (WER) %12,70'tir (343 düzenleme / 2.700 sözcük).

150 kaydın tamamı işlendi. Hiçbir kayıtta otomatik ikinci analiz tetiklenmedi. Bu yüzden F1 farkı yaklaşık eşleşme adaylarından kaynaklanır. Deney gürültü azaltmanın etkisini göstermez.

### Sonuçları kontrol etme

[Sayısal sorgu sonuçları](docs/fleurs/counts.csv) ve [deney özeti](docs/fleurs/summary.json) ile F1 değerlerini Python standart kütüphanesini kullanarak doğrulayabilirsin. Sesler, konuşma metinleri ve kişisel dosyalar paylaşılmıyor.

```bash
python tools/verify_counts.py
```

### Deneyi yeniden çalıştırma

Bağımlılıkları kurduktan sonra FLEURS `tr_tr/test` Parquet dosyasını `data/benchmark/fleurs/parquet-data/tr_tr/test-00000-of-00001.parquet` yoluna koy. Orijinal deneyde 743 satır ve 329 farklı cümle kimliği vardı. Örnekleme sırası dosyanın satır sırasına bağlıdır.

```bash
python -m tools.benchmark_fleurs --count 150 --seed 42
```

Faster-Whisper Small, CPU INT8, Türkçe, VAD açık, normalizasyon kapalı, yaklaşık eşleşme eşiği 85. Kayıtlar ve ayrıntılı çıktılar yerel `outputs/benchmark/` klasörüne yazılır. 150 kayıt, 150 ayrı konuşmacı anlamına gelmez.

## Sınırlılıklar ve değerlendirme

- Modelin güven skoru ve benzerlik oranı ölçülmüş doğruluk değildir.
- Yaklaşık SNR, 20 ms pencere enerjilerinin yüzdeliklerine dayanır; kontrollü
  eklenen gürültünün gerçek SNR değeri ile aynı değildir.
- Seçim/birleştirme eşikleri deneysel kurallardır. Gürültü azaltma bazı seslerde
  fayda sağlarken bazılarında konuşmayı bozabilir.
- Zaman damgaları model tahminidir; özellikle yakın kelimeler ve gürültüde
  manuel referanstan sapabilir. WAV klipleri her iki tarafta 0,1 saniye pay içerir.
- Akustik seviye göstergeleri ölçülmüş konuşma kalitesi veya doğruluk puanı değildir.
