# Makale revizyon notları — v0.1, 25 Kasım 2026

## Bu turda esas alınan kapsam

Kullanıcının IEEEtran conference şablonu temel alındı; örnek yönergeler,
alakasız kaynakça, örnek şekil ve örnek yazar blokları kaldırıldı. İngilizce
metin yazıldı. Konferans henüz belli olmadığından sayfa sınırına göre
kısaltma yapılmadı. Bu, birlikte revize edilecek bir çalışma metnidir.

Önceki sohbetlerin kendisine doğrudan erişim bulunmadı. Geçmiş bağlam için
`docs/PROJECT_CONTEXT.md`, `DECISIONS.md`, `EXPERIMENT_LOG.md`,
`METHODOLOGY_TRACEABILITY.md`, `GENERATION_PIPELINE.md`, `RESULTS_SUMMARY.md`,
`TODO.md`, `PAPER_OUTLINE.md` ve depo README'si kullanıldı. Gereken yöntem
ayrıntıları ilgili konfigürasyon ve uygulama koduyla karşılaştırıldı.

Tamamlanmış 11 koşul yazıldı: E000, dört CP-B, dört SDXL-M ve iki SDXL-C.
Planlanan ana matris 13 koşuldur; dört Qwen koşulu henüz yoktur. İki SDXL-C
ablasyonu ana matrisin dışındadır. Dolayısıyla mevcut 11 koşul, planlanan
13 koşulun 11'inin tamamlandığı anlamına gelmez.

Yeni FB2048 v4'ün 16 görüntülük pilotu assistant incelemesinde kabul edilmiş
olsa da üretim ve dedektör sonucu yoktur. Mevcut SDXL skorları bu yeni
görüntülere ait değildir. Pilot görselleri sonuçları açıklayan bir örnek
olarak kullanılmamalıdır.

## Metin ve kanıt eşlemesi

| Bölüm / iddia | Yerel dayanak | Yazım kararı |
|---|---|---|
| Problem ve bağlam | PROJECT_CONTEXT; resmi MAIJA sayfası; Bernhart tezi | Frame düzeyinde detection; tracking başarımı iddia edilmedi |
| Veri bölünmeleri | Beş dataset YAML'ı ve güncel images/labels dosyaları | 2215/276/278/352/457 görüntü, 4435/530/546/750/1172 kutu doğrudan sayıldı |
| Sabit protokol | train_baseline.yaml; evaluate_yolo.py; traceability | Seed 0, 60 epoch, 640, batch 16; source-validation best.pt |
| Nesne bankası | asset_audit_manifest.csv; audit özeti | 2750 source_image yolunun tamamı INSP-DET train içinde doğrulandı |
| Cut-paste | copy_paste_v1.yaml; D017–D023 | 527 support bölgesi, kaynak train boyutları ve 256 örnekli inceleme |
| SDXL | sdxl_canonical_2048.yaml ve kalıtım zinciri; run_sdxl_canonical_pipeline.py; run_inpaint_pose | Gerçek RGBA başlangıcı + üretilmiş plate + target-only Canny + inpainting |
| SDXL kutuları | pose_condition ve run_inpaint_pose | Başlangıçtaki dönüştürülmüş alpha kutusu; final görüntünün yeniden segmentasyonu olduğu iddia edilmedi |
| Ana sonuçlar | 11 özgün *_results.json | 33 skor ve 528 sınıf satırı paper/evidence altında toplandı |
| Eski birleşik tablolar | augmentation_matrix_overall.csv | Yalnızca dokuz ana koşul içeriyor; iki clean ablasyonu JSON'lardan ayrıca alındı |
| Pilotun durumu | D035; güncel TODO ve generation notları | Nicel sonuçlardan ayrı, devam eden çalışma olarak kısa tutuldu |

`evidence/source_audit.json` değerlendirme JSON'larının SHA-256 değerlerini
kaydeder. Eski dokuz koşullu CSV ile JSON skorları karşılaştırıldı. Veri
envanterinde görüntü/etiket stem eşleşmesi de doğrulandı. Bu kontrol ham
görüntüleri yeniden decode eden tam veri kalite denetimi değildir.

Önemli ifade düzeltmeleri:

- mAP50 ile mAP50–95 karıştırılmadı. Makale sayıları 0–100 ölçeğindedir;
  +5.08, yüzde puan değişimidir.
- Hard split'te Lighter yok; sınıf AP'si N/A kalır. Domain ortalamalarının
  sınıf kapsamı farklı olduğundan clean–hard düşüşü de bu sınırla yorumlanır.
- Aynı epoch sayısı aynı optimizer-step veya compute bütçesi değildir.
- Cut-paste için support seçiminin tek başına katkısı ölçülmedi.
- SDXL Aerosol iyileşmesi gözleniyor; prompt müdahalesinin nedensel katkısını
  kanıtlayan ayrı ablasyon yok.
- Planlarda geçen partial occlusion, yeni final-mask segmentation ve tüm
  piksellerin sıfırdan üretilmesi mevcut baseline'a uygulanmış gibi yazılmadı.
- Clean kaybı toleransı belirlenmedi; 'acceptable' veya tüm başarı şartlarının
  karşılandığı yönünde hüküm verilmedi.
- Tek seed için hata çubuğu, anlamlılık veya kararlılık iddiası eklenmedi.

## Grafiklerin önerilen sırası ve yerleşimi

Aşağıdaki sıra öneridir; henüz nihai şekil numaraları değildir.
Şimdilik yalnızca miktar–başarım grafiği metne eklendi.

| Aday | Amaç / gösterim | Yer | Durum ve kaynak |
|---|---|---|---|
| Yöntem akış şeması | Cut-paste ve yürütülmüş SDXL'yi iki paralel dalda göster; RGBA, support/plate, Canny/inpaint, kutu, degradation, eğitim | Methods, iki sütun | Hazırlanacak; gerçek yöntem kodunu izlemeli; FB2048 ile birleştirilmemeli |
| Aynı sınıf için üretim örnekleri | 3–4 sabit sınıf; cut-paste ve eski SDXL; tam sahne + nesne detayı, bbox | Methods sonu, iki sütun | Eski SDXL görüntüleri yerelde silinmiş. Arşiv bulunmadan bu sütun doldurulamaz; yeni pilot onun yerine kullanılamaz |
| Miktar–başarım eğrileri | Clean/easy/hard üç panel; yöntem rengi ve marker; E000 yatay çizgi; clean ablasyonları bağımsız marker | Results ilk alt bölüm, iki sütun | **Hazır:** figures/quantity_response.pdf ve .png; tüm 11 koşul, JSON kaynağı |
| Temiz veri maliyeti–hedef kazanımı | x: Δ clean, y: Δ target; easy ve hard ayrı panel; renk yöntem, etiket bütçe, orijin referansı | Results veya Discussion | Hazırlanacak; eğer eğrilerle tekrar fazlaysa ek materyal. Tolerans belirlenmeden kabul bölgesi çizilmemeli |
| Sınıf bazında değişim heatmap'i | Δ AP50–95; 16 sınıf, tüm miktarlar; easy/hard ayrı; sıfır merkezli ortak renk ölçeği; hard/Lighter gri N/A | Class-Wise Behavior; geniş sürüm ek materyal | Hazırlanacak; verified_per_class.csv, 528 satır. Yalnızca en iyi koşulu seçmekten kaçınılmalı |
| Clean vs mixed SDXL ablasyonu | 512 ve 2048 için domain bazlı eşleştirilmiş fark | Ablation alt bölümü | Ana tabloda ve mevcut grafikte zaten var; alan daralınca ayrı grafik yerine kısa fark tablosu yeterli |
| Nitel hata analizi | Aynı test karesinde E000 ve önceden belirtilmiş karşılaştırmalar; GT + tahmin, ortak conf/NMS | Discussion / ek materyal | Mevcut evaluator çıktılarını inceleyerek seçilecek; örnekler açıklayıcı, etki büyüklüğü kanıtı değil |

Öncelik: yöntem şeması + miktar eğrileri + sınıf heatmap'i. Alan kalırsa
trade-off grafiği. PR/F1 eğrileri ve confusion matrix'lerin her koşul için
ana metne taşınması tekrarı ve görsel yükü artırır; ek materyal daha uygundur.

Şekil ilkeleri: vektörel PDF, gerçek baskı boyutunda yaklaşık 8 pt yazı,
renk yanında farklı marker, açıklayıcı eksenler, panel ölçek farklarının
caption'da belirtilmesi. Miktar eğrilerinde ara noktalar ölçülmemiştir;
çizgiler yalnızca görsel rehberdir. Aynı veri/etiket kaynağını tablo ve
grafikte ortak tutmak için build_assets.py kullanılır.

## Referans planı ve iddia sınırları

14 kayıt birincil yayın, resmi proceedings, üniversite deposu veya resmi
model/proje dokümantasyonundan 25 Kasım 2026 tarihinde kontrol edildi.
Konferans sürümü doğrulanan SDXL (ICLR 2024) ve SAM3 (ICLR 2026) kayıtları,
ilk arXiv yılları yerine konferans yıllarıyla yazıldı. Anahtarlar metindeki
atıflarla eşleşir. Bibliyografik kaydın bulunması, yayının deneylerimize
doğrudan kanıt olduğu anlamına gelmez; aşağıdaki kullanım sınırları korunur.

| BibTeX anahtarı | Birincil kaynak | Metinde neyi destekler? |
|---|---|---|
| maija | [TU Wien MAIJA](https://cvl.tuwien.ac.at/project/maija/) | Uygulama bağlamı; makalenin funding beyanı yerine geçmez |
| bernhart2025 | [Bernhart tezi, DOI 10.34726/hss.2025.130802](https://repositum.tuwien.at/handle/20.500.12708/224661) | INSP/denetim ve tracking kökeni; güncel yerel split sayıları bu tezden kopyalanmadı |
| dwibedi2017 | [Cut, Paste and Learn, ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Dwibedi_Cut_Paste_and_ICCV_2017_paper.html) | Cutout ile detection verisi sentezleme |
| dvornik2018 | [Modeling Visual Context, ECCV 2018](https://arxiv.org/abs/1807.07428) | Yerleştirmede bağlamın önemi; bizim support-mask sürecini standart ilan etmez |
| ghiasi2021 | [Simple Copy-Paste, CVPR 2021](https://arxiv.org/abs/2012.07177) | Copy-paste'in segmentation bulguları; sonuçları bizim detection görevine doğrudan taşınmadı |
| rombach2022 | [Latent Diffusion, CVPR 2022](https://arxiv.org/abs/2112.10752) | Latent diffusion temeli |
| podell2024 | [SDXL, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/081b08068e4733ae3e7ad019fe8d172f-Abstract-Conference.html) | SDXL modeli; refiner makalede var, bizim koşulda kullanılmıyor |
| zhang2023 | [ControlNet, ICCV 2023](https://arxiv.org/abs/2302.05543) | Spatial/edge conditioning; final bbox doğruluğu garantisi değil |
| chen2024geodiffusion | [GeoDiffusion, ICLR 2024](https://arxiv.org/abs/2306.04607) | Geometrik koşullandırmayla detection verisi; aynı isimli 2025 3D tasarım yayınıyla karıştırılmamalı |
| feng2024instagen | [InstaGen, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Feng_InstaGen_Enhancing_Object_Detection_by_Training_on_Synthetic_Dataset_CVPR_2024_paper.html) | Diffusion + instance grounding; bizim hat grounding head eğitmiyor |
| hendrycks2019 | [Common Corruptions, ICLR 2019](https://arxiv.org/abs/1903.12261) | Clean/corruption başarımının ayrı ölçülmesi; sınıflandırma benchmark'ı, bizim detection testi değil |
| ultralytics_yolo11 | [Resmi YOLO11 dokümanı](https://docs.ultralytics.com/models/yolo11/) | Kullanılan detector ailesi; güncel web varsayımları deney ayarları yerine kullanılmadı |
| carion2026sam3 | [SAM 3, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html) | Kullanılan segmentation modeli; tarihsel extraction komutlarının tümünü kanıtlamaz |
| zhou2018places | [Places, TPAMI 2018, MIT deposu](https://dspace.mit.edu/entities/publication/f95b9e8b-926c-4953-8f54-4d72cf7bec2e) | Arka plan veri ailesi; indirilen paketin revision'ı ayrıca eksik |

Bu ilk kaynak kümesi, kapsamlı ve güncel bir literatür taramasının
tamamlandığı anlamına gelmez. Yeni yöntem eklendiğinde onunla doğrudan ilgili
çalışmalar genişletilmelidir. Qwen yöntemi yazılırken kullanılan modelin
birincil yayını/model kartı ve seçilen ControlNet uyumluluğu ayrıca bağlanmalı.
Makale submission öncesinde referansların konferans sürümleri, mevcut
DOI/volume/pages alanları ve IEEEtran çıktısı son kez kontrol edilmeli.

## Açık kalan yazım ve araştırma işleri

- Hedef konferans, sayfa sınırı, yazar sırası, kurumlar ve gerekirse funding.
- Başlık ve contribution ifadelerini son deney kapsamıyla birlikte dondurmak.
- Qwen ve FB2048 deneylerini tamamlandıktan sonra ilgili bölümlere eklemek;
  mevcut sonuçların yöntem atfını değiştirmemek.
- İlave seed ve clean toleransını sonuçlara göre eşik uydurmadan tanımlamak.
- Eski SDXL görselleri varsa arşivden geri kazanmak; bulunmuyorsa nitel örnek
  ve yeniden üretilebilirlik sınırını açık bırakmak.
- Yöntem tekrarlanabilirliği için tam degradation aralıkları, class-specific
  SDXL override'ları, model revision'ları, prompt/scene matrisi ve yazılım
  kaydını ek materyalde toplamak. Bunların tamamını ana metne yığmamak.
- Tezden yerel INSP-MOT-DET kopyasına frame çıkarımı, easy/hard ayrımı,
  video/sequence bağımsızlığı ve olası frame korelasyonu ayrıntılarını
  kaynaklarıyla doğrulamak. Mevcut envanter bunu tek başına kanıtlamaz.
- TeX/BibTeX derlemesi, float sırası, taşan kutular, URL satır kırılması ve
  baskı boyutunda okunabilirlik: ortamda derleyici olmadığı için henüz yapılmadı.

Önerilen sonraki revizyon: önce Introduction'ın araştırma sorusu ve contribution
paragrafını birlikte netleştirmek; ardından Methods anlatımını dondurup yöntem
şeması ve sınıf heatmap'ini hazırlamak. Abstract ve Conclusion son deney
matrisi belli olduğunda yeniden yazılmalıdır.

## 25 Kasım 2026 — Kaynak havuzunu sürümler arasında koruma notu

Kullanıcı kararı `SOURCE_POOL_POLICY.md` ve `source_pool_policy.tex` içinde
kaydedildi. `main.tex` ongoing-work kısmı bu paragrafı çağırıyor: önceki uygun
arka planlar yeni sürüm çıktılarıyla birlikte ortak son kabul ölçütlerinden
geçecek; önceki kaynakların tümü yalnızca test sayılmayacak ve finalde kullanım
ilk kaynak kabulüyle garanti edilmeyecek. Finalde sürüm bazlı kaynak sayıları ve
aday kökeni raporlanacak. Eşleştirilmiş kontrol açık/kapalı denemelerinin iki
korelasyonlu üyesi aynı final sette bağımsız arka plan olarak sayılmayacak.
Yeni 8 çiftlik geometri pilotu GPU'da henüz çalışmadı; bu not yeni detector sonucu
iddiası eklemez. Mevcut Overleaf zip'i bu kaynak değişikliği için yeniden paketlenmedi.

## 25 Kasım 2026 — Eşleştirilmiş arka plan denemesi sonucu

`BACKGROUND_LAYOUT_DIAGNOSTIC_20261125.md` tüm 8 çifti ve ret/kabul paydalarını
kaydeder. Kontrol kapalı 4/8, Canny açık 1/8 geçti; önceden belirlenen büyütme
koşulu sağlanmadı. Beş kaynak kaliteyi geçti, aynı çiftten iki görsel sayılmadan
dört bağımsız kaynak havuza eklendi (3 kontrol kapalı + 1 açık). Aktif arka plan
sayısı 94 oldu. Bu nitel geliştirme sonucu detector başarısı iddiası değildir;
başarısız koşul sonraki rapordan çıkarılmamalıdır.
