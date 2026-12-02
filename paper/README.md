# IEEE çalışma taslağı — v0.1

25 Kasım 2026 tarihindeki tamamlanmış deneylere dayanır. Metin İngilizcedir;
konferans ve sayfa sınırı henüz belirlenmemiştir. Başlık, abstract, sonuç ve
contribution ifadeleri deneyler tamamlandıkça yeniden gözden geçirilecektir.
Yazar/kurum bilgisi ve funding bilgisi eklenmemiştir.

## Dosyalar

- `main.tex`: IEEE conference şablonunda ilk metin; Introduction, Related Work,
  Data and Evaluation Protocol, Synthetic Training Data, Results and Analysis,
  Limitations and Ongoing Work, Conclusion.
- `references.bib`: metne bağlanmış 14 birincil kaynak.
- `tables/`: veri bölünmeleri ve 11 tamamlanmış deneyin sonuçları.
- `figures/quantity_response.pdf`: vektörel grafik adayı; PNG önizlemesi de var.
- `REVISION_NOTES.md`: Türkçe yazım kararları, kanıt eşlemesi, grafik ve
  referans planı, açık kalan araştırma konuları.
- `evidence/`: 11 özgün değerlendirme JSON'undan türetilen tablolar ve kaynak
  SHA-256 kayıtları. Bu dizin makale metninin parçası değildir.
- `build_assets.py`: tablo, grafik ve kanıt dosyalarını yeniden üretir;
  model, eğitim veya görüntü üretimi başlatmaz.

2 Aralık 2026 ek notu: `FINAL_SOURCE_REUSE_PROTOCOL.md`, hazırlanan FB2048
üretim yöntemini ve kaynak tekrarını kayıt altına alır. Üretim veya eğitim sonucu
değildir; mevcut 11 deneyin sonuç tablolarını değiştirmez.

## Overleaf ve derleme

`overleaf_draft_v01.zip` dosyasını yeni bir Overleaf projesine yükleyip
`main.tex` dosyasını ana belge seçin. Paket yalnızca makale kaynaklarını ve
grafik adayını içerir. Ham araştırma verisi veya checkpoint içermez.

Yerel bir TeX Live/MiKTeX ortamında `paper/` dizininden:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

IEEEtran sınıfı/stili ile fontenc, cite, amsmath, amssymb, graphicx, booktabs,
xcolor ve hyperref paketleri gerekir. Bu çalışma ortamında LaTeX/BibTeX
derleyicisi bulunmadığından makalenin PDF derlemesi ve sayfa yerleşimi
doğrulanmamıştır. `quantity_response.pdf` yalnızca grafiktir.

Depo kökünden sayısal dosyaları yeniden üretmek için:

```bash
MPLCONFIGDIR=/tmp/skelkit-paper-mpl ../env_main/bin/python paper/build_assets.py
```

Script mevcut araştırma çıktılarını okur; yalnızca kendi `paper/tables`,
`paper/figures` ve `paper/evidence` dosyalarını yazar. Üretilen metrikler
0–1 ölçeğinde CSV'de saklanır; makale tablosu ve grafiğinde 100 ile çarpılır.
Değişimler yüzde puandır. Hard/Lighter için eksik AP, sıfır yapılmaz.
