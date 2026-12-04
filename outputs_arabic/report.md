# Laporan: Deteksi Subjektivitas Kalimat Berita Arab

**Tugas**: klasifikasi biner tingkat kalimat, `OBJ` (objektif) vs `SUBJ` (subjektif)
**Bahasa**: Arab (dialek MSA / berita)
**Metrik utama**: macro-F1
**Tanggal**: 4 Desember 2026
**Kode dan artefak**: <https://github.com/Larc-n/CheckThat-Task-1-Subjectivity>

---

## 1. Ringkasan

Laporan ini mendokumentasikan implementasi dan evaluasi pipeline deteksi
subjektivitas kalimat berita berbahasa Arab. Pendekatan mengikuti bagian Arab
dari `docs/proposal.md`:

1. tiga model encoder Arab (MARBERTv2, AraBERTv2, AraELECTRA) di-fine-tune
   dengan *class-weighted cross-entropy*;
2. cabang fitur leksikal (E2), fitur sentimen (E3), dan ablasi loss
   class-weighted CE versus focal (E4/E5);
3. prediksi probabilitas model digabung dengan *weighted soft voting* (E6);
4. ambang keputusan dikalibrasi secara bersarang (*nested*) per fold.

Validasi memakai 5-fold `StratifiedGroupKFold` berkelompok per artikel pada
gabungan train + dev (2.913 baris, 665 grup artikel). Bobot ensemble dan ambang
dibekukan sebelum menyentuh data uji. E6 dinilai sekali pada test; E3–E5
masing-masing mendapat satu kali penilaian test setelah konfigurasi dibekukan.

**Hasil utama**

| Sistem | OOF (CV) | dev-test | test |
|---|---:|---:|---:|
| MARBERTv2 (E1a, model tunggal terbaik) | 0,5674 | 0,5269 | — |
| E3 sentiment concat | 0,5667 | 0,5281 | 0,5299 |
| E4 weighted CE | 0,5618 | 0,5349 | 0,5144 |
| E5 focal | 0,5596 | 0,5213 | 0,5249 |
| E6 ensemble MARBERTv2 0,8 + AraELECTRA 0,2, ambang 0,48 | **0,5751** | 0,5350 | **0,5516** |

Pada ambang netral 0,5, ensemble memperoleh **0,5671** pada test. Target 0,57 di
awal tidak tercapai pada ambang beku hasil kalibrasi. Tidak ada perubahan ambang
setelah label test dibaca, karena itu akan melanggar protokol evaluasi.

---

## 2. Latar belakang dan tujuan

Subjektivitas kalimat adalah apakah sebuah kalimat menyampaikan opini, penilaian,
atau sikap (`SUBJ`), atau hanya melaporkan fakta (`OBJ`). Pada berita Arab,
sinyal subjektif sering muncul sebagai:

- kutipan langsung dan atribusi ("قال إن..." / "ia mengatakan bahwa...");
- kata sifat evaluatif dan bentuk elatif (أفضل، الأكثر);
- retorika dan pertanyaan;
- negasi dan *hedging*.

Tujuan teknis:

1. membangun klasifikasi biner yang tahan terhadap kebocoran artikel;
2. membandingkan tiga encoder Arab pada protokol yang sama;
3. menguji apakah fitur leksikal/POS menambah informasi di luar encoder;
4. mengukur ensemble dan kalibrasi ambang secara jujur;
5. melaporkan hasil test satu kali tanpa penyetelan.

---

## 3. Dataset

Empat berkas TSV berheader dengan kolom `sentence_id`, `sentence`, `label`.
Label berupa string literal `OBJ` / `SUBJ`. Berkas test berisi tanda kutip di
dalam kalimat sehingga parsing harus memakai `csv`/`pandas` dengan
`sep="\t"`, bukan `split("\t")`.

| Split | Baris | OBJ | SUBJ | % SUBJ | Artikel | Dipakai |
|---|---:|---:|---:|---:|---:|---|
| train | 2.446 | 1.391 | 1.055 | 43,1% | 639 | latih |
| dev | 467 | 266 | 201 | 43,0% | 295 | latih (CV) |
| dev_test | 748 | 425 | 323 | 43,2% | 386 | evaluasi antara |
| test | 1.036 | 727 | 309 | 29,8% | 1.036 | evaluasi akhir |
| test_unlabeled | 1.036 | — | — | — | 1.036 | inferensi |

Catatan data:

- **SHA-256**: 5/5 berkas cocok dengan `data/README.md`, diverifikasi ulang di
  dalam kernel Kaggle.
- **`sentence_id` tidak unik**: `Almayadeen_1_1` muncul dua kali di train dengan
  teks berbeda. Semua penggabungan memakai `row_id`/posisi baris, bukan
  `sentence_id`.
- **Duplikat**: tidak ada duplikat persis; 7 grup duplikat setelah normalisasi,
  4 di antaranya berlabel konflik (dibiarkan, karena bagian dari noise).
- **Kebocoran artikel**: dev berbagi 91,2% artikel dengan train, dev-test 87,0%,
  test 0%. Karena itu validasi silang dilakukan berkelompok per artikel agar
  estimasi tidak optimistis.
- **Lisensi**: CC BY-NC-SA 4.0, hanya untuk penggunaan non-komersial.
- **Kappa antar-anotator**: 0,538, sehingga sebagian galat berasal dari noise
  label dan bukan dari model.

Distribusi kelas test (70,2% OBJ) berbeda dari train/dev (≈57% OBJ). Ini penting
saat membaca hasil kalibrasi di Bagian 7.

---

## 4. Metodologi

Ruang lingkup memakai rangkaian eksperimen E0–E6: baseline resmi (E0), tiga
encoder Arab (E1a–E1c), cabang leksikal bergerbang (E2), fitur sentimen (E3),
ablasi loss class-weighted CE versus focal (E4 dan E5), serta ensemble (E6).
Semua keputusan metode memakai OOF dan dev-test; test hanya dibaca setelah
konfigurasi dibekukan.

### 4.1 Praproses

Teks encoder hanya dibersihkan ringan (HTML unescape, normalisasi spasi,
penyeragaman tanda kutip). Cabang leksikal memakai normalisasi lebih agresif:
hapus diakritik dan tatweel, seragamkan alef/ya/ta marbuta, dan seragamkan
tanda kutip. Normalisasi agresif tidak diberikan ke encoder agar tokenisasi
pra-latih tidak rusak.

### 4.2 Fitur leksikal (cabang gated)

Blok fitur berdimensi 5.028:

| Komponen | Dimensi | Keterangan |
|---|---:|---|
| char TF-IDF 3–5 gram | 5.000 | `max_features=5000`, `min_df=2`, `sublinear_tf=True`, dilatih per fold |
| POS Universal Dependencies | 17 | rasio 17 tag UD dari CAMeL Tools CALIMA (`calima-msa-r13`), di-cache di `data/arabic/features/pos_ar.tsv` |
| Lexicon cue | 11 | rasio atribusi, negasi, hedging, kata tanya, elatif, kepadatan kutipan, `؟`, `!`، `،`, log jumlah token, log jumlah karakter |

TF-IDF di-fit **hanya pada fold latih** setiap iterasi, sehingga tidak ada
kebocoran kosakata dari fold validasi.

### 4.3 Model encoder

| Nama | Checkpoint Hugging Face | Jenis |
|---|---|---|
| MARBERTv2 | `UBC-NLP/MARBERTv2` | BERT (dialek + MSA) |
| AraBERTv2 | `aubmindlab/bert-base-arabertv2` | BERT (MSA) |
| AraELECTRA | `aubmindlab/araelectra-base-discriminator` | ELECTRA |

Semua memakai kepala klasifikasi 2 kelas di atas vektor `[CLS]`.

### 4.4 Cabang gated (eksperimen E2)

E2 menambahkan *residual* leksikal yang dikendalikan gate:

```text
h        = encoder([CLS])                       # hidden_size
lex      = ReLU(Linear_5028→64(extra))          # 64 dimensi
g        = sigmoid(Linear_{hidden+64→1}([h; lex]) + b),  b = −2,0
fused    = h + g · tanh(Linear_{64→hidden}(lex))
logits   = Linear_{hidden→2}(Dropout(fused))
```

Bias gate diinisialisasi −2,0 agar cabang leksikal mulai dalam keadaan hampir
tertutup dan hanya terbuka bila benar-benar membantu. Model dilatih penuh
(end-to-end), termasuk encoder.

### 4.5 Fitur sentimen (E3)

E3 memakai tiga fitur beku dari
`CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment`:

| Fitur | Keterangan |
|---|---|
| polaritas | `p(positive) − p(negative)` |
| netral | `p(neutral)` |
| keyakinan | `max(p(positive), p(negative), p(neutral))` |

Fitur diskalakan dengan mean dan standar deviasi fold latih, lalu
dikonkatenasikan dengan vektor `[CLS]` sebelum kepala klasifikasi. Model
sentimen tidak dilatih ulang, sehingga tidak ada label sentimen baru.

### 4.6 Ablasi loss (E4 dan E5)

E4 dan E5 memakai MARBERTv2 yang sama, tanpa label smoothing. E4 memakai
class-weighted cross-entropy; E5 memakai focal loss dengan `gamma=2` dan bobot
kelas yang sama. Hanya fungsi loss yang berbeda, sehingga selisih macro-F1
dapat diatribusikan ke focal loss.

### 4.7 Konfigurasi pelatihan

| Parameter | Nilai |
|---|---|
| Seed | 42 + nomor fold |
| `max_len` | 128 token |
| Batch size | 8 |
| Gradient accumulation | 4 (batch efektif 32) |
| Learning rate | 2e-5 |
| Optimizer | AdamW, weight decay 0,01 |
| Epoch maksimum | 8 |
| Early stopping | patience 2, metrik val macro-F1 |
| Scheduler | linear warmup 10% |
| Loss | class-weighted cross-entropy, label smoothing 0,05 |
| Loss ablation | E4: weighted CE tanpa smoothing; E5: focal `gamma=2` |
| Gradient clipping | 1,0 |

Probabilitas out-of-fold (OOF) diambil dari epoch terbaik setiap fold
(berdasarkan macro-F1 validasi fold tersebut). Kalimat terpanjang dalam data
adalah 106 token, sehingga `max_len=128` tidak memotong satu pun kalimat.

### 4.8 Validasi silang berkelompok

- `StratifiedGroupKFold`, 5 fold, grup = `article_id`.
- Data: train + dev digabung = 2.913 baris, 665 grup artikel.
- Fold dibekukan di `data/arabic/folds.csv` agar lokal dan Kaggle memakai pembagian
  identik (versi scikit-learn berbeda dapat menghasilkan fold berbeda).
- Ukuran fold: 582 / 583 / 580 / 582 / 586 baris.
- Stratifikasi menjaga rasio kelas tiap fold.

Validasi berkelompok membuat tugas lebih sulit daripada angka dev publik,
karena artikel validasi tidak pernah dilihat saat latihan.

### 4.9 Ensemble dan kalibrasi

**Weighted soft voting.** Probabilitas `SUBJ` dari beberapa model digabung:

```text
p_ensemble = Σ w_i · p_i,   Σ w_i = 1,   w_i ≥ 0
```

Bobot dicari pada grid simplex dengan langkah 0,05. Untuk dua model ada 21
kombinasi; untuk tiga model 231 kombinasi.

**Ambang bersarang (nested threshold).** Untuk setiap fold, ambang dipilih pada
empat fold lainnya (rentang 0,30–0,70, langkah 0,01), lalu diterapkan ke fold
yang ditahan. Ambang final untuk deployment adalah **median dari lima ambang
fold**.

**Evaluasi bobot yang jujur.** Pencarian bobot lalu mengevaluasi bobot terbaik
pada OOF yang sama akan optimistis. Karena itu ditambahkan
`nested_weight_predictions`: untuk setiap fold, bobot **dan** ambang dipilih
pada empat fold lain, lalu dievaluasi pada fold yang ditahan. Angka 0,5751
berasal dari skema ini, bukan dari nilai maksimum pencarian.

**Ambang netral 0,5** selalu dilaporkan sebagai pembanding, sesuai proposal.

### 4.10 Protokol evaluasi dan metrik

- Metrik: macro-F1 atas `OBJ` dan `SUBJ` (kedua kelas berbobot sama).
- Interval kepercayaan: bootstrap 2.000 resampel.
- Uji signifikansi: paired bootstrap dan McNemar terhadap model tunggal terbaik.
- Dev-test dinilai **sekali** setelah bobot dan ambang dibekukan.
- E3–E5 dinilai sekali pada test setelah konfigurasi dibekukan; tidak ada
  pemilihan model atau ambang memakai label test.
- Semua prediksi diverifikasi sejajar baris dengan berkas label sebelum dinilai.

---

## 5. Pipeline

### 5.1 Alur end-to-end

```mermaid
flowchart TD
    A["data/*.tsv<br/>train 2.446 · dev 467<br/>dev-test 748 · test 1.036"] --> B["Audit<br/>SHA-256 · duplikat · kebocoran artikel"]
    B --> C["data/arabic/folds.csv<br/>5-fold StratifiedGroupKFold<br/>2.913 baris · 665 grup artikel"]
    C --> D["Blok fitur leksikal<br/>char TF-IDF 3–5 · POS 17 · cue 11"]
    C --> E["Fine-tune MARBERTv2<br/>5 fold"]
    C --> F["Fine-tune AraBERTv2<br/>5 fold"]
    C --> G["Fine-tune AraELECTRA<br/>5 fold"]
    D --> H["E2: cabang gated<br/>MARBERTv2 + gate"]
    C --> S["E3: fitur sentimen<br/>CAMeL 3D + concat"]
    E --> S
    C --> L["E4/E5: ablasi loss<br/>weighted CE vs focal"]
    E --> L
    E --> I["OOF 2.913 + prediksi dev-test/test"]
    F --> I
    G --> I
    H --> I
    S --> I
    L --> I
    I --> J["Grid bobot simplex<br/>step 0,05"]
    J --> K["Ambang bersarang per fold<br/>0,30–0,70 · step 0,01"]
    K --> L["Bekukan bobot 0,8/0,2<br/>dan median ambang 0,48"]
    L --> M["Skor dev-test sekali"]
    L --> N["Skor test sekali"]
    M --> O["Laporan: CV · ablation · error analysis"]
    N --> O
```

### 5.2 Arsitektur cabang gated (E2)

```mermaid
flowchart LR
    T["Kalimat Arab"] --> TK["Tokenizer<br/>max_len 128"]
    T --> NM["Normalisasi leksikal agresif"]
    TK --> ENC["Encoder<br/>MARBERTv2"]
    ENC --> CLS["Vektor [CLS]<br/>hidden_size"]
    NM --> TF["char TF-IDF 3–5<br/>5.000 fitur"]
    NM --> POS["POS UD<br/>17 tag"]
    NM --> CUE["Lexicon cue<br/>11 fitur"]
    TF --> LEX["Dense 5.028 → 64<br/>ReLU"]
    POS --> LEX
    CUE --> LEX
    CLS --> GATE["Gate sigmoid<br/>bias awal −2,0"]
    LEX --> GATE
    CLS --> FUSE["fused = CLS + g · tanh(W·lex)"]
    GATE --> FUSE
    FUSE --> CLF["Classifier<br/>OBJ / SUBJ"]
```

### 5.3 Fitur sentimen dan ablasi loss

E3 menambahkan tiga fitur sentimen beku ke vektor `[CLS]`:

```text
sent   = [p_pos − p_neg, p_neutral, max_prob]   # CAMeL sentiment, 3 dimensi
logits = Linear_{hidden+3→2}([CLS; sent])
```

Skaler fit hanya pada fold latih. E4 dan E5 memakai arsitektur yang sama
dengan E1a; perbedaannya hanya class-weighted CE (E4) versus focal loss
(`gamma=2`, E5), keduanya tanpa label smoothing.

### 5.4 Protokol evaluasi dan test terkunci

```mermaid
flowchart TD
    O["OOF 2.913 baris"] --> W["Cari bobot ensemble<br/>pada OOF"]
    W --> NW["Uji bobot secara<br/>leave-one-fold-out"]
    NW --> CH["Pilih bobot final<br/>MARBERT 0,8 + AraELECTRA 0,2"]
    CH --> TH["Median ambang fold<br/>= 0,48"]
    TH --> FZ["Bekukan artefak"]
    FZ --> DT["dev-test 748 baris<br/>dinilai sekali"]
    FZ --> TS["E6 test 1.036 baris<br/>dinilai sekali"]
    FZ --> AB["E3–E5 test 1.036 baris<br/>satu kali setelah freeze"]
    DT --> RP["artifacts/ara/reports/ensemble.md"]
    TS --> RP
    AB --> RP
```

---

## 6. Hasil

### 6.1 Baseline

Baseline resmi mengikuti bahasa lain: `paraphrase-multilingual-MiniLM-L12-v2`
+ `LogisticRegression(class_weight="balanced")`, dilatih pada `train` (2.446
baris) saja dan dievaluasi pada ambang 0,5. Model yang sama juga dijalankan
dengan 5-fold grouped OOF; angka OOF itu hanya dipakai sebagai pembanding pada
tabel ablasi CV, bukan sebagai baris baseline resmi.

| Split | Macro-F1 | SUBJ-F1 | SUBJ-P | SUBJ-R | Akurasi |
|---|---:|---:|---:|---:|---:|
| dev (467) | 0,5027 | 0,4665 | 0,4353 | 0,5025 | 0,5054 |
| dev-test (748) | 0,5306 | 0,5042 | 0,4648 | 0,5511 | 0,5321 |
| test (1.036) | 0,5045 | 0,3571 | 0,3103 | 0,4207 | 0,5483 |

Baseline ini menjadi batas bawah resmi. Pada test, E3–E5 dan ensemble E6
dibandingkan dengan angka 0,5045; E1a–E1c tidak dinilai ulang pada test.

### 6.2 Hasil per backbone

Macro-F1 validasi per fold (ambang 0,5):

| Fold | AraBERTv2 (E1b) | MARBERTv2 (E1a) | AraELECTRA (E1c) |
|---|---:|---:|---:|
| 0 | 0,5246 | 0,5696 | 0,5444 |
| 1 | 0,5352 | 0,5515 | 0,5169 |
| 2 | 0,5343 | 0,5398 | 0,5326 |
| 3 | 0,5562 | 0,5859 | 0,5702 |
| 4 | 0,5997 | 0,5805 | 0,5436 |
| **OOF** | **0,5553** | **0,5674** | **0,5469** |
| Nested | 0,5532 | 0,5655 | 0,5404 |
| F1 SUBJ | 0,4872 | 0,4865 | 0,4441 |
| F1 OBJ | 0,6234 | 0,6484 | 0,6497 |

MARBERTv2 adalah model tunggal terbaik. Rentang antar-fold besar
(0,52–0,60), menandakan variansi fold nyata; perbedaan di bawah ±0,02 tidak
boleh dianggap bukti kuat.

### 6.3 Ablasi cabang gated (E2)

E2 dilatih pada Kaggle T4 (12,7 menit untuk 5 fold).

| Fold | Macro-F1 |
|---|---:|
| 0 | 0,5593 |
| 1 | 0,5407 |
| 2 | 0,5605 |
| 3 | 0,5584 |
| 4 | 0,5562 |
| **OOF** | **0,5565** |

Rata-rata gate pada data validasi ≈ **0,12** (skala 0–1). Artinya model belajar
menutup cabang leksikal hampir sepanjang waktu. E2 **tidak** mengalahkan
MARBERTv2 biasa (0,5674): selisih −0,011. Cabang TF-IDF/POS/cue tidak memberi
informasi tambahan yang tidak sudah ditangkap encoder.

### 6.4 Fitur sentimen dan ablasi loss (E3–E5)

E3, E4, dan E5 memakai MARBERTv2 pada fold yang sama. E4 adalah kontrol
class-weighted CE tanpa smoothing; E3 menambahkan tiga fitur sentimen; E5
mengganti loss dengan focal. Test dinilai pada ambang 0,5.

| Eksperimen | OOF | Nested OOF | Dev-test | Test | Test SUBJ-F1 | T* |
|---|---:|---:|---:|---:|---:|---:|
| E3 sentiment concat | 0,5667 | 0,5631 | 0,5281 | 0,5299 | 0,4037 | 0,50 |
| E4 weighted CE | 0,5618 | 0,5587 | 0,5349 | 0,5144 | 0,4454 | 0,49 |
| E5 focal | 0,5596 | 0,5596 | 0,5213 | 0,5249 | 0,4634 | 0,50 |

Perbandingan berpasangan:

| Perbandingan | Split | Delta | CI 95% | p |
|---|---|---:|---:|---:|
| E3 vs E4 | OOF nested | +0,0048 | [−0,0141; +0,0236] | 0,625 |
| E3 vs E4 | dev-test | −0,0065 | [−0,0331; +0,0205] | 0,637 |
| E3 vs E4 | test | +0,0156 | [−0,0071; +0,0393] | 0,185 |
| E5 vs E4 | OOF nested | +0,0009 | [−0,0170; +0,0189] | 0,924 |
| E5 vs E4 | dev-test | −0,0132 | [−0,0388; +0,0127] | 0,333 |
| E5 vs E4 | test | +0,0103 | [−0,0096; +0,0309] | 0,325 |

Tidak ada bukti bahwa fitur sentimen atau focal loss menaikkan macro-F1.
E3 sedikit di atas E4 pada OOF dan test, tetapi lebih rendah pada dev-test dan
selisihnya berada di dalam noise fold. E5 juga tidak konsisten: +0,0103 pada
test, tetapi −0,0132 pada dev-test; delta OOF bersarang hanya +0,0009.

### 6.5 Ensemble

Pencarian bobot pada OOF memilih:

| Model | Bobot |
|---|---:|
| MARBERTv2 | 0,80 |
| AraELECTRA | 0,20 |
| AraBERTv2 | 0,00 |
| E2 gated | 0,00 |

Ambang hasil median lima fold: **0,48**. Perbedaan prediksi MARBERTv2 vs
AraELECTRA pada OOF: 27,7%, cukup beragam untuk saling melengkapi.

| Ensemble | OOF |
|---|---:|
| Bobot sama (1/3 setiap model) | 0,5565 |
| Bobot terpilih, ambang bersarang | 0,5751 |
| Bobot terpilih, t=0,5 | 0,5628 |
| Bobot terpilih, ambang 0,48 | 0,5751 |

Interval kepercayaan 95% untuk 0,5751: **[0,5573; 0,5930]**.

Confusion matrix OOF pada ambang 0,48 (baris = gold, kolom = prediksi):
`[[1026, 631], [588, 668]]`.

Macro-F1 per fold pada ambang 0,48: 0,5750 / 0,5488 / 0,5358 / 0,6116 / 0,5879.

Perbandingan dengan MARBERTv2 pada ambang yang sama (0,48):

- menang di **5 dari 5 fold**, rata-rata selisih +0,0193 (SD 0,0194);
- paired bootstrap: +0,0156, CI 95% [+0,0042; +0,0276], p = 0,005;
- McNemar: 192 baris hanya benar di ensemble vs 132 hanya benar di MARBERT,
  p = 0,001.

Terhadap MARBERTv2 pada ambang terbaiknya (t=0,5, 0,5674), keunggulan ensemble
menjadi +0,0077.

Terhadap baseline E0 pada test, ensemble E6 (ambang 0,48) memperoleh
**+0,0473** (CI 95% [+0,0079; +0,0869], p = 0,013). Pada ambang 0,5 untuk
keduanya, selisihnya **+0,0629** (CI 95% [+0,0221; +0,1031], p = 0,002).
Ini bukti bahwa variasi arsitektur dan ensemble mengalahkan baseline resmi,
bukan hanya perbedaan satu split.

### 6.6 Dev-test dan test

| Split | t=0,5 | Ambang beku 0,48 | CI 95% (0,48) |
|---|---:|---:|---:|
| OOF (2.913) | 0,5628 | 0,5751 | [0,5573; 0,5930] |
| dev-test (748) | 0,5281 | 0,5350 | [0,5006; 0,5686] |
| test (1.036) | **0,5671** | **0,5516** | [0,5228; 0,5794] |

Rincian per kelas pada ambang beku:

| Split | Kelas | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| dev-test | OBJ | 0,5981 | 0,6024 | 0,6002 | 425 |
| dev-test | SUBJ | 0,4719 | 0,4675 | 0,4697 | 323 |
| test | OBJ | 0,7871 | 0,5186 | 0,6252 | 727 |
| test | SUBJ | 0,3716 | 0,6699 | 0,4781 | 309 |

Confusion matrix (baris = gold, kolom = prediksi, urutan `[OBJ, SUBJ]`):

```text
dev-test   [[256, 169],
            [172, 151]]

test       [[377, 350],
            [102, 207]]
```

Akurasi: dev-test 54,4%, test 56,4%.

### 6.7 Catatan penting tentang angka test

1. **Ambang 0,48 lebih buruk dari 0,5 pada test** (0,5516 vs 0,5671), walau
   lebih baik pada CV (0,5751 vs 0,5628). Ambang tetap dipakai apa adanya
   karena sudah dibekukan sebelum label test dibaca. Mengubahnya setelah
   melihat hasil test adalah penyetelan pada test dan tidak dilakukan.
2. **dev-test lebih rendah dari test**, meskipun 87% artikel dev-test ada di
   train. Penjelasan paling masuk akal: dev-test punya proporsi SUBJ lebih
   tinggi (43,2% vs 29,8%) dan model lebih lemah pada SUBJ; ditambah variansi
   split tunggal. CI kedua split saling tumpang tindih.
3. **Target 0,57 tidak tercapai** pada ambang beku. Pada t=0,5 angkanya 0,5671,
   masih di bawah target dan di dalam rentang noise.
4. **E3–E5 dinilai pada t=0,5** untuk ablasi fitur/loss. Kalibrasi ambang tidak
   diterapkan pada ketiganya agar perbandingan tidak dicampur dengan perbedaan
   threshold.

---

## 7. Pembahasan

### 7.1 Mengapa kalibrasi tidak terbawa ke test

Ambang 0,48 dipilih karena menaikkan recall SUBJ pada OOF, tempat prior SUBJ
43,1%. Test hanya 29,8% SUBJ. Ambang yang lebih rendah membuat model lebih
mudah memprediksi SUBJ, sehingga pada test yang didominasi OBJ terjadi banyak
false positive SUBJ (350 dari 727 OBJ salah diprediksi SUBJ). Precision SUBJ
jatuh ke 0,3716.

Ini adalah kasus *prior shift*: kalibrasi ambang mengasumsikan distribusi kelas
sama dengan data kalibrasi. Solusi yang benar adalah kalibrasi sadar-prior
(misalnya estimasi prior target tanpa label), bukan menyetel ambang di test.
Implementasi EM prior yang ada saat ini rusak (lihat 9.1), sehingga varian itu
tidak dipakai.

### 7.2 Mengapa gate menutup

Gate mulai dengan bias −2,0 (sigmoid ≈ 0,12) dan tetap sekitar 0,12 setelah
latihan. Dua kemungkinan:

- encoder sudah menangkap sinyal leksikal yang sama, sehingga residual tidak
  menambah loss benefit;
- fitur TF-IDF 5.000 dimensi relatif renggang dan proyeksinya ke 64 dimensi
  kehilangan detail.

Hasilnya konsisten: E2 lebih buruk 0,011 dari MARBERTv2 biasa. Ini temuan
negatif yang valid, bukan bug: gate memang belajar menolak cabang tersebut.

### 7.3 Mengapa sentimen dan focal tidak membantu

E3 tidak memberi kenaikan yang konsisten. Fitur sentimen dari model CAMeL
memberi sinyal polaritas, tetapi label subjektivitas berita tidak identik
dengan polaritas: kalimat faktual dapat memuat kata negatif, dan kutipan
subjektif dapat memuat kata netral. Delta E3 vs E4 hanya +0,0048 pada OOF
(p = 0,625) dan berubah tanda pada dev-test, sehingga tidak ada bukti efek.

Focal loss juga tidak membantu. E5 dan E4 memakai arsitektur, bobot kelas, dan
fold yang sama; satu-satunya perbedaan adalah focal `gamma=2`. Delta OOF
+0,0009 (p = 0,924), dev-test −0,0132, dan test +0,0103 (p = 0,325). Focal
menurunkan bobot contoh yang sudah mudah, tetapi pada data ini contoh sulit
didominasi label noise (kappa 0,538), bukan imbalance yang bisa diperbaiki
dengan focal.

### 7.4 Mengapa ensemble membantu

MARBERTv2 dan AraELECTRA membuat kesalahan yang berbeda pada 27,7% baris OOF.
Pada ambang yang sama (0,48), kombinasi 0,8/0,2 menaikkan macro-F1 dari 0,5596
menjadi 0,5751. Kenaikan datang dari F1 OBJ (0,5834 → 0,6273), sementara F1 SUBJ
sedikit turun (0,5358 → 0,5229); macro-F1 naik karena kedua kelas menjadi lebih
seimbang. Uji McNemar menunjukkan pola ini bukan kebetulan (p = 0,001).

Namun ensemble tidak menyelesaikan masalah utama: kelas SUBJ tetap lemah
(precision/recall sekitar 0,5).

### 7.5 Variansi dan noise label

Kappa 0,538 berarti sebagian perbedaan label antar-anotator tidak dapat
dipelajari model. Perbedaan 0,01–0,02 antar-konfigurasi berada di dalam
kategori noise ini. Karena itu laporan ini tidak mengejar kenaikan kecil dan
tidak memilih metode berdasarkan satu fold.

---

## 8. Analisis kesalahan

Ensemble membuat **341 galat dari 748** baris dev-test (45,6%). Rincian arah:

| Arah | Jumlah |
|---|---:|
| OBJ diprediksi SUBJ (false positive) | 169 |
| SUBJ diprediksi OBJ (false negative) | 172 |

100 galat dengan keyakinan tertinggi ditulis ke `artifacts/ara/reports/error_analysis.tsv`
(kolom `category` masih kosong untuk penandaan manual) dan
`artifacts/ara/reports/error_analysis.md`.

Contoh:

| Kalimat (ringkas) | Gold | Pred | p(SUBJ) |
|---|---|---|---:|
| "المملكة الآن في مهمة لتجديد صورتها العالمية واحلال السلام..." | OBJ | SUBJ | 0,710 |
| "مع إعلان شركة فايزر ... فعال بأكثر من 90%، يبرز اسم مدير بيونتك..." | SUBJ | OBJ | 0,296 |

Pola yang terlihat dari daftar:

- kalimat berisi kutipan/atribusi sering dianggap SUBJ walau isinya faktual;
- kalimat panjang dengan banyak entitas dan angka sering dianggap OBJ walau
  memuat penilaian;
- pertanyaan retoris dan elatif masih sulit.

---

## 9. Keterbatasan dan bug yang diketahui

### 9.1 Varian EM prior rusak

`prior_variant` memperkirakan prior SUBJ test sebesar **1,0** (seharusnya
sekitar 0,3) dan memilih ambang 0,30, menghasilkan macro-F1 OOF 0,3992.
Varian ini dilaporkan di `artifacts/ara/ensemble/ensemble.json` tetapi **tidak
dipakai** untuk submission. Perlu diperbaiki sebelum dipakai ulang.

### 9.2 Keterbatasan lain

- **Baca test terkunci**: E6 adalah sistem final dan dinilai sekali; E3–E5
  masing-masing mendapat satu kali penilaian test setelah konfigurasi dibekukan.
  Tidak ada pemilihan model atau ambang memakai test.
- **Tanpa seed averaging**: dipertimbangkan dan ditolak agar tetap sesuai
  proposal. Ini sumber variansi yang bisa dikurangi di masa depan.
- **Ambang tidak sadar-prior**: sumber utama penurunan performa test.
- **Sentimen domain mismatch**: model CAMeL dilatih pada data sentimen umum,
  bukan berita Arab; ini dapat menjelaskan hasil E3 yang datar.
- **POS cache** dibuat sekali dengan CAMeL Tools; kesalahan tagging ikut
  terbawa.
- **Label noise**: kappa 0,538 membatasi plafon realistis.
- **dev-test bukan test**: selisih 0,5350 vs 0,5516 menunjukkan split kecil
  mudah bergeser.

---

## 10. Reproduksi

### 10.1 Lingkungan

| Komponen | Versi |
|---|---|
| Python | 3.12.15 (lokal) / 3.13.16 (Kaggle) |
| torch | 2.15.0 (lokal, MPS) / 2.11.0+cu130 (Kaggle, CUDA 13.0) |
| transformers | 5.24.1 (lokal) / 5.20.2 (Kaggle) |
| scikit-learn | 1.9.1 (lokal) / 1.6.1 (Kaggle) |
| pandas | 3.1.1 |
| numpy | 2.5.5 (lokal) / 2.1.3 (Kaggle) |

Perangkat: Apple M1 (MPS) untuk sebagian besar backbone; Kaggle T4 untuk E2 dan E3–E5.
GPU quota Kaggle: 30 jam/minggu; terpakai ±0,85 jam untuk E3–E5.

### 10.2 Perintah utama

```bash
cd /path/to/CheckThat-Task-1-Subjectivity

# Audit data dan fold beku
python -m src.ara.cli audit

# Baseline resmi SBERT + LR (train-only; OOF tetap disimpan sebagai referensi CV)
python -m src.ara.cli baselines

# Backbone (contoh MARBERTv2; ulangi untuk AraBERTv2 dan AraELECTRA)
python -m src.ara.cli train \
  --config configs/ara/marbert.yaml --name e2_marbert_local \
  --predict-splits dev_test,test

# E2 gated (lokal atau kernel Kaggle)
python -m src.ara.cli train \
  --config configs/ara/gated_marbert.yaml --name e4_gated \
  --predict-splits dev_test,test

# E3 fitur sentimen
python -m src.ara.cli train \
  --config configs/ara/e3_sent.yaml --name e3_sent \
  --predict-splits dev_test,test

# E4/E5 ablasi loss
python -m src.ara.cli train \
  --config configs/ara/e4_wce.yaml --name e4_wce \
  --predict-splits dev_test,test
python -m src.ara.cli train \
  --config configs/ara/e5_focal.yaml --name e5_focal \
  --predict-splits dev_test,test

# Ensemble, tanpa membuka label test
python -m src.ara.cli final \
  --runs e2_marbert_local,e2_araelectra_local --score-dev-test

# Skor sekali (dev-test + test)
python -m src.ara.cli final \
  --runs e2_marbert_local,e2_araelectra_local \
  --score-dev-test --score-test

# Tabel CV, ablasi, analisis galat, publikasi
python -m src.ara.cli report --reference a1_sbert
python scripts/score_e_ara.py
python -m src.ara.cli error-analysis
python scripts/export_outputs_ara.py
```

### 10.3 Artefak

| Path | Isi |
|---|---|
| `data/arabic/folds.csv` | fold beku 5-fold |
| `data/arabic/features/pos_ar.tsv` | cache POS 17 tag, 5.733 baris |
| `data/arabic/features/sentiment/` | cache fitur sentimen CAMeL untuk E3 |
| `artifacts/ara/baselines/summary.json` | baseline resmi dev/dev-test/test + referensi OOF |
| `artifacts/ara/runs/e2_*/` | OOF, prediksi dev-test/test, checkpoint per fold |
| `artifacts/ara/runs/e4_gated/` | hasil E2 dari Kaggle |
| `artifacts/ara/runs/e3_sent/` | hasil E3 fitur sentimen |
| `artifacts/ara/runs/e4_wce/`, `e5_focal/` | hasil ablasi loss E4/E5 |
| `artifacts/ara/ensemble/ensemble.json` | bobot, ambang, metrik, CI, prior variant |
| `artifacts/ara/ensemble/task1_mono_arabic.tsv` | submission 1.036 baris |
| `artifacts/ara/reports/cv_results.csv` | tabel CV semua eksperimen |
| `artifacts/ara/reports/ablation.md` | tabel ablasi + uji signifikansi |
| `outputs_arabic/e_results.csv` | metrik split E3–E5 |
| `outputs_arabic/e_comparisons.csv` | paired bootstrap E3/E4/E5 dan E6 vs E0 |
| `artifacts/ara/reports/ensemble.md` | ringkasan ensemble |
| `artifacts/ara/reports/error_analysis.md` / `.tsv` | 100 galat teratas |
| `outputs_arabic/` | tabel ringkas, metrik, prediksi, laporan yang dipublikasikan |

---

## 11. Kesimpulan

1. Dari tiga encoder, **MARBERTv2** paling kuat (OOF 0,5674), diikuti AraBERTv2
   (0,5553) dan AraELECTRA (0,5469).
2. Cabang leksikal bergerbang **tidak membantu** (0,5565; gate ≈ 0,12).
3. Ensemble MARBERTv2 0,8 + AraELECTRA 0,2 memberi **+0,019** pada CV dengan
   bukti signifikan (p = 0,005; menang 5/5 fold).
4. Pada test satu kali, ensemble memperoleh **0,5516** pada ambang kalibrasi
   dan **0,5671** pada ambang 0,5. Target 0,57 tidak tercapai.
5. Kalibrasi ambang tidak terbawa karena pergeseran prior kelas; perbaikan yang
   masuk akal adalah kalibrasi sadar-prior, bukan penyetelan test.
6. Keterbatasan terbesar: satu split test, tanpa seed averaging, dan noise label
   (kappa 0,538).

---

## Lampiran A — Nilai konfigurasi

`configs/base.yaml`

```yaml
seed: 42
max_len: 128
batch_size: 8
grad_accum: 4
lr: 2.0e-5
epochs: 8
patience: 2
weight_decay: 0.01
label_smoothing: 0.05
warmup_ratio: 0.1
max_grad_norm: 1.0
class_weights: true
num_folds: 5
device: auto
```

`configs/gated_marbert.yaml`

```yaml
backbone: UBC-NLP/MARBERTv2
features: gated
class_weights: true
tfidf_max_features: 5000
tfidf_min_df: 2
lex_dim: 64
gate_bias: -2.0
```

## Lampiran B — Glosarium

| Istilah | Arti |
|---|---|
| **Macro-F1** | rata-rata F1 kedua kelas tanpa mempertimbangkan jumlah sampel; membuat kelas minoritas sama penting |
| **OOF** | *out-of-fold*: prediksi untuk baris yang tidak dipakai saat melatih fold tersebut |
| **Grouped CV** | validasi silang yang menjaga seluruh artikel tetap di satu fold, mencegah kebocoran gaya penulisan |
| **Soft voting** | menggabungkan probabilitas, bukan label |
| **Nested threshold** | ambang dipilih pada data latih/kalibrasi, diuji pada fold yang ditahan |
| **Gate** | nilai 0–1 yang mengatur seberapa besar cabang leksikal memengaruhi prediksi |
| **TF-IDF** | pembobotan kata/subkata berdasarkan frekuensi dan seberapa langka di korpus |
| **POS UD** | part-of-speech tag skema Universal Dependencies |
| **Bootstrap CI** | interval kepercayaan dari resampling data berulang |
| **McNemar** | uji statistik untuk dua model pada data yang sama |
| **Kappa** | tingkat kesepakatan anotator setelah koreksi kebetulan |
