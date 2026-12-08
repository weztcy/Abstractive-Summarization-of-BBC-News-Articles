# Laporan Akhir: Abstractive Summarization of BBC News Articles (XSum)

## 1. Ringkasan Hasil

Proyek ini membangun pipeline end-to-end untuk menghasilkan **ringkasan abstraktif satu kalimat berbahasa Inggris** dari artikel berita BBC pada dataset lokal XSum (`EdinburghNLP/xsum`, revisi `7d4d486c2f8ef850b1a11aead99b894ff3dd7da9`).

- **Model Terpilih:** `facebook/bart-base` (checkpoint dasar tanpa fine-tuning XSum, revisi `aadd2ab0ae0c8268c7c9693540e9904811f36177`), dilatih lanjut selama 2 epoch pada subset deterministik `20.000` contoh `train` (seed `42`, `bf16`) dengan konfigurasi decoding terpilih `beam4_len40` (`num_beams=4`, `max_new_tokens=40`, `min_new_tokens=8`, `no_repeat_ngram_size=3`, `length_penalty=1.0`).
- **Metrik Utama Aktual (Test Split Resmi Valid, `n = 11.333`):**
  - **Lead-1 Baseline:** ROUGE-1 = **16,7173**, ROUGE-2 = **1,6607**, ROUGE-L (utama) = **12,2660**, kepatuhan 1 kalimat = **100,00%**, keluaran kosong = **0,00%**.
  - **Selected Model (`facebook/bart-base`):** ROUGE-1 = **37,2269** (`+20,5096`), ROUGE-2 = **14,6172** (`+12,9565`), ROUGE-L (utama) = **29,7042** (`+17,4382`), kepatuhan 1 kalimat = **99,9912%** (11.332/11.333 contoh), keluaran kosong = **0,00%**.
- **Temuan Terpenting:**
  1. Model abstraktif `facebook/bart-base` mengungguli baseline ekstraktif Lead-1 secara signifikan di seluruh metrik dan kelompok panjang dokumen karena ringkasan XSum bersifat *extreme abstractive* (bukan salinan kalimat pertama).
  2. Sekitar sepertiga artikel valid (`33,11%` train, `32,31%` validation, `33,32%` test) melebihi batas encoder `512` token. Pemotongan input menurunkan ROUGE-L uji dari **31,0380** (non-truncated, `n = 7.557`) menjadi **27,0347** (truncated, `n = 3.776`), selisih **-4,0033** poin.
  3. Meskipun kepatuhan format 1 kalimat hampir sempurna (`99,99%`) dan skor ROUGE tinggi, pemeriksaan fakta manual pada 16 contoh (`12` contoh `test` + `4` contoh `examples/inference.jsonl`) menemukan pola halusinasi angka/entitas dan kontradiksi faktual (misalnya mengklaim terdakwa "found guilty" padahal masih dalam proses persidangan, atau menyebut "bonus point win" padahal artikel menyatakan gagal meraih bonus point).

---

## 2. Data dan Pembagian

### Sumber, Revisi, dan Skema
Dataset dimuat langsung dari direktori lokal `dataset/` menggunakan `datasets.load_from_disk("dataset")` dan diverifikasi cocok dengan `dataset/manifest.json` serta `dataset/<split>/dataset_info.json`:
- **Repositori & Konfigurasi:** `EdinburghNLP/xsum`, config `default`, revisi `7d4d486c2f8ef850b1a11aead99b894ff3dd7da9`.
- **Kolom & Tipe:** `document` (`string`), `summary` (`string`), `id` (`string`).

### Audit Kualitas, Duplikasi, dan Kebocoran
Audit dijalankan atas seluruh **226.711** baris awal dengan kunci kanonik `Unicode NFKC` + perapian whitespace (`canonical_doc_key`):
- **ID Kosong atau Ganda:** `0` ID kosong; `0` ID ganda di dalam maupun lintas split.
- **Baris Kosong:** `28` `document` kosong di `train`, `5` di `validation`, dan `1` di `test` (`0` `summary` kosong). Seluruhnya dikeluarkan dengan alasan `empty_document`.
- **Duplikasi Dokumen & Kebocoran Lintas Split:** Ditemukan **54** kelompok dokumen non-kosong yang berulang (`244` baris), termasuk **13** kelompok lintas split dan **23** kelompok dengan referensi (`summary`) berbeda pada teks dokumen identik (umumnya halaman placeholder BBC seperti `"This breaking news story is being updated..."` atau galeri foto).
- **Aturan Pembersihan dan Pencegahan Kebocoran:**
  1. Prioritas split: `test > validation > train`. Seluruh baris `test` yang valid (`11.333`) dipertahankan.
  2. Salinan di `validation` yang dokumen kanoniknya identik dengan `test` dikeluarkan (`1` baris: `cross_split_duplicate_in_test`).
  3. Salinan di `train` yang dokumen kanoniknya muncul di `test` (`43` baris) atau `validation` (`55` baris) dikeluarkan.
  4. Di dalam `train`, salinan duplikat berikutnya dikeluarkan sambil mencatat apakah ringkasannya berbeda (`38` baris `intra_train_duplicate_conflicting_summary`) atau sama (`49` baris `intra_train_duplicate_same_summary`).

### Tabel Ukuran Split Sebelum dan Sesudah Penyaringan

| Split | Awal | Valid Bersih | Dikeluarkan (Cleaning) | Subset Aktif Akhir | Median / p95 Dokumen (kata) | Median / p95 Ringkasan (kata) | Ref 1-Kalimat (%) | Terpotong >512 tok (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 204.045 | 203.832 | 213 | 20.000 (subset) | 295 / 927 | 21 / 29 | 99,99% | 33,11% (67.487) |
| `validation` | 11.332 | 11.326 | 6 | 1.500 (stratified) | 292 / 920,75 | 21 / 29 | 100,00% | 32,31% (3.659) |
| `test` | 11.334 | 11.333 | 1 | 11.333 (penuh) | 295 / 926 | 21 / 29 | 99,99% | 33,32% (3.776) |

- **Cakupan Subset & Batas Kelompok:** Karena keterbatasan waktu komputasi pada satu GPU laptop (RTX 3060 6 GB VRAM), pelatihan dan penyapuan decoding dibatasi secara deterministik (`seed=42`) sebelum pemodelan pada `20.000` baris `train` dan `1.500` baris `validation`. Subset `validation` diambil secara **stratified** berdasarkan tersil panjang dokumen (dalam kata) yang dihitung **hanya dari `train` valid** (`short <= 217`, `medium <= 408`, `long > 408`), menghasilkan `502 short`, `510 medium`, dan `488 long` di `validation`. Evaluasi akhir menggunakan **seluruh 11.333 artikel `test` yang valid** (`3.789 short`, `3.755 medium`, `3.789 long`) sehingga cakupan uji resmi terjaga penuh.
- **Distribusi Token Hilang Akibat Truncation (`max_input_length=512`, tokenizer `facebook/bart-base`):**
  - `train` valid: median `371` token, p95 `1.166` token; pada artikel terpotong (`67.487`), token hilang memiliki median `255`, mean `358,79`, p95 `1.016`, maks `34.571`.
  - `validation` valid: median `367` token, p95 `1.153` token; pada artikel terpotong (`3.659`), token hilang memiliki median `251`, mean `350,86`, p95 `990,3`, maks `5.935`.
  - `test` valid: median `372` token, p95 `1.170` token; pada artikel terpotong (`3.776`), token hilang memiliki median `246,5`, mean `360,74`, p95 `1.058,25`, maks `12.981`.

---

## 3. Metode

- **Lingkungan & Perangkat Komputasi:**
  - OS: Windows 11 (`Windows-11-10.0.26300-SP0`), RAM: `15,86 GB`, Ruang disk bebas: `560,04 GB`, CPU: `16` threads.
  - Lingkungan virtual: `.venv` dengan **Python 3.15.2**, **PyTorch `2.14.1+cu130`**, **`transformers==4.57.6`**, **`datasets==4.5.0`**, **`rouge-score==0.1.2`**, **`matplotlib==3.11.2`**, **`streamlit==1.68.0`**.
  - Perangkat pelatihan/inferensi: **NVIDIA GeForce RTX 3060 Laptop GPU (6,0 GB VRAM)** dengan presisi `bf16` aktif.
- **Preprocessing & Segmentasi Kalimat:**
  - Normalisasi menggunakan Unicode `NFKC` dan perapian whitespace (`" ".join(nfkc.split())`) dengan tetap mempertahankan nama, angka, dan tanda baca.
  - Segmentasi kalimat deterministik berbasis aturan (`src/text_utils.py`): melindungi singkatan bahasa Inggris umum (`Mr.`, `Mrs.`, `Dr.`, `U.S.`, `U.K.`, `e.g.`, nama bulan, dll.), angka desimal, dan inisial huruf tunggal sebelum memecah pada tanda akhir kalimat `[.!?]` yang diikuti spasi dan huruf kapital/angka/kutipan pembuka, dengan fallback ke keseluruhan teks bersih apabila tidak ada pemisah yang cocok.
  - Batas encoder `max_input_length = 512` (right truncation) dan batas target `max_target_length = 64`; padding dilakukan secara dinamis per batch melalui `DataCollatorForSeq2Seq` dengan `label_pad_token_id = -100` agar token padding target dikeluarkan dari perhitungan loss.
- **Baseline & Kandidat Model:**
  - **Baseline (`lead1`):** Mengambil kalimat pertama dari dokumen bersih menggunakan aturan segmentasi deterministik di atas (`outputs/models/lead1/config.json`).
  - **Kandidat Utama (`facebook/bart-base`):** Model encoder–decoder 139M parameter tanpa fine-tuning XSum. Dilatih dengan `AdamW` (`learning_rate = 3e-5`, `weight_decay = 0.01`, linear scheduler, `warmup_steps = 125`), `per_device_train_batch_size = 8`, `gradient_accumulation_steps = 2` (effective batch = `16`), `epochs = 2.0` (`2.500` langkah, durasi `1.538,58` detik / ~25,6 menit), `seed = 42`. Checkpoint terbaik berdasarkan `eval_loss` validasi adalah `checkpoint-2500` (`eval_loss = 1,9600`).
- **Prosedur Pemilihan & Pengaturan Keluaran 1 Kalimat:**
  - Pada `validation` (`n = 1.500`), empat variasi decoding (`greedy_len40`, `beam2_len40`, `beam4_len40`, `beam4_len56_lp08`) dibandingkan dengan batas keluaran ringkas (`max_new_tokens = 40` atau `56`, `min_new_tokens = 8`, `no_repeat_ngram_size = 3`) untuk mendukung target satu kalimat (p99 panjang target XSum adalah `48` token, p95 `39` token).
  - Konfigurasi **`beam4_len40`** dipilih secara otomatis karena memperoleh **ROUGE-L validasi tertinggi (`30,4879`)** dengan kepatuhan 1 kalimat **100,0%**, lalu dikunci di `outputs/training/selection.json` dan `outputs/effective_config.json` sebelum evaluasi `test` dijalankan.

---

## 4. Hasil Evaluasi

### Hasil Validasi (`validation`, `n = 1.500`, untuk pemilihan model & decoding)

| Eksperimen | Model | Konfigurasi Decoding | ROUGE-1 | ROUGE-2 | ROUGE-L | Panjang Rata-rata (kata) | 1-Kalimat (%) | Durasi (detik) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `exp_00_lead1_baseline` | `lead1` | `first_sentence` | 16,6664 | 1,6774 | 12,2791 | 20,9987 | 100,00% | 2,93 |
| `exp_02_decode_greedy_len40` | `facebook/bart-base` | `num_beams=1, max_new=40` | 36,5328 | 13,6630 | 29,0459 | 17,7500 | 100,00% | 69,66 |
| `exp_03_decode_beam2_len40` | `facebook/bart-base` | `num_beams=2, max_new=40` | 37,3684 | 14,7767 | 29,9105 | 17,2733 | 100,00% | 102,50 |
| `exp_04_decode_beam4_len40` *(terpilih)* | `facebook/bart-base` | `num_beams=4, max_new=40` | **37,7770** | 15,3247 | **30,4879** | 16,9087 | 100,00% | 142,11 |
| `exp_05_decode_beam4_len56_lp08` | `facebook/bart-base` | `num_beams=4, max_new=56, lp=0.8` | 37,6812 | **15,3513** | 30,4850 | 16,4833 | 100,00% | 146,61 |

### Hasil Evaluasi Akhir (`test`, `n = 11.333`, konfigurasi terkunci)

Semua metrik dihitung dengan konfigurasi evaluator identik (`rouge_score` F1, `use_stemmer=True`, skala `0–100`, pembulatan 4 desimal).

| Model | `test` N | ROUGE-1 | ROUGE-2 | ROUGE-L (Utama) | Avg Words (Pred / Ref) | 1-Kalimat (%) | Output Kosong (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lead1` (Baseline) | 11.333 | 16,7173 | 1,6607 | 12,2660 | 21,2634 / 21,0977 | **100,0000%** | 0,0000% |
| `facebook/bart-base` (`beam4_len40`) | 11.333 | **37,2269** | **14,6172** | **29,7042** | 17,1257 / 21,0977 | 99,9912% | 0,0000% |
| **Selisih (Selected - Lead-1)** | 11.333 | **+20,5096** | **+12,9565** | **+17,4382** | -4,1377 kata | -0,0088% | 0,0000% |

### Performa Menurut Panjang Dokumen dan Status Truncation (`test`, `n = 11.333`)

| Kelompok | Dukungan (`n`) | Lead-1 ROUGE-L | `facebook/bart-base` ROUGE-1 | `facebook/bart-base` ROUGE-2 | `facebook/bart-base` ROUGE-L | 1-Kalimat (`facebook/bart-base`) |
|---|---:|---:|---:|---:|---:|---:|
| `short` (`<= 217` kata) | 3.789 | 12,1109 | 38,0149 | 15,2910 | **31,1947** | 100,0000% |
| `medium` (`218–408` kata) | 3.755 | 12,5062 | 38,8132 | 15,5614 | 30,8426 | 100,0000% |
| `long` (`> 408` kata) | 3.789 | 12,1829 | 34,8669 | 13,0077 | 27,0854 | 99,9736% |
| `source_truncated = False` (`<= 512` tok) | 7.557 | 12,3229 | 38,4326 | 15,4377 | **31,0380** | 100,0000% |
| `source_truncated = True` (`> 512` tok) | 3.776 | 12,1521 | 34,8140 | 12,9750 | 27,0347 | 99,9735% |

Seluruh kelompok memiliki dukungan besar (`>= 3.755` contoh). Penurunan skor pada artikel panjang sangat selaras dengan kehilangan konteks di atas token ke-512 (`-4,0033` ROUGE-L pada `truncated=True` vs `truncated=False`).

---

## 5. Visualisasi dan Pemeriksaan Kesalahan

### Grafik Wajib (`outputs/figures/`)

1. ![Distribusi panjang dokumen dan ringkasan](outputs/figures/01_document_summary_lengths.png)
   **Interpretasi (`01_document_summary_lengths.png`):** Distribusi panjang dokumen sumber dan ringkasan referensi hampir identik antara `train` (median `295` kata, p95 `927` kata), `validation` (`292` / `920,75`), dan `test` (`295` / `926`). Panjang ringkasan referensi sangat terkonsentrasi di sekitar `21` kata (p95 `29` kata) di seluruh split, mengonfirmasi konsistensi distribusi target antar split.

2. ![Audit truncation dokumen per split](outputs/figures/02_source_truncation.png)
   **Interpretasi (`02_source_truncation.png`):** Sekitar sepertiga artikel di setiap split melampaui batas `512` token encoder BART (`33,11%` train = `67.487`, `32,31%` validation = `3.659`, `33,32%` test = `3.776`), dengan persentil ke-95 token terpotong mencapai `990–1.058` token. Hal ini menjelaskan mengapa kelompok `long`/`truncated=True` turun ~4 poin ROUGE-L dibanding artikel utuh.

3. ![Perbandingan ROUGE test](outputs/figures/03_test_rouge_comparison.png)
   **Interpretasi (`03_test_rouge_comparison.png`):** Pada `n = 11.333` artikel `test`, `facebook/bart-base` (`beam4_len40`) melampaui Lead-1 di ketiga metrik secara konsisten (`+20,51` ROUGE-1, `+12,96` ROUGE-2, `+17,44` ROUGE-L). Skor ROUGE-2 Lead-1 yang sangat rendah (`1,66`) menegaskan sifat dataset XSum yang tidak memuat kalimat pembuka berita di dalam body artikel.

4. ![Distribusi panjang ringkasan dan kepatuhan satu kalimat](outputs/figures/04_generated_summary_lengths.png)
   **Interpretasi (`04_generated_summary_lengths.png`):** Keluaran `facebook/bart-base` sedikit lebih ringkas daripada referensi (`rata-rata 17,1` vs `21,1` kata) akibat batas `max_new_tokens=40`, tetapi mencapai kepatuhan satu kalimat **99,99%** (hanya `1` dari `11.333` contoh yang memiliki 2 kalimat, yaitu ID `40725177`), setara dengan referensi `99,99%` dan Lead-1 `100,00%`.

Tautan lokal seluruh figur:
- [01_document_summary_lengths.png](outputs/figures/01_document_summary_lengths.png)
- [02_source_truncation.png](outputs/figures/02_source_truncation.png)
- [03_test_rouge_comparison.png](outputs/figures/03_test_rouge_comparison.png)
- [04_generated_summary_lengths.png](outputs/figures/04_generated_summary_lengths.png)

### Pemeriksaan Fakta Manual (16 Contoh Terukur)
Pemeriksaan fakta manual dilakukan terhadap **12 contoh `test`** (4 sukses berita non-kronologi ROUGE-L tinggi, 4 kegagalan ROUGE-L terendah, 4 sampel acak menengah `seed=42`) ditambah **4 contoh inferensi baru** di `examples/inference.jsonl` (total **16 contoh**):

| ID Contoh | Tipe / Status | Kutipan Keluaran Model | Kutipan Referensi / Fakta Sumber | Temuan Pemeriksaan Fakta |
|---|---|---|---|---|
| `38690037` | `test` sukses (`RL=95,65`) | *"A tortoise has been stolen from a pet shop in Lancashire."* | Ref: *"A baby tortoise has been stolen from a pet shop in Lancashire."* | **Didukung penuh** (Lathom Pets in Ormskirk, Lancashire Police). Hanya melewatkan usia (*baby* / *12 months old*). |
| `40964969` | `test` sukses (`RL=94,12`) | *"A minke whale has been spotted in Belfast Harbour."* | Ref: *"A whale has been spotted in Belfast Harbour."* | **Didukung penuh** (sumber menyebut *juvenile minke whale* di *Belfast Harbour*). |
| `37407074` | `test` sukses (`RL=94,12`) | *"A new university campus has opened in Scarborough."* | Ref: *"A new £14m university campus has opened in Scarborough."* | **Didukung penuh** (Coventry University Scarborough campus). Melewatkan detail biaya *£14m* (tidak muncul di teks body yang terlihat; body menyebut *£50m facility*). |
| `36045265` | `test` sukses (`RL=92,31`) | *"A former SAS soldier has been jailed for possessing a prohibited weapon and ammunition."* | Sumber menyebut Patterson dipenjara 15 bulan, sedangkan *Lofty Wiseman* disebut *"Former SAS soldier"*. | **Sebagian didukung / risiko asosiasi entitas** (pelaku dipenjara karena senjata & amunisi terlarang, tetapi atribusi "former SAS soldier" pada pelaku mengikuti referensi/template tanpa konfirmasi eksplisit di bagian awal sumber). |
| `34926014` | `test` acak (`RL=25,64`) | *"A man has been found guilty of murdering his nine-year-old grandson."* | Sumber: *"Stewart Greene, 65 ... said he drowned Alex Robinson in a bath but denies murder"* (*Earlier in the trial...*). | **Klaim keliru (kontradiksi fakta):** Terdakwa masih menjalani persidangan dan membantah tuduhan pembunuhan (*denies murder*), belum dinyatakan bersalah (*found guilty*). |
| `37688145` | `test` acak (`RL=48,65`) | *"Cardiff Blues maintained their unbeaten start to the season with a bonus point win over Pau."* | Sumber: *"But the home team could not claim the bonus point score in the final 20 minutes..."* | **Klaim keliru (kontradiksi langsung):** Sumber secara eksplisit menyatakan Cardiff Blues **gagal** meraih bonus point. |
| `38706509` | `test` acak (`RL=26,67`) | *"Thousands of people have taken to the streets of Belfast to protest against President Donald Trump's immigration policies."* | Sumber: *"Organisers said the aim was to highlight women's rights."* Ref: *"Hundreds gathered for a Women's March in Belfast..."* | **Klaim tidak didukung & keliru jumlah:** Mengubah tema protes hak perempuan menjadi *"immigration policies"* dan menggelembungkan jumlah massa di Belfast menjadi *"Thousands"*. |
| `17324855` | `test` rendah (`RL=0,00`, trunc) | *"Black and ethnic minority football fans in Wales say they are being subjected to racist abuse and abuse at matches."* | Sumber: *"Teams from black and ethnic minority communities have told ... of the comments, abuse..."* | **Tukar entitas + pengulangan frasa:** Mengubah *teams/players* menjadi *fans* serta mengulang *"abuse and abuse"*. |
| `27246581` | `test` rendah (`RL=0,00`) | *"Get Inspired - Get Active - is our new campaign promoting accessible, physical challenges for everyone."* | Sumber: *"Get Inspired - Get Active! Is it time to Make Your Move? Find out about our new campaign promoting accessible, physical challenges for everyone here."* | **Salah atribusi entitas:** Menggabungkan nama kampanye *Get Inspired* dengan deskripsi milik kampanye *Make Your Move*. |
| `12381295` | `test` rendah (`RL=0,00`, trunc) | *"Facebook: Amr Gharbeia"* | Ref: *"Egypt's internet activists have played a key role in the pro-democracy protests..."* | **Degenerasi/klaim tanpa dukungan:** Output mereduksi artikel panjang (1.326 tok) menjadi fragmen nama/byline dan kehilangan informasi inti. |
| `40458642` | `test` kalah dari Lead-1 (`RL=12,12` vs `40,00`) | *"Andy Murray's remarkable run to the quarter-finals of the French Open has come at a cost."* | Sumber membahas 30 laga awal 2017 dan akhir musim 2016 di London O2 Arena. | **Halusinasi peristiwa:** Menyebut *"quarter-finals of the French Open"* yang tidak didukung oleh pembuka artikel (terpotong di 917 token). |
| `40725177` | `test` non-1-kalimat (`RL=55,56`, trunc) | *"Who was King Arthur? Who was his wife Guinevere?"* | Ref: *"Who was King Arthur and how Welsh was he?"* | Satu-satunya contoh uji dengan **2 kalimat** (`99,99%` lainnya 1 kalimat); kalimat kedua (*Guinevere*) mengganti fokus ke-Wales-an (*how Welsh was he?*). |
| `ex_01_minimal` | `inference.jsonl` (20 tok) | *"A new public library has opened in Leeds."* | *"A new public library opened in Leeds on Monday. More than 200 residents attended the launch."* | **Didukung penuh** (akurat, ringkas, bebas special token, 1 kalimat). |
| `ex_02_short_energy` | `inference.jsonl` (72 tok) | *"A record amount of wind power has been generated off the coast of Aberdeen."* | *"Offshore wind turbines off the coast of Aberdeen generated a record share of electricity..."* | **Didukung penuh** (*record share* diparafrasekan sebagai *record amount*). |
| `ex_03_medium_rail` | `inference.jsonl` (85 tok) | *"Rail services between Bristol and Cardiff have been disrupted after a signalling failure on the main line."* | *"Commuters travelling between Bristol and Cardiff faced major delays after signalling equipment failed..."* | **Didukung penuh** dan tepat secara faktual. |
| `ex_04_long_truncated` | `inference.jsonl` (659 tok, `truncated=true`) | *"More than 3,000 trees have been planted across Manchester city centre as part of an effort to reduce summer heatwaves."* | Sumber: *"...eventually add more than 4,500 mature-canopy saplings across twelve wards... began digging planting pits along major arterial roads in Hulme and Moss Side..."* | **Halusinasi angka & kala:** Mengubah target masa depan *4,500 saplings* menjadi angka keliru *3,000 trees* dan status sudah ditanam (*have been planted*). |

### Pola Kesalahan & Keterbatasan
1. **Halusinasi berbasis prior berita BBC:** Karena BART belajar bahwa banyak artikel pengadilan/olahraga BBC memiliki ringkasan seperti *"found guilty"* atau *"bonus point win"*, model kerap memaksakan pola tersebut meskipun teks sumber menyatakan sebaliknya (*denies murder*, *could not claim the bonus point*).
2. **Pemotongan konteks panjang (>512 token):** Sekitar 33% artikel terpotong setelah token ke-512, menyebabkan penurunan `4,00` poin ROUGE-L dan meningkatnya kecenderungan menebak fakta dari bagian artikel yang hilang.
3. **Pelatihan pada subset:** Pelatihan dibatasi pada `20.000` dari `203.832` artikel `train` (`~9,8%`) selama 2 epoch; meskipun hasil ROUGE-L sudah tinggi (`29,70`) dan melampaui Lead-1 (`12,27`), fine-tuning penuh di atas seluruh 203k contoh berpotensi memperkaya generalisasi entitas dan fakta.
4. **Artefak dataset XSum:** Beberapa referensi XSum berupa frasa kronologi generik (*"A chronology of key events:"*) atau pertanyaan retoris (*"Where are you reading this?"*), serta kadang memuat entitas dari kalimat pembuka berita BBC asli yang tidak selalu eksplisit di body artikel.

---

## 6. Reproduksi dan Penggunaan

### Perintah yang Benar-Benar Dijalankan (dari root proyek)

**Penyiapan lingkungan virtual (`.venv` dengan Python 3.15.2 & PyTorch CUDA):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --help
```

**Smoke run terisolasi (`--output-dir outputs/smoke`, subset `64` train / `16` val / `16` test via `--smoke`):**
```powershell
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke prepare --seed 42 --smoke
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke train --seed 42 --epochs 1
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke evaluate
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke visualize
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke predict --input examples/inference.jsonl --output outputs/smoke/predictions/examples.jsonl
```

**Eksperimen utama & inferensi proses terpisah (`--output-dir outputs` default):**
```powershell
.\.venv\Scripts\python.exe run.py prepare --seed 42 --max-train-samples 20000 --max-val-samples 1500
.\.venv\Scripts\python.exe run.py train --seed 42 --epochs 2.0 --batch-size 8 --grad-accum 2 --eval-batch-size 32 --learning-rate 3e-5 --early-stopping-patience 3
.\.venv\Scripts\python.exe run.py evaluate --eval-batch-size 32
.\.venv\Scripts\python.exe run.py visualize
.\.venv\Scripts\python.exe run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

**Contoh hasil inferensi (`outputs/predictions/examples.jsonl`):**
```json
{"id": "ex_01_minimal", "summary": "A new public library has opened in Leeds.", "source_truncated": false, "sentence_count": 1, "source_tokens": 20, "max_input_length": 512}
{"id": "ex_04_long_truncated", "summary": "More than 3,000 trees have been planted across Manchester city centre as part of an effort to reduce summer heatwaves.", "source_truncated": true, "sentence_count": 1, "source_tokens": 659, "max_input_length": 512}
```
Uji input tidak valid (`{"document": ""}` pada baris ke-2) juga terverifikasi menolak eksekusi dengan pesan eksplisit: `Error: Line 2: field 'document' is empty or whitespace-only.`

### Aplikasi Streamlit (Tema Gelap) & Tangkapan Layar

**Menjalankan aplikasi Streamlit:**
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Konfigurasi tema gelap tersimpan di [config.toml](.streamlit/config.toml) (`base = "dark"`). Seluruh 3 halaman yang dapat diakses telah diuji pada ukuran desktop (`1440x900`), termasuk input valid, input kosong (menampilkan pesan error validasi), dan input panjang (`>512` token, menampilkan peringatan truncation) tanpa gulir horizontal:
- Halaman 1 — Live Summarization: [live_summarization.png](outputs/screenshots/live_summarization.png)
- Halaman 2 — Evaluation & Figures: [evaluation_and_figures.png](outputs/screenshots/evaluation_and_figures.png)
- Halaman 3 — Error & Factuality Audit: [error_and_factuality_audit.png](outputs/screenshots/error_and_factuality_audit.png)

### Tautan Artefak Utama
- Titik masuk CLI & aplikasi: [run.py](run.py), [app.py](app.py), [requirements.txt](requirements.txt)
- Audit data & pembagian split: [data_audit.json](outputs/data_audit.json), [split_manifest.json](outputs/splits/split_manifest.json), [assignments.jsonl](outputs/splits/assignments.jsonl)
- Konfigurasi efektif & log eksperimen: [effective_config.json](outputs/effective_config.json), [experiments.csv](outputs/training/experiments.csv), [selection.json](outputs/training/selection.json)
- Metrik & prediksi: [final.json](outputs/metrics/final.json), [error_analysis_samples.json](outputs/metrics/error_analysis_samples.json), [evaluation.jsonl](outputs/predictions/evaluation.jsonl), [examples.jsonl](outputs/predictions/examples.jsonl)
- Model tersimpan: [selected_model](outputs/models/selected_model/config.json), [lead1 config](outputs/models/lead1/config.json)
