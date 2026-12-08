# Abstractive Summarization of BBC News Articles

## 1. Tujuan dan definisi selesai

Hasilkan ringkasan abstraktif satu kalimat berbahasa Inggris dari artikel BBC. Ukur kecocokan dengan referensi dan periksa secara manual apakah fakta dalam ringkasan didukung oleh artikel.

Kerjakan proyek dari direktori ini. Mulai dengan memeriksa data lokal, jalankan pelatihan dan evaluasi, muat ulang model untuk inferensi, lalu selesaikan visualisasi dan laporan. Simpan metrik dan contoh prediksi dari eksekusi yang benar-benar dijalankan. Jika model utama kalah dari baseline, laporkan perbandingan akhir apa adanya. Gunakan temuan dari validasi untuk membantu menjelaskan selisih.

## 2. Penyiapan lingkungan

1. Periksa versi Python, RAM, ruang disk, dan perangkat komputasi yang tersedia. Gunakan lingkungan virtual dengan versi Python yang kompatibel dengan dependensi proyek. Catat versi Python dan perangkat yang benar-benar dipakai.
2. Buat `requirements.txt` berisi dependensi yang dipakai beserta versinya. Gunakan `datasets` untuk membaca data lokal, pustaka pemodelan yang diperlukan untuk metode di bawah, dan pustaka plotting yang dapat berjalan tanpa antarmuka grafis.
3. Buat `run.py` sebagai titik masuk utama dengan subperintah `prepare`, `train`, `evaluate`, `visualize`, dan `predict`. Pisahkan implementasi ke modul jika membantu keterbacaan. Resolusikan lokasi data dan output dari direktori proyek ini. Sediakan opsi global `--output-dir` agar smoke run dan eksperimen terpisah dapat memakai lokasi keluaran sendiri.
4. Untuk smoke run, gunakan sejumlah kecil baris dari split train dan split tuning. Periksa bahwa pemuatan data, pelatihan singkat, penyimpanan model, pemuatan ulang, serta prediksi berjalan. Simpan hasil terpisah memakai `--output-dir outputs/smoke` dan dokumentasikan cara menentukan subset smoke run.

Contoh urutan perintah dari root proyek setelah kode dan dependensi tersedia.

```text
python -m pip install -r requirements.txt
python run.py --help
python run.py prepare --seed 42
python run.py train --seed 42
python run.py evaluate
python run.py visualize
python run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

Mulai dengan seed `42` dan simpan seed yang dijalankan di konfigurasi. Jika perlu membatasi komputasi, lakukan pilot sebelum pelatihan penuh. Tetapkan ukuran subset secara deterministik di dalam split masing-masing dan simpan ID yang digunakan. Pertahankan aturan pengelompokan dan prosedur evaluasi di bagian berikut. Jelaskan cakupan hasil dan ukuran aktual jika memakai subset.

## 3. Kontrak dataset

XSum menyediakan 204.045 baris `train`, 11.332 `validation`, dan 11.334 `test`. Gunakan `document` sebagai sumber, `summary` sebagai referensi, dan `id` sebagai pengenal. Median panjang train sebelum penyaringan sekitar 295 kata untuk artikel dan 21 kata untuk ringkasan.

- Muat dataset lokal memakai `datasets.load_from_disk("dataset")`. Cocokkan split, kolom, tipe, dan ukuran awal dengan `dataset/manifest.json` serta metadata split. Catat nama sumber, konfigurasi, dan revisi.
- Kerjakan normalisasi, pembagian data, dan pembuatan fitur di kode proyek. Simpan seluruh turunan di luar `dataset/` agar salinan sumber tetap dapat dimuat ulang.
- Tetapkan ID stabil. Gunakan ID bawaan bila tersedia. Sertakan nama split asal dan indeks baris asal dalam tabel pembagian agar setiap contoh dapat ditelusuri.

## 4. Audit dan pembagian data

### Pemeriksaan

1. Periksa ID kosong atau ganda, dokumen dan referensi kosong, dan duplikat isi dokumen lintas split. Buat kunci dokumen dengan Unicode NFKC dan perapian whitespace. Hitung perbedaan referensi pada dokumen yang sama.
2. Ukur panjang dokumen dan ringkasan dalam kata dan token, median dan p95, serta proporsi referensi satu kalimat. Tetapkan dan catat cara segmentasi kalimat.
3. Setelah memilih tokenizer, catat proporsi artikel yang melampaui batas input dan distribusi token yang hilang akibat pemotongan.

### Split, duplikasi, dan kebocoran

1. Pakai split resmi. Pertahankan test yang valid. Untuk dokumen identik lintas split, utamakan test, kemudian validation, dan keluarkan salinan dari split sebelumnya. Catat jumlah baris serta penanganan dokumen dengan referensi yang berbeda.
2. Jika ukuran penuh tidak sesuai sumber daya, tetapkan subset sebelum pemodelan. Untuk train, ambil berdasarkan seed dan simpan ID. Untuk validation atau test yang perlu dibatasi, pertahankan keterwakilan dokumen pendek dan panjang memakai batas dari train. Gunakan ID evaluasi identik untuk semua model.
3. Simpan daftar ID akhir dan flag truncation per model atau konfigurasi yang menggunakan batas input. Laporkan bila subset evaluasi dipakai serta jumlah artikel yang dikeluarkan.

### Artefak tahap prepare

- Simpan `outputs/data_audit.json` dengan skema, ukuran awal dan akhir, data kosong atau invalid, jumlah duplikasi dan overlap, aturan penyaringan, serta statistik yang diperlukan oleh visualisasi.
- Simpan `outputs/splits/assignments.jsonl` dengan `source_split`, `row_index`, `example_id`, dan `role` untuk setiap baris. Untuk baris yang dikeluarkan, cantumkan `reason`. Simpan seed dan identitas daftar pembagian agar train dan evaluate memuat daftar yang sama.
- Periksa bahwa data yang dipakai pada train, tuning, dan evaluasi akhir memiliki pembagian sesuai aturan di atas. Periksa kelas, label, atau kelompok yang diperlukan masih terwakili setelah penyaringan. Tetapkan keputusan sebelum memeriksa skor evaluasi akhir.

## 5. Preprocessing, baseline, dan pelatihan

### Preprocessing

1. Rapikan whitespace sambil mempertahankan nama, angka, dan tanda baca. Untuk pretrained encoder–decoder, simpan tokenizer dan pengaturan special token dari checkpoint. Jika melatih dari awal, fit tokenizer dari train dan simpan kosakata serta aturan tokenisasinya.
2. Pilih batas input dan target dengan mempertimbangkan distribusi train dan memori. Lakukan padding dinamis per batch bila sesuai dan keluarkan token padding target dari perhitungan loss. Catat batas input, batas keluaran, dan cara truncation.
3. Bentuk baseline Lead-1 dengan mengambil kalimat pertama dari sumber yang sudah dirapikan. Gunakan aturan segmentasi yang tetap dan siapkan fallback untuk sumber valid yang gagal disegmentasi.

### Eksperimen dan pemilihan model

1. Jalankan Lead-1 sebagai baseline deterministik. Latih lanjut encoder–decoder ringkas memakai pasangan dokumen dan ringkasan, dengan checkpoint dasar tanpa fine-tuning XSum bila tersedia. Catat model awal, revisi, optimizer, learning rate, batch efektif, jumlah langkah, dan pengaturan penghentian.
2. Lakukan smoke run pada pasangan kecil untuk mengecek loss, label yang diabaikan, dan decoding. Jika perangkat terbatas, kurangi panjang input, ukuran batch, atau jumlah contoh secara bertahap. Jika checkpoint tidak tersedia, latih encoder–decoder kecil dari awal pada subset deterministik yang tercatat.
3. Bandingkan decoding greedy dengan beam search kecil atau variasi batas keluaran pada validation. Pilih konfigurasi dan checkpoint berdasarkan ROUGE-L validasi. Dukung sasaran satu kalimat melalui pengaturan keluaran lalu ukur kepatuhannya. Simpan tokenizer, bobot, dan konfigurasi decoding terpilih.

- Latih baseline dan kandidat pada data train yang ditetapkan. Fit transformasi yang mempelajari statistik, kosakata, bobot, atau parameter di train. Pakai validasi untuk pemilihan kandidat, hyperparameter, ambang, checkpoint, dan aturan decoding. Kunci konfigurasi sebelum tahap evaluasi akhir.
- Catat setiap eksperimen di `outputs/training/experiments.csv`, termasuk nama model, parameter, jumlah contoh, seed, durasi, metrik validasi, dan status. Catat peringatan seperti kegagalan konvergensi atau checkpoint yang berhenti lebih awal. Simpan keputusan dan alasan pemilihan di `outputs/training/selection.json`.
- Simpan baseline yang dapat dijalankan ulang dan model terpilih di `outputs/models/`. Sertakan preprocessing, tokenizer atau kosakata, daftar label, ambang, serta pengaturan decoding jika dipakai. Jika baseline tidak memerlukan bobot, simpan konfigurasi dan aturan yang cukup untuk menjalankannya kembali. Simpan konfigurasi efektif di `outputs/effective_config.json`, termasuk revisi data dan referensi pembagian.
- Jika suatu tahap gagal, simpan catatan penyebab dan konfigurasi. Lanjutkan dengan konfigurasi yang layak atau checkpoint lengkap. Gunakan satu pasangan model dan pembagian yang jelas ketika menghasilkan prediksi, metrik, dan grafik akhir.

## 6. Evaluasi akhir dan pemeriksaan kesalahan

1. Pada test, laporkan ROUGE-1, ROUGE-2, dan ROUGE-L sebagai F1, dengan ROUGE-L utama. Samakan konfigurasi normalisasi, stemming bila dipakai, dan skala skor antar model.
2. Laporkan panjang rata-rata ringkasan, proporsi keluaran satu kalimat, keluaran kosong, serta performa berdasarkan panjang dokumen dan status truncation. Tentukan batas kelompok dari train dan sertakan dukungan tiap kelompok.
3. Ambil sampel yang dapat ditelusuri untuk pemeriksaan fakta. Periksa apakah nama, angka, tindakan, dan hubungan yang dinyatakan dalam keluaran didukung sumber. Tandai klaim keliru, klaim tanpa dukungan, dan informasi inti yang terlewat. Laporkan jumlah contoh yang diperiksa dan simpan keluaran sebagai kutipan singkat dengan ID.

- Jalankan baseline dan model terpilih pada ID evaluasi akhir yang sama setelah keputusan dikunci. Beri nama split yang benar pada semua tabel dan grafik. Laporkan jumlah contoh yang mendasari setiap metrik atau kelompok.
- Simpan angka akhir di `outputs/metrics/final.json`. Simpan satu baris per contoh per model di `outputs/predictions/evaluation.jsonl`, dengan ID, model, split, target, keluaran, dan skor yang diperlukan untuk menghitung ulang metrik. Catat aturan pembulatan, satuan, dan kelompok tanpa dukungan.
- Pilih contoh pemeriksaan dengan aturan yang dicatat. Sertakan contoh berhasil dan gagal sejauh tersedia, kaitkan temuan dengan hipotesis yang dapat diperiksa, dan bedakan pengamatan kualitatif dari hasil metrik agregat.

## 7. Inferensi dari model tersimpan

- Masukan minimal adalah `{"document":"A new public library opened in Leeds on Monday. More than 200 residents attended the launch."}`. Kembalikan `summary`, `source_truncated`, dan, jika dihitung, `sentence_count`.
- Uji satu teks pendek, satu input yang lebih panjang dari kapasitas model, dan input kosong. Cek model tidak mengeluarkan special token serta keluaran pendeknya terbaca setelah decoding.

- Buat `examples/inference.jsonl` dengan contoh buatan baru yang sesuai skema. Jalankan `predict` dalam proses baru dan periksa format serta jumlah keluaran sesuai input valid.
- Berikan pesan yang mencantumkan nomor baris dan penyebab jika input kosong atau skemanya salah. Gunakan artefak tersimpan untuk menjalankan preprocessing, pemetaan label, ambang, dan decoding yang sama dengan evaluasi.

## 8. Visualisasi PNG wajib

| Berkas | Isi |
|---|---|
| `01_document_summary_lengths.png` | Distribusi panjang sumber dan referensi dengan median serta p95. |
| `02_source_truncation.png` | Jumlah dan persentase dokumen terpotong menurut split. |
| `03_test_rouge_comparison.png` | ROUGE-1, ROUGE-2, dan ROUGE-L Lead-1 serta model pada test. |
| `04_generated_summary_lengths.png` | Panjang referensi dan keluaran, dengan proporsi keluaran satu kalimat. |

Hasilkan gambar dengan `python run.py visualize` dari audit, prediksi, dan metrik yang tersimpan. Simpan setiap gambar sebagai PNG di `outputs/figures/`. Beri judul, satuan, label sumbu, legenda, dan nama split sesuai kebutuhan. Pastikan gambar dapat dibuka, angka cocok dengan artefak sumber, dan panel, label, serta legenda terbaca utuh pada ukuran ekspor. Masukkan gambar yang paling informatif ke laporan dan tautkan PNG lainnya memakai path relatif.

## 9. Aplikasi Streamlit wajib

1. Buat aplikasi Streamlit sebagai bagian wajib dari proyek agar pengguna dapat mencoba inferensi dengan input sendiri dan melihat hasilnya secara interaktif.
2. Pakai model, preprocessing, dan ambang atau decoding yang disimpan oleh pipeline. Sediakan validasi input, pesan kesalahan yang terbaca, dan hasil yang sesuai kontrak inferensi. Gunakan `.streamlit/config.toml` dengan tema berikut.

   ```toml
   [theme]
   base = "dark"
   ```

3. Jalankan aplikasi dengan perintah yang didokumentasikan, misalnya `python -m streamlit run app.py`. Buka setiap halaman di browser pada ukuran desktop, coba input valid dan invalid, serta periksa navigasi dan tampilan tema gelap.
4. Inventarisasi semua halaman yang dapat diakses. Pada setiap halaman, tampilkan hasil representatif, tunggu grafik dan konten dinamis selesai dirender, buka bagian yang diperlukan, lalu gulir untuk memuat konten yang muncul saat digulir. Atur teks, tabel, dan grafik agar semua konten penting dapat terlihat tanpa gulir horizontal atau panel internal yang menyembunyikan hasil.
5. Ambil satu screenshot PNG *full-page* untuk setiap halaman, dari bagian teratas sampai terbawah. Simpan sebagai `outputs/screenshots/<nama-halaman>.png`. Buka kembali setiap gambar dan cek bagian atas, tengah, dan bawah untuk memastikan konten lengkap, terbaca, serta bebas dari bagian terpotong, tumpang tindih, atau pemuatan yang belum selesai. Ulangi tangkapan jika ada masalah. Tautkan seluruh screenshot dan sebutkan cara menjalankan aplikasi di laporan.

## 10. Isi final_report.md

Buat `final_report.md` di root proyek setelah menjalankan eksperimen. Sertakan bagian berikut.

1. **Ringkasan hasil** — tujuan, model terpilih, metrik utama aktual, dan temuan terpenting.
2. **Data dan pembagian** — sumber, revisi, skema, tabel ukuran sebelum dan sesudah penyaringan, strategi split, dan hasil audit risiko kebocoran.
3. **Metode** — preprocessing, baseline, kandidat, pengaturan pelatihan, perangkat, seed, prosedur pemilihan, dan alasan keputusan.
4. **Hasil evaluasi** — tabel baseline dan model terpilih, ukuran setiap split, metrik utama dan pendukung, serta selisih performa. Pisahkan hasil validasi dari hasil evaluasi akhir. Jika evaluasi tidak dapat menghitung metrik tertentu, jelaskan sebabnya.
5. **Visualisasi dan pemeriksaan kesalahan** — gambar PNG, interpretasi yang terhubung dengan grafik, contoh prediksi dan referensi, serta pola kesalahan dan keterbatasan.
6. **Reproduksi dan penggunaan** — perintah lengkap yang benar-benar dipakai, contoh inferensi, tautan artefak utama. Sertakan perintah menjalankan aplikasi Streamlit dan tautan ke seluruh screenshot.

## 11. Pemeriksaan sebelum selesai

- [ ] `prepare`, `train`, `evaluate`, `visualize`, dan `predict` telah dijalankan dari root proyek dengan konfigurasi yang dicatat.
- [ ] Pembagian data, ukuran aktual, dan semua penyaringan dapat ditelusuri melalui artefak. Evaluasi membandingkan model pada ID yang sama dengan keputusan yang dikunci dari validasi.
- [ ] Baseline dan model terpilih menghasilkan prediksi evaluasi. Metrik dapat dihitung ulang dari prediksi dan konfigurasi evaluator.
- [ ] Model yang dimuat ulang dapat memproses contoh baru dalam proses terpisah. Pemeriksaan spesifik proyek di bagian inferensi telah dijalankan.
- [ ] Semua visualisasi wajib berupa PNG yang sudah dibuka dan diperiksa. `final_report.md` memuat angka aktual dan tautan lokalnya dapat dibuka.
- [ ] Aplikasi Streamlit tersedia, dapat dijalankan, dan memakai tema gelap, semua halaman telah diuji, dan setiap halaman memiliki screenshot PNG *full-page* yang utuh.
