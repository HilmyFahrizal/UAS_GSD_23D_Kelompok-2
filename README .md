# Prediksi Klub Tujuan Transfer Pemain Sepak Bola Berbasis Temporal Heterogeneous GNN

**Proyek UAS Mata Kuliah Graf Sains Data — S1 Sains Data, FMIPA, Universitas Negeri Surabaya**

| Informasi             | Detail                                                                                             |
| :-------------------- | :------------------------------------------------------------------------------------------------- |
| **Kelas**             | 2023D                                                                                              |
| **Kelompok**          | Kelompok 2                                                                                         |
| **Ketua**             | Fadhil Muhamad (23031554090)                                                                       |
| **Anggota 1**         | Kais Dhovi Alfatah (23031554167)                                                                   |
| **Anggota 2**         | Andrian Simanjuntak (23031554146)                                                                  |
| **Anggota 3**         | Muh. Hilmy Fahrizal (23031554125)                                                                  |
| **Permasalahan Graf** | Temporal Link Prediction pada Graf Heterogen (`Player` – `Club`)                                   |
| **Dataset**           | [Transfermarkt Player Scores — Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores) |

---

## 1. Evolusi Proyek: Dari Proposal Awal ke Tahap Kemajuan

Berdasarkan masukan dosen pada paparan proposal, proyek ini mengalami penyempurnaan signifikan pada cakupan data, desain graf, dan _feature engineering_:

| Aspek                       | Proposal Awal                                                  | Kemajuan Saat Ini (Revisi)                                                                                                                                                     |
| :-------------------------- | :------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Cakupan Data**            | Open-world (1993–2026), 167.054 event, 17.490 klub             | **Closed-world** (klub di `clubs.csv`, Jul 2015–Jul 2026), **43.888 event**, **12.502 pemain**, **789 klub** (785 kandidat tujuan)                                             |
| **Desain Busur (Relasi)**   | 2 jenis busur terpisah (`TRANSFERRED_FROM` & `TRANSFERRED_TO`) | **1 jenis busur utama (`TRANSFER`)** + busur balik (`rev_TRANSFER`) dengan **3 Edge Features**: `[is_from, is_to, recency]`                                                    |
| **Fitur Simpul & Pasangan** | 7 fitur `Player`, 3 fitur turunan `Club`                       | **9 fitur `Player`** (5 kategorikal + 4 numerik _as-of_), **16 fitur numerik _as-of_ + 2 embedding `Club`**, dan **22 fitur event/pasangan** pada Decoder MLP                  |
| **Pemecahan Tugas**         | 1 tugas tunggal (_binary BCE loss_)                            | **2 tugas terpadu**: (1) Ranking klub baru (_Listwise Loss_, _filtered ranking_) + (2) Deteksi kembali ke klub lama/akhir pinjaman (`A → B → A`) digabung secara probabilistik |

---

## 2. Spesifikasi Graf & Arsitektur Model

- **Simpul (13.291 total):** `Player` (12.502 simpul) dan `Club` (789 simpul; 785 kandidat tujuan).
- **Busur:** 1 tipe relasi utama `TRANSFER` (87.776 busur berarah) + `rev_TRANSFER` (87.776 busur balik untuk _message passing_), masing-masing membawa 3 _edge features_ `[is_from, is_to, recency]`.
- **Sparsity:** Matriks `Player × Club` memiliki _sparsity_ **99,5712%**; matriks aliran `Club → Club` **95,5817%**.
- **Pembaruan Temporal:** Pembagian kronologis **70% Train / 15% Validation / 15% Test** dengan _snapshot_ graf diperbarui tiap **3 bulan** (seluruh fitur dihitung _as-of_ sebelum waktu prediksi tanpa _temporal leakage_).
- **Model Utama (Tugas 1 — Klub Baru):** **Ensemble Edge-Featured Heterogeneous GraphSAGE 2-Lapis** (hidden 64, mean aggregation + proyeksi _edge features_, LayerNorm, ReLU, Dropout 0,3, _residual connection_, 3 seed: `42, 7, 2024`) + **Decoder MLP** (214-d → 64-d → 1), dibandingkan terhadap **MLP Tanpa Graf** dengan fitur identik.
- **Model Pendamping (Tugas 2 — Kembali `A → B → A`):** **HistGradientBoostingClassifier** berbasis fitur riwayat karir pemain, digabungkan secara probabilistik dengan skor _softmax_ Ensemble GNN.

---

## 3. Ringkasan Hasil Evaluasi (Data Test)

### Tugas 1: Prediksi Klub Baru (4.670 Event Test — Full Filtered Ranking atas 785 Klub)

| Model                                       |    MRR     |   Hits@1   |   Hits@5   |  Hits@10   |
| :------------------------------------------ | :--------: | :--------: | :--------: | :--------: |
| MLP Fitur Lengkap (Tanpa Graf)              |   0,1490   |   0,0561   |   0,2154   |   0,3657   |
| Edge-Hetero GraphSAGE (Rata-rata 3 Seed)    |   0,1475   |   0,0545   |   0,2153   |   0,3708   |
| **Ensemble Edge-Hetero GraphSAGE (3 Seed)** | **0,1498** | **0,0557** | **0,2208** | **0,3730** |

- **Analisis Dua Tingkat (Ensemble GNN):** Akurasi Liga Benar Top-1 = **51,1%** | Segmen Satu Liga: MRR **0,2564** (Hits@10 **66,9%**) | Segmen Lintas Liga: MRR **0,0444** (Hits@10 **8,1%**).

### Tugas 2 & Evaluasi Gabungan (Seluruh 6.923 Event Test)

- **Classifier Kembali `A → B → A` (`HistGradientBoosting`):** ROC-AUC **0,9652** | AP **0,9471** | Brier Score **0,0555**.

| Segmen Test               | Jumlah Event |    MRR     |   Hits@1   |   Hits@5   |  Hits@10   |
| :------------------------ | :----------: | :--------: | :--------: | :--------: | :--------: |
| **Semua Event Test**      |  **6.923**   | **0,3919** | **0,3236** | **0,4404** | **0,5479** |
| Klub Baru                 |    4.670     |   0,1278   |   0,0325   |   0,1931   |   0,3478   |
| Kembali `A → B → A`       |    2.119     |   0,9959   |   0,9934   |   0,9991   |   0,9995   |
| Kembali Klub Lama Lainnya |     154      |   0,1681   |   0,0195   |   0,3247   |   0,4610   |

---

## 4. Struktur Repositori

```text
UAS_GSD_23D_Kelompok-2/
├── Proposal_Graf_Sains_Data_Temporal_Link_Prediction_Transfermarkt.ipynb     # Notebook proposal
├── Progress_GrafSada_Kelompok-2_Final.ipynb                                  # Notebook progress
├── README.md                                                                 # Dokumentasi proyek
├── requirements.txt                                                          # Library yang digunakan
└── outputs/                                                                  # Visualisasi mentah hasil eksekusi (PNG)
    ├── ontologi_graf_single_relation.png                                     # Diagram ontologi 1 busur berfitur
    ├── ena_distribusi_derajat.png                                            # Distribusi derajat Player & Club
    ├── ena_top10_pagerank.png                                                # Top-10 klub berdasarkan PageRank
    ├── ena_pola_temporal.png                                                 # Tren tahunan & bulanan transfer
    ├── visualisasi_subgraf_nyata.png                                         # Subgraf bipartit aktual 5 klub sentral
    ├── visualisasi_riwayat_kronologis.png                                    # Alur transfer kronologis 4 pemain aktif
    └── kurva_latih_validasi_terpilih.png                                     # Kurva Loss & Validation MRR
```

---

## 5. Cara Menjalankan Notebook

1. Buka `Progress_GrafSada_Kelompok-2_Final.ipynb` di **Google Colab** (disarankan menggunakan runtime **GPU T4** agar pelatihan selesai dalam ±10–15 menit).
2. Jalankan seluruh sel (_Run All_). Dataset akan diunduh otomatis melalui `kagglehub` tanpa memerlukan berkas lokal.
3. Visualisasi akan tampil langsung di dalam notebook dan (jika `SAVE_PLOTS = True`) tersimpan otomatis sebagai berkas PNG bersih di folder `outputs/`.
