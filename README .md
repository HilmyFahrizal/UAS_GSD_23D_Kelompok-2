# Prediksi Klub Tujuan Transfer Pemain Sepak Bola Berbasis Temporal Heterogeneous GNN

**Laporan Akhir Proyek UAS Mata Kuliah Graf Sains Data — S1 Sains Data, FMIPA, Universitas Negeri Surabaya**

| Informasi             | Detail                                                                                                                            |
| :-------------------- | :-------------------------------------------------------------------------------------------------------------------------------- |
| **Kelas**             | 2023D                                                                                                                             |
| **Kelompok**          | Kelompok 2                                                                                                                        |
| **Ketua**             | Fadhil Muhamad (23031554090)                                                                                                      |
| **Anggota 1**         | Kais Dhovi Alfatah (23031554167)                                                                                                  |
| **Anggota 2**         | Andrian Simanjuntak (23031554146)                                                                                                 |
| **Anggota 3**         | Muh. Hilmy Fahrizal (23031554125)                                                                                                 |
| **Permasalahan Graf** | Temporal Link Prediction pada Graf Heterogen Bipartit (`Player` ↔ `Club`)                                                         |
| **Dataset**           | [Transfermarkt Player Scores — Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores)                                |
| **Repositori**        | [github.com/HilmyFahrizal/UAS_GSD_23D_Kelompok-2](https://github.com/HilmyFahrizal/UAS_GSD_23D_Kelompok-2)                        |

---

## 1. Evolusi Proyek: Proposal → Tahap Kemajuan → Laporan Akhir

Proyek ini dikembangkan secara iteratif melalui tiga tahapan utama berdasarkan evaluasi dan masukan dosen pengampu:

| Aspek                    | Tahap 1: Proposal Awal                               | Tahap 2: Kemajuan (Progress)                                                                                 | Tahap 3: Laporan Akhir (Final)                                                                                                                                      |
| :----------------------- | :--------------------------------------------------- | :----------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Cakupan Data**         | Open-world (1993–2026), 167.054 event, 17.490 klub   | **Closed-world** (klub di `clubs.csv`, Jul 2015–Jul 2026), **43.888 event**, **12.502 pemain**, **789 klub** | Tetap pada cakupan **Closed-world** tervalidasi (`785` kandidat klub tujuan yang dikenal pada data latih)                                                           |
| **Ontologi & Relasi**    | 2 tipe busur (`TRANSFERRED_FROM` & `TRANSFERRED_TO`) | Disederhanakan menjadi **1 tipe busur (`TRANSFER`)** + `rev_TRANSFER` dengan 3 _edge features_               | Ditegaskan sebagai **graf bipartit murni (`Player ↔ Club`)** tanpa busur `Club–Club`, disertai ilustrasi instans nyata (_Tammy Abraham: Chelsea → AS Roma_)         |
| **Arsitektur Encoder**   | HeteroGNN dasar dengan fitur minim                   | **Edge-Featured Hetero GraphSAGE 2-Lapis** (hidden 64, 3 seed) + **Decoder MLP** (214-d)                     | Penyelarasan formal mekanisme _message passing_ **2-hop (`Club → Player → Club`)** lewat simpul perantara `Player`, serta perbandingan ablasi vs **MLP Tanpa Graf** |
| **Perumusan Tugas**      | 1 tugas tunggal (_binary BCE loss_)                  | Pemecahan menjadi **2 tugas**: Ranking Klub Baru (_Listwise Loss_) + Deteksi Kembali (`A → B → A`)           | Integrasi probabilistik penuh antara **Ensemble GraphSAGE (3 seed)** dan **HistGradientBoosting** + analisis dua tingkat (satu liga vs lintas liga)                 |
| **Evaluasi & Pelaporan** | Rancangan metrik awal                                | Evaluasi _filtered ranking_ pada data test                                                                   | Pencatatan _training & validation loss_ per epoch, visualisasi subgraf prediksi vs aktual, serta penyusunan Laporan Akhir                                           |

---

## 2. Spesifikasi Graf & Arsitektur Model Final

- **Ontologi Bipartit:** $G = (V_P \cup V_C, E)$ dengan **13.291 simpul total** (`12.502 Player` dan `789 Club`; `785` kandidat klub tujuan pada data latih). Tidak terdapat busur langsung `Club–Club` maupun `Player–Player` dalam ontologi maupun encoder.
- **Busur Berfitur:** 1 tipe relasi utama `TRANSFER` (87.776 busur berarah) beserta busur balik `rev_TRANSFER` (87.776 busur) dengan **3 _Edge Features_**: `[is_from, is_to, recency]`, di mana $\text{recency} = \exp(-\Delta t / 365{,}25)$.
- **Fitur Simpul, Pasangan, & Classifier (_As-Of_ Tanpa _Temporal Leakage_):**
  - `Player` (9 fitur): 5 fitur kategorikal (`position`, `sub_position`, `country_of_citizenship`, `country_of_birth`, `foot`) + 4 fitur numerik _as-of_ (`height_in_cm`, umur _as-of_, log nilai pasar _as-of_, penanda nilai tersedia).
  - `Club`: 2 _embedding_ (`club_id` 16-d dengan ID-dropout 0,3; `domestic_competition_id` 32 liga, 64-d) + 16 fitur numerik _as-of_ (aktivitas transfer, komposisi skuad, belanja bersih 3 tahun, kapasitas stadion).
  - `Decoder MLP` (Tugas 1): Menggabungkan representasi akhir `[h_Player ; h_Klub_Asal ; h_Kandidat ; 22 fitur pasangan]` (`214-d → 64-d → 1`), dilatih dengan _Listwise Softmax Cross-Entropy Loss_ (1 positif + 80 negatif acak).
  - `HistGradientBoostingClassifier` (Tugas 2): Dilatih pada **10 fitur riwayat karier** (8 fitur dasar: `dwell_days`, `month`, `prev_month`, `prev_fee_log`, `prev_fee_zero`, `n_prev`, `age_event`, `lv` + 2 fitur indikator turunan: `has_prev`, `same_summer`).
- **Pembagian Temporal:** Kronologis berdasarkan kuantil indeks **70% Train (`30.521` event, 15 stage) / 15% Validation (`6.378` event, 4 stage) / 15% Test (`6.989` event total; `6.923` event evaluasi dalam 785 kandidat, 5 stage)** dengan pembaruan _snapshot_ graf setiap **3 bulan**.

---

## 3. Ringkasan Hasil Eksperimen (Data Test)

### Tugas 1: Prediksi Klub Baru (6.923 Event Test — Filtered Ranking atas 785 Klub)

| Model                                        |    MRR     |   Hits@1   |   Hits@5   |  Hits@10   |
| :------------------------------------------- | :--------: | :--------: | :--------: | :--------: |
| Acuan Acak (_Random Baseline_, 785 kandidat) |   0,0085   |   0,0013   |   0,0064   |   0,0127   |
| MLP Fitur Lengkap (Tanpa Graf, seed 42)\*    |   0,1481   |   0,0552   |   0,2191   |   0,3679   |
| Edge-Hetero GraphSAGE (Rata-rata 3 Seed)     |   0,1481   |   0,0567   |   0,2143   |   0,3650   |
| **Ensemble Edge-Hetero GraphSAGE (3 Seed)**  | **0,1515** | **0,0585** | **0,2201** | **0,3668** |

> \*_Catatan Pembanding Non-Graf:_ Saat `use_gnn=False`, lapisan agregasi `HeteroEdgeLayer` beserta 3 _edge features_ dilewati sehingga model pembanding menggunakan fitur simpul dan 22 fitur pasangan yang identik tanpa agregasi busur graf.

- **Analisis Dua Tingkat (Ensemble GraphSAGE):** Akurasi Liga Benar Top-1 = **51,20%** | Segmen Satu Liga: MRR **0,2608** | Segmen Lintas Liga: MRR **0,0436** (Hits@10 **8,0%**).

### Tugas 2 & Evaluasi Gabungan (Seluruh 6.923 Event Test)

- **Classifier Kembali ke Klub Lama `A → B → A` (`HistGradientBoosting` — 10 Fitur):** ROC-AUC **0,9652** | Average Precision **0,9471** | Brier Score **0,0555**.

| Segmen Data Test (Evaluasi Gabungan) | Jumlah Event\* |    MRR     |   Hits@1   |   Hits@5   |  Hits@10   |
| :----------------------------------- | :------------: | :--------: | :--------: | :--------: | :--------: |
| **Semua Event Test (Gabungan)**      |   **6.923**    | **0,3933** | **0,3256** | **0,4427** | **0,5464** |
| Klub Baru (Filtered Ranking)         |     4.650      |   0,1297   |   0,0353   |   0,1972   |   0,3454   |
| Kembali `A → B → A` (Akhir Pinjaman) |     2.119      |   0,9955   |   0,9924   |   0,9986   |   0,9995   |
| Kembali Klub Lama Lainnya            |      154       |   0,1794   |   0,0390   |   0,3117   |   0,4675   |

> \*_Catatan Jumlah Event:_ Dari `6.989` event test total, sebanyak `6.923` event memiliki klub tujuan dalam daftar `785` kandidat klub latih (`4.650` transfer klub baru sejati + `2.119` pola kembali berurutan `A → B → A` + `154` kembali ke klub lama lainnya = `6.923`). Pada evaluasi berjenjang (`comb_table`), baris *Klub Baru* berjumlah `4.670` karena turut menyertakan `20` event dengan riwayat klub lama di luar daftar kandidat valid ($c_{\text{prev}} \notin 785$ kandidat) yang otomatis dialihkan ke *filtered ranking* GNN (`4.650 + 20 = 4.670`).

---

## 4. Struktur Repositori

```text
UAS_GSD_23D_Kelompok-2/
├── Proposal_Graf_Sains_Data_Temporal_Link_Prediction_Transfermarkt.ipynb  # Notebook tahap proposal
├── Progress_GrafSada_Kelompok-2.ipynb                                     # Notebook tahap progress
├── Laporan_GrafSada_Kelompok-2.ipynb                                      # Notebook final (ENA, training, & evaluasi)
├── README.md                                                              # Dokumentasi lengkap perjalanan proyek
├── requirements.txt                                                       # Daftar pustaka Python
└── outputs/                                                               # Visualisasi hasil eksekusi (PNG)
    ├── ontologi_graf_single_relation.png                                  # Skema ontologi bipartit 1 busur berfitur
    ├── ilustrasi_transfer_tammy_abraham.png                               # Ilustrasi instans nyata (Chelsea -> AS Roma)
    ├── arsitektur_model_final.png                                         # Arsitektur menyeluruh pipeline model final
    ├── arsitektur_encoder_bipartit.png                                    # Encoder 2-lapis selaras ontologi bipartit
    ├── ena_distribusi_derajat.png                                         # Distribusi derajat Player & Club
    ├── ena_top10_pagerank.png                                             # Top-10 klub berdasarkan Weighted PageRank
    ├── ena_pola_temporal.png                                            # Tren tahunan & bulanan transfer
    ├── visualisasi_subgraf_nyata.png                                      # Subgraf bipartit aktual 5 klub sentral
    ├── visualisasi_riwayat_kronologis.png                                 # Alur transfer kronologis 4 pemain aktif
    ├── kurva_loss_train_val.png                                           # Kurva training & validation loss per epoch + Val MRR
    ├── hasil_link_prediction_test.png                                     # Kurva Hits@K dan metrik per segmen (data test)
    └── graf_prediksi_vs_aktual_test.png                                   # Subgraf bipartit: busur aktual vs Top-3 prediksi
```