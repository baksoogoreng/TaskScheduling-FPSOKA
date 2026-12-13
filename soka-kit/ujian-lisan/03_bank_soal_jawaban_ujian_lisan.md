# 03. Bank Soal & Jawaban Ujian Lisan (`mld_sa_v2.py`)

## Bagian I: 8 Pertanyaan Utama Evolusi & Keputusan Desain

### 1. Kenapa pilih algoritma itu (`MLD-SA v2`)?
- **Efisiensi Budget Evaluasi:** Algoritma berbasis populasi seperti GA membutuhkan puluhan evaluasi per generasi sehingga cepat kehabisan *budget* sebelum konvergen. *Simulated Annealing* (SA) fokus mengoptimasi satu lintasan solusi menggunakan *incremental delta update* $O(1)$, sehingga bisa melakukan jauh lebih banyak eksplorasi dalam batas waktu yang sama.
- **Lolos dari Local Optima:** Probabilitas penerimaan $\exp(-\Delta E / T)$ dikombinasikan dengan *reheating* mencegah algoritma terjebak pada konfigurasi VM yang suboptimal.
- **Pemisahan Konflik Tujuan (Decoupling):** Penjadwalan *cloud* memiliki objektif yang saling bertentangan (biaya murah vs kepatuhan *deadline* dan RAM). Memecahnya ke level terpisah memastikan kelayakan (*feasibility*) terkunci dulu sebelum menekan biaya.

### 2. Apa versi awal yang dicoba?
- **Eksplorasi Awal (Sebelum Decoupling):** Mencoba pendekatan metaheuristik standar dan hibrida seperti **GA**, **MBA (Modified Bat Algorithm)**, dan **`GSID_TSALNS.py`** (kombinasi SA dan ALNS berbasis *surrogate*) yang masih menjumlahkan seluruh penalti dan biaya dalam satu fungsi skalar tunggal.
- **Generasi Pertama MLD-SA (`mld_sa_v1.py`):** Menggunakan SA berbasis *surrogate* dengan jadwal pendinginan eksponensial biasa tanpa pemisahan fase penguncian *constraint* dan tanpa verifikasi ulang *exact* pada akhir iterasi.

### 3. Apa masalah pertama yang ditemukan?
- **Konflik Gradien Quality ($Q$) vs Compliance ($K$):** Pada `v1`, karena penalti *deadline* dan biaya digabung langsung, algoritma cenderung menumpuk terlalu banyak *task* ke sedikit VM murah demi mengejar *Quality* tinggi (~97), namun antrean memanjang sehingga *deadline* terlewati (*Compliance* turun ke 70–77%) dan skor mentok di **91–93**.
- **Surrogate Drift:** Kandidat terbaik versi *surrogate* di akhir iterasi ternyata memiliki nilai lebih buruk saat dinilai oleh fungsi objektif asli (`judge.py`).

### 4. Apa percobaan yang gagal?
- **Menaikkan Bobot Penalti SLA Secara Ekstrem Sejak Awal:** Membuat *acceptance probability* pada SA langsung anjlok (*premature convergence*), pencarian berhenti mengeksplorasi ruang solusi, dan skor turun ke **88–90**.
- **Operator Destroy-and-Repair (LNS) Berskala Besar di Setiap Suhu:** Menghabiskan jatah waktu/evaluasi tanpa menyelesaikan *bottleneck* spesifik pada VM yang kelebihan beban.

### 5. Bagaimana menemukan bug/parameter yang mengubah skor?
- Dengan melakukan **komparasi log metrik per komponen secara lokal** pada dataset **`P-G-T.json`**, **`P-R-T.json`**, dan **`P-S-T.json`** (membandingkan skor total, sub-skor *Quality* $Q$, sub-skor *Compliance* $K$, serta nilai *fitness*).
- Dari log tersebut terbukti bahwa skor **95+** hanya tercapai bila pemenuhan *constraint* (RAM & SLA) dikunci lebih dulu baru kemudian mengoptimalkan biaya, serta kandidat *top-K* di akhir iterasi diverifikasi ulang memakai *exact fitness*.

### 6. Parameter mana yang paling berpengaruh?
1. **`phase_split` (Rasio Pembagian Fase / Decoupling Threshold):** Menentukan titik transisi dari fase penguncian *compliance* menuju fase optimasi *cost* & *makespan*.
2. **`w_ram` & `w_sla` (Bobot Penalti Adaptif):** Memberikan penalti keras untuk batas RAM dan menaikkan penalti SLA secara progresif seiring penurunan suhu.
3. **`top_k_exact` (Ukuran Verifikasi Exact):** Menentukan berapa banyak kandidat *elite* dari *surrogate* yang dievaluasi ulang menggunakan fungsi *exact* sebelum memilih *global best*.
4. **`alpha` & `reheat_threshold` (Cooling Rate & Reheating):** Menjaga agar pencarian tidak membeku terlalu cepat pada instance padat seperti `P-S-T`.

### 7. Apa perubahan terakhir sebelum submission final (`v1` -> `v2`)?
- **Multi-Level Decoupling:** Memisahkan fase stabilisasi *constraint* (RAM & SLA) dari fase optimasi *Quality* ($Q$).
- **Hybrid Surrogate-to-Exact Handoff:** Memakai *surrogate* cepat selama pencarian utama lalu melakukan verifikasi *exact* pada kandidat *top-K* di akhir untuk menghilangkan *surrogate drift*.
- **Targeted Neighborhood Move:** Mengganti pemindahan acak murni menjadi pemindahan berbasis *deadline slack* (memindahkan *task* yang terlambat ke VM dengan *slack time* terbesar) dan *swap* penyeimbang beban antar-VM.

### 8. Apa bukti hasil run yang mendukung perubahan tersebut?
- **Lonjakan Skor Konsisten ke 95/100:** Pada evaluasi benchmark lokal (`P-G-T`, `P-R-T`, dan `P-S-T`), skor meningkat dari maksimal **93/100** pada versi sebelumnya (`GSID_TSALNS.py` / `v1`) menjadi **95/100** secara konsisten pada kedua versi evaluasi.
- **Keseimbangan Sub-Skor ($Q$ dan $K$):** `mld_sa_v2.py` mampu menjaga nilai *Quality* ($Q$) di kisaran ~96–97 sekaligus mengangkat *Compliance* ($K$) jauh lebih tinggi dibanding `v1`, sehingga nilai *fitness* keseluruhan jauh lebih optimal.

---

## Bagian II: Pertanyaan Teknis Tambahan dari Penguji

### 9. Bagaimana representasi solusi di dalam kode?
- Menggunakan array pemetaan langsung berukuran $N$ (jumlah *task*), di mana elemen ke-$i$ menyimpan indeks VM tujuan untuk *task* ke-$i$. Struktur ini memakan memori $O(N)$ dan membuat operasi *move* maupun *swap* berjalan dalam $O(1)$.

### 10. Bagaimana cara menjaga agar tidak ada pelanggaran RAM?
- Setiap kali kandidat *move* atau *swap* dibangkitkan, kode mengecek total kebutuhan RAM pada VM yang terdampak. Jika melebihi kapasitas RAM maksimum VM tersebut, perpindahan ditolak atau diberi penalti dominan sehingga tidak pernah terpilih sebagai solusi final.

### 11. Mengapa solusi awal tidak dibuat acak murni?
- Inisialisasi acak murni pada instance besar sering menghasilkan puluhan pelanggaran RAM dan SLA di awal sehingga sebagian besar *budget* iterasi terbuang hanya untuk memperbaiki solusi rusak. Inisialisasi heuristik (*best-fit*) membuat SA langsung mulai dari titik yang mendekati layak.

### 12. Apa dampak jika `top_k_exact` diset terlalu besar atau terlalu kecil?
- Jika terlalu kecil (misal 1), risiko *surrogate drift* masih tinggi karena kandidat terbaik kedua/ketiga yang sebenarnya lebih unggul secara *exact* tidak ikut terverifikasi. Jika terlalu besar, jatah waktu habis untuk evaluasi *exact* dan mengurangi jumlah iterasi eksplorasi SA.
