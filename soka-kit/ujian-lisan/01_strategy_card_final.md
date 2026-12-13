# 01. Strategy Card Final — `mld_sa_v2.py`

## Card 1: Ide Utama Algoritma (Main Idea)
**Multi-Level Decoupled Simulated Annealing (`MLD-SA v2`)** memecah masalah optimasi penjadwalan *cloud* menjadi dua level prioritas yang dipisahkan (*decoupled*) agar tujuan yang saling bertentangan tidak saling merusak:
1. **Level 1 — Feasibility & Compliance Lock:** Mengunci pemenuhan kapasitas RAM (nol pelanggaran) dan menekan pelanggaran *SLA deadline* seminimal mungkin terlebih dahulu.
2. **Level 2 — Cost & Makespan Refinement:** Setelah solusi berada di zona layak (*feasible*), algoritma mengoptimalkan penghematan biaya sewa VM dan memperkecil *makespan* tanpa mengorbankan *compliance*.
3. **Targeted Neighborhood Search:** Memadukan pemindahan *task* berbasis *deadline slack*, pertukaran antar-VM (*swap*), dan pemindahan beban dari VM *bottleneck*.

## Card 2: Budget Evaluasi & Penggunaan Surrogate
- **Efisiensi Budget:** Karena evaluasi *exact* memakan waktu lebih besar pada instance padat (`P-S-T`), pencarian utama menggunakan **incremental surrogate model** yang hanya menghitung selisih perubahan (*delta update*) pada VM yang terdampak.
- **Mencegah Surrogate Drift:** Di akhir setiap fase dan saat seleksi final, daftar kandidat terbaik (**Top-K**) dievaluasi ulang memakai **exact evaluator** sehingga skor akhir dijamin selaras dengan `judge.py`.

## Card 3: Penanganan SLA Deadline, Cost, dan RAM
- **Kapasitas RAM (Hard Constraint):** Divalidasi langsung saat pembangkitan kandidat tetangga (*neighbor*) dan dikenai penalti keras (*hard penalty*) jika terlampaui.
- **SLA Deadline (Adaptive Penalty + Directed Move):** Bobot penalti keterlambatan ditingkatkan secara adaptif seiring penurunan suhu, didukung operator yang secara aktif memindahkan *task* terlambat ke VM dengan *slack time* terbesar.
- **Cost / Biaya (Soft Objective):** Ditekan pada fase kedua dengan mengonsolidasikan beban ke VM berbiaya efisien selama batas *deadline* tetap terpenuhi.

## Card 4: Deklarasi Penggunaan AI (AI Declaration)
- **Penggunaan AI:** Dimanfaatkan untuk *brainstorming* perbandingan karakteristik metaheuristik (GA, MBA, SA-ALNS, dan MLD-SA), penyusunan struktur dokumentasi ujian lisan, serta analisis diagnostik log perbandingan metrik $Q$ dan $K$.
- **Kemandirian Pengembang:** Desain arsitektur *decoupling*, implementasi `mld_sa_v2.py`, proses *tuning* parameter lokal pada dataset `P-G-T`, `P-R-T`, dan `P-S-T`, serta validasi skor 95 dilakukan dan dikuasai sepenuhnya oleh tim pengembang.
