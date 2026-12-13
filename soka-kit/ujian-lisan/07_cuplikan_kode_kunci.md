# 07. Cuplikan Blok Kode Kunci (`mld_sa_v2.py`)

Saat ujian lisan, penguji biasanya meminta menunjukkan 4 bagian utama di dalam `mld_sa_v2.py`:
1. **Inisialisasi Solusi Awal (`init_solution`):** Pemetaan awal *task* ke VM yang memenuhi kapasitas RAM dan meminimalkan keterlambatan awal.
2. **Fungsi Evaluasi Decoupled (`evaluate_surrogate` & `evaluate_exact`):** Pemisahan perhitungan penalti *hard constraint* (RAM & SLA) dari biaya operasional (*cost*) dan *makespan*.
3. **Generator Tetangga Terarah (`get_neighbor`):** Pemilihan antara *move*, *swap*, dan pemindahan *task* dari VM *bottleneck* / *overdue* ke VM dengan *slack time* terbesar.
4. **Loop SA + Reheating + Top-K Verification:** Kriteria penerimaan Metropolis $\exp(-\Delta E / T)$, pemanasan ulang saat stagnan, dan evaluasi ulang *exact* terhadap kandidat *top-K* sebelum return solusi akhir.

*(Buka file `ujian-lisan/mld_sa_v2.py` secara berdampingan dengan catatan ini saat sesi bedah kode dengan penguji).*
