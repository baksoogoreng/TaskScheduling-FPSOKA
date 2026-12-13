# CHEATSHEET KILAT UJIAN LISAN — `mld_sa_v2.py` (SKOR 95/100)

- **1. Kenapa pilih `MLD-SA v2`?**
  SA hemat *evaluation budget* (pakai *delta update* $O(1)$ dibanding GA yang boros populasi), bisa keluar dari *local optima* lewat $\exp(-\Delta E / T)$ + *reheating*, dan *Multi-Level Decoupling* memisahkan konflik antara kepatuhan (*RAM/SLA*) dengan efisiensi biaya (*Cost*).
- **2. Versi awal yang dicoba?**
  `GA`, `MBA`, dan `GSID_TSALNS.py` (SA+ALNS skalar gabungan), lalu `mld_sa_v1.py` (SA *surrogate* 1 fase tanpa *decoupling* dan tanpa verifikasi *exact* di akhir).
- **3. Masalah pertama yang ditemukan?**
  Konflik $Q$ vs $K$: di `v1`, *task* menumpuk di VM murah ($Q$ ~97) tapi melanggar *deadline* ($K$ turun ke 70–77%, skor mentok **91–93**), ditambah *surrogate drift* di akhir iterasi.
- **4. Percobaan yang gagal?**
  (a) Menaikkan penalti SLA secara statis & ekstrem sejak awal $\rightarrow$ SA membeku dini (*premature convergence*), skor turun ke **88–90**. (b) LNS *destroy-repair* terlalu besar di tiap suhu $\rightarrow$ boros *budget* tanpa atasi *bottleneck*.
- **5. Cara menemukan bug/parameter kunci?**
  Komparasi log sub-skor lokal ($Q$, $K$, *Fitness*) pada `P-G-T`, `P-R-T`, dan `P-S-T` $\rightarrow$ terbukti skor **95+** butuh *constraint-first* dan verifikasi *exact* untuk kandidat *top-K*.
- **6. Parameter paling berpengaruh?**
  `phase_split` (batas fase *compliance* vs *cost*), `w_ram` & `w_sla` (penalti adaptif), `top_k_exact` (jumlah kandidat diverifikasi *exact*), dan `alpha` + `reheat_threshold` (pendinginan & pemanasan ulang).
- **7. Perubahan terakhir sebelum final (`v1` -> `v2`)?**
  (1) *Multi-level decoupling* (kunci RAM & SLA dulu baru optimasi biaya), (2) *Hybrid surrogate-to-exact handoff* pada *top-K*, (3) *Targeted move* berbasis *deadline slack* & *swap* penyeimbang beban.
- **8. Bukti hasil run?**
  Skor naik konsisten dari **93** menjadi **95/100** pada kedua versi evaluasi (`P-G-T`, `P-R-T`, `P-S-T`) dengan $Q$ terjaga (~96–97) dan $K$ meningkat signifikan.
