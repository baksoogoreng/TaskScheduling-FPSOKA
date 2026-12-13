# 02. Bedah Kode & Alur Eksekusi (`mld_sa_v2.py`)

## 1. Tahap Inisialisasi & Preprocessing
- **Parsing Input:** Membaca spesifikasi daftar VM (kapasitas CPU/MIPS, batas RAM, harga per satuan waktu) serta daftar *task* (panjang instruksi/beban komputasi, kebutuhan RAM, waktu kedatangan, dan *SLA deadline*).
- **Constructive Initial Solution:** Membangun jadwal awal secara heuristik (*best-fit* berbasis kecukupan RAM dan kecepatan eksekusi VM) sehingga iterasi awal langsung dimulai dari titik yang mendekati layak (*near-feasible*), bukan acak murni.

## 2. Loop Utama Multi-Level Decoupled SA
- **Fase 1 (Constraint Stabilization):** Fokus utama fungsi evaluasi diarahkan untuk menghilangkan pelanggaran RAM dan menekan jumlah *task* yang melewati *deadline*.
- **Fase 2 (Quality & Cost Optimization):** Setelah *compliance* stabil, bobot efisiensi biaya (*cost*) dan *makespan* diaktifkan penuh untuk memadatkan penggunaan VM murah yang masih memiliki kelonggaran waktu.
- **Cooling & Reheating Schedule:** Suhu diturunkan secara geometris ($T_{k+1} = \alpha \cdot T_k$). Jika pencarian mengalami stagnasi selama sejumlah iterasi (`reheat_threshold`), suhu dinaikkan kembali secara terukur agar lolos dari *local optima*.

## 3. Operator Neighborhood
1. **Single-Task Move:** Memindahkan satu *task* ke VM lain yang memenuhi syarat RAM.
2. **Two-Task Swap:** Menukar dua *task* di antara dua VM berbeda untuk menyeimbangkan beban tanpa lonjakan RAM.
3. **Deadline-Aware / Bottleneck Shift:** Memilih *task* dari VM dengan *makespan* tertinggi atau *task* yang melanggar *deadline*, lalu mengarahkannya ke VM dengan *slack time* terbesar.

## 4. Surrogate-to-Exact Verification (Top-K Handoff)
- Kandidat terbaik selama pencarian *surrogate* disimpan ke dalam *elite candidate pool*.
- Sebelum solusi dikembalikan sebagai hasil akhir, seluruh kandidat dalam *pool* tersebut dihitung ulang dengan fungsi *exact objective* untuk memilih solusi terbaik yang sesungguhnya.
