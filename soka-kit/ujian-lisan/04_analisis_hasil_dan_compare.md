# 04. Analisis Hasil & Perbandingan Evolusi Versi

## Ringkasan Komparasi Lintas Generasi

| Versi / Pendekatan | Karakteristik Utama | Perilaku Sub-Skor ($Q$ vs $K$) | Skor Benchmark |
| :--- | :--- | :--- | :---: |
| **Generasi Awal (`GA` / `MBA`)** | Pencarian berbasis populasi tanpa *surrogate* khusus | Boros *evaluation budget*, konvergensi lambat pada instance besar | ~85 – 89 |
| **`GSID_TSALNS.py` / `mld_sa_v1.py`** | SA + *surrogate* dengan fungsi objektif skalar gabungan (tanpa *decoupling*) | *Quality* ($Q$) tinggi (~97), tapi *Compliance* ($K$) tertahan di ~70–77% akibat penumpukan *task* | 91 – 93 |
| **Eksperimen Penalti Statis Tinggi** | Bobot penalti SLA dinaikkan drastis sejak iterasi 0 | *Acceptance rate* SA anjlok (*premature convergence*) | 88 – 90 |
| **`mld_sa_v2.py` (Final)** | **Multi-Level Decoupled SA + Targeted Move + Top-K Exact Handoff** | *Quality* ($Q$) terjaga (~96–97) **dan** *Compliance* ($K$) terkunci tinggi | **95 / 100** |

## Kesimpulan Diagnostik
1. **Penyebab Utama Lonjakan 93 -> 95:** Menghilangkan tarik-menarik gradien antara *cost* dan *deadline* melalui pembagian level prioritas, serta menutup celah *surrogate drift* di akhir iterasi.
2. **Stabilitas Lintas Dataset:** Konsisten mencapai **95/100** pada karakteristik beban berbeda (`P-G-T`, `P-R-T`, dan `P-S-T`) pada kedua versi pengujian.
