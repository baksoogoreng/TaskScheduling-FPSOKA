# TaskScheduling-FPSOKA

Workspace kelompok untuk Final Project **Strategi Optimasi Komputasi Awan (SOKA)**, contest
**Hybrid Task Scheduling 2026** di [SOKA Judge](https://soka.it-its.id/).

## Struktur

```
soka-kit/            # kit resmi (JANGAN diubah): SDK, local judge, 6 public instance + oracle, 2 contoh
  soka_sdk.py        #   SDK, otomatis dipakai oleh judge
  judge.py, soka/    #   local judge (hasil sama dengan server untuk public instance)
  examples/          #   edd_mct.py (0 FE), local_search.py (surrogate filter)
  instances/         #   P-{G,R,S}-{T,N}.json (+ .oracle.json berisi durasi aktual, khusus lokal)
```
## Jadwal kelompok

Graded run dibuka **Jum, 4 Des 2026 00:00 WIB** dan ditutup **Jum, 11 Des 2026 23:59 WIB**.
Kuotanya **10 graded run/hari** (reset 00:00 WIB) dan hanya 1 yang boleh antre sekaligus. Sampai 3 Des hanya bisa latihan: bench lokal + test run (1 instance, maks 1x per 2 menit per kelompok).

| Tanggal | Giliran | Pembagian kuota (usulan) |
|---|---|---|
| 30 Nov – 3 Des | Semua: latihan lokal + test run | — |
| Jum 4 Des (genap) | Tiffa, Raissa, Made | 4 / 3 / 3 |
| Sab 5 Des (ganjil) | Asya, Kimcun | 5 / 5 |
| Min 6 Des (genap) | Tiffa, Raissa, Made | 3 / 4 / 3 |
| Sen 7 Des (ganjil) | Asya, Kimcun | 5 / 5 |
| Sel 8 Des (genap) | Tiffa, Raissa, Made | 3 / 3 / 4 |
| Rab 9 Des (ganjil) | Asya, Kimcun | 5 / 5 |
| Kam 10 Des | 2 algoritma terbaik | 5 / 5 |
| Jum 11 Des | 2 algoritma terbaik, lalu tandai ★ final | 5 / 5 (tutup 23:59) |