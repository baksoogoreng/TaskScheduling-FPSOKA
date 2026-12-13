# 06. Simulasi & Pembagian Tugas 4 Anggota Kelompok

Agar presentasi dan tanya jawab ujian lisan berjalan terstruktur dan merata untuk 4 anggota kelompok:

## Pembagian Fokus Materi
1. **Anggota 1 — Arsitektur & Alasan Pemilihan Algoritma (`MLD-SA v2`):**
   - Menjelaskan mengapa memilih *Simulated Annealing* dengan arsitektur *Multi-Level Decoupled* dibanding GA/MBA.
   - Menjelaskan representasi solusi dan mekanisme *cooling + reheating*.
2. **Anggota 2 — Operator Neighborhood & Penanganan Constraint (RAM, SLA, Cost):**
   - Menjelaskan cara kerja *Single-Task Move*, *Two-Task Swap*, dan *Deadline-Aware / Bottleneck Shift*.
   - Menjelaskan strategi penguncian kapasitas RAM dan pemenuhan *SLA deadline* sebelum optimasi biaya.
3. **Anggota 3 — Manajemen Budget, Surrogate Model & Pencegahan Surrogate Drift:**
   - Menjelaskan cara kerja *incremental delta evaluation* pada *surrogate*.
   - Menjelaskan mekanisme *Top-K Exact Handoff* agar hasil akhir 100% akurat terhadap penilai asli.
4. **Anggota 4 — Evolusi Eksperimen, Tuning Parameter & Analisis Skor 95:**
   - Memaparkan perjalanan dari versi awal (`GSID_TSALNS.py` / `v1`), masalah konflik $Q$ vs $K$, eksperimen penalti statis yang gagal, hingga perubahan akhir di `v2` yang menembus skor **95/100**.
