# 05. Cheat Sheet Rumus & Parameter Kunci

## 1. Formula Inti Simulated Annealing
- **Selisih Energi (Fitness):** $\Delta E = F(S_{new}) - F(S_{curr})$
- **Probabilitas Penerimaan Solusi Lebih Buruk:**
  $$P(\text{accept}) = \exp\left(-\frac{\Delta E}{T}\right)$$
- **Penurunan Suhu Geometris:**
  $$T_{k+1} = \alpha \cdot T_k$$

## 2. Komponen Evaluasi Penjadwalan
- **Makespan:** $C_{\max} = \max_{j \in VM} (\text{CompletionTime}_j)$
- **SLA Tardiness (Keterlambatan):** $\text{Tardiness}_i = \max(0, \text{FinishTime}_i - \text{Deadline}_i)$
- **Kapasitas RAM (Hard Constraint):** $\sum_{i \in \text{VM}_j} \text{RAM}_i \le \text{CapacityRAM}_j$
- **Total Cost:** $\sum_{j \in VM} (\text{ActiveTime}_j \times \text{PricePerUnit}_j)$

## 3. Daftar Parameter Paling Berpengaruh di `mld_sa_v2.py`
- **`phase_split`:** Ambang batas pemisahan fase *compliance-first* dan *cost-optimization*.
- **`w_ram` & `w_sla`:** Bobot penalti pelanggaran RAM (keras) dan keterlambatan *deadline* (adaptif terhadap suhu).
- **`top_k_exact`:** Jumlah kandidat *elite* dari *surrogate* yang diverifikasi ulang dengan fungsi objektif asli (*exact*).
- **`alpha` & `reheat_threshold`:** Faktor pendinginan dan ambang iterasi stagnasi sebelum *reheating*.
