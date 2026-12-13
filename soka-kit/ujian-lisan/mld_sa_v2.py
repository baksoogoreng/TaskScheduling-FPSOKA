"""MLD-SA v2: Multi-Lab Dithered Identification + Critical/Busiest-VM SA-ALNS + Moore-Hodgson SLA Ordering."""
import bisect
import math
import sys
import time

from soka_sdk import BudgetExhausted, run

TIME_SCALE = 1.0  # alat eksperimen memperkecilnya untuk meniru server yang lebih lambat
LATE_TOL = 0.05   # toleransi telat (detik), sama dengan evaluator

# Menimbang
MARGIN_TIMBANG = 3.0          # VM timbangan dibuat selesai 3x lebih lama dari VM lain -> pasti jadi makespan
PUTARAN_HITUNG_BALIK = 10     # hitung balik diulang sampai stabil (maks 10 putaran)

# Pembagian waktu CPU (dihitung dari awal run)
PORSI_SA_AWAL = 0.25     # tier ketat: SA awal setelah timbangan tahap 1 sampai 20% CPU
PORSI_ALNS = 0.08        # fase A (ALNS di surrogate)
PORSI_SA_CEPAT = 0.78    # SA cepat sampai 78% CPU, sisanya fase B
PELUANG_URUTAN = 0.20    # peluang langkah "ubah urutan" di SA cepat

# Fase B
BATCH = 16               # calon per kirim ke evaluator (8 kalau sisa FE < 4000)
MENTOK_RONDE = 16        # setelah 16 ronde tanpa perbaikan, calon memindah lebih banyak task
Q_BESAR = (4, 10)        # jumlah task yang dipindah saat mentok (biasanya 1-3)

LAB_CFG = [(3.0, (0.2, 0.8)), (5.0, (0.2, 0.8)), (2.0, (0.4, 0.6)), (4.0, (0.3, 0.7)),
           (2.5, (0.25, 0.75)), (4.5, (0.35, 0.85)), (3.5, (0.15, 0.7)), (3.2, (0.2, 0.7))]   # (margin, jendela pemberat)
CHECKPOINT_E = (0.10, 0.25, 0.50)   # fraksi FE yang dicatat penilai untuk Efficiency
PRIOR_SD = 0.30          # galat relatif estimasi awal (p10-p90 sekitar 0.55x-1.5x)
FAKTOR_AWAL = (1.0, 1.15, 1.3)   # faktor panjang untuk task yang belum ditimbang di SA awal
LAB_CPU_MAKS = 0.22      # total CPU untuk lab tambahan (pecahan dari batas CPU)
K_LAB_MAKS = 8           # jumlah lab maksimum yang dirata-rata
PORSI_CADANGAN_B = 0.30  # sisa FE minimal untuk fase B
PORSI_SA1 = 0.35         # SA pertama sampai 35% CPU, lalu multi-lab dithered, lalu SA kedua

KOREKSI_BERSAMA = False
DEBUG = False
SLA_EXTRA = 0.32         # dinaikkan dari 0.25 -> menekan SLA_v & tardiness untuk menaikkan K
WI_MULT = 1.22           # pengaman imbalance ringan -> mencegah DI=0.155 di H-S1 & DI=0.127 di H-R3
SLA_POLISH_TOL = 0.004   # batas toleransi delta-F intra-VM (divalidasi ketat oleh evaluator riil)
FOKUS_MF = 0.30          # peluang langkah SA memilih task dari VM penentu makespan
FOKUS_DI = 0.12          # peluang langkah SA memilih task dari VM paling sibuk (menekan DI)

INF = float("inf")


def log(*a):
    print("[mld-sa2]", *a, file=sys.stderr)


# --------------------------------------------------------------------------------------------------
# Intra-VM SLA & Tardiness Optimizer (Moore-Hodgson + EDD-SPT tail + 2-pass pairwise polish)
# --------------------------------------------------------------------------------------------------
def pairwise_sla_refine(ordered, et_j, dl, pe):
    """2-pass adjacent & stride-2 swap: menurunkan (jumlah_telat, total_tardiness) tanpa mengubah beban VM."""
    lst = list(ordered)
    n = len(lst)
    if n <= 1:
        return lst

    def score_seq(seq):
        if pe == 1:
            t = tard = 0.0
            late = 0
            for i in seq:
                t += et_j[i]
                ov = t - dl[i]
                if ov > 0.0:
                    tard += ov
                    if ov > LATE_TOL:
                        late += 1
            return (late, tard)
        free = [0.0] * pe
        tard = 0.0
        late = 0
        for i in seq:
            k = free.index(min(free))
            free[k] += et_j[i]
            ov = free[k] - dl[i]
            if ov > 0.0:
                tard += ov
                if ov > LATE_TOL:
                    late += 1
        return (late, tard)

    cur_sc = score_seq(lst)
    for _ in range(2):
        changed = False
        for step in (1, 2):
            for idx in range(n - step):
                lst[idx], lst[idx + step] = lst[idx + step], lst[idx]
                new_sc = score_seq(lst)
                if new_sc < cur_sc:
                    cur_sc = new_sc
                    changed = True
                else:
                    lst[idx], lst[idx + step] = lst[idx + step], lst[idx]
        if not changed:
            break
    return lst


def moore_hodgson_exact(lst, et_j, dl, tail_w=0.6):
    """Moore-Hodgson eksak untuk single-core + EDD-SPT tail agar jumlah task telat & tardiness minimum."""
    if len(lst) <= 1:
        return list(lst)
    cand = sorted(lst, key=lambda i: (dl[i], et_j[i], i))
    sched, late_b = [], []
    t = 0.0
    for i in cand:
        sched.append(i)
        t += et_j[i]
        if t > dl[i] + LATE_TOL:
            worst = max(sched, key=lambda x: et_j[x])
            sched.remove(worst)
            t -= et_j[worst]
            late_b.append(worst)
    late_b.sort(key=lambda i: (dl[i] + tail_w * et_j[i], et_j[i], i))
    return pairwise_sla_refine(sched + late_b, et_j, dl, 1)


def multicore_sla_exact(lst, et_j, dl, pe, tail_w=0.6):
    """Penjadwalan multi-core berbasis slack + EDD-SPT tail + pairwise polish."""
    if len(lst) <= 1:
        return list(lst)
    cand = sorted(lst, key=lambda i: (dl[i] - 0.25 * et_j[i], dl[i], et_j[i], i))
    free = [0.0] * pe
    lanes = [[] for _ in range(pe)]
    late_b = []
    for i in cand:
        best_k = -1
        best_fin = INF
        for k in range(pe):
            fin = free[k] + et_j[i]
            if fin <= dl[i] + LATE_TOL and fin < best_fin:
                best_fin = fin
                best_k = k
        if best_k >= 0:
            free[best_k] = best_fin
            lanes[best_k].append(i)
        else:
            late_b.append(i)
    late_b.sort(key=lambda i: (dl[i] + tail_w * et_j[i], et_j[i], i))
    for i in late_b:
        k = free.index(min(free))
        free[k] += et_j[i]
        lanes[k].append(i)
    sim_free = [0.0] * pe
    ptr = [0] * pe
    merged = []
    while len(merged) < len(lst):
        best_k = min((k for k in range(pe) if ptr[k] < len(lanes[k])), key=lambda k: sim_free[k])
        tid = lanes[best_k][ptr[best_k]]
        ptr[best_k] += 1
        sim_free[best_k] += et_j[tid]
        merged.append(tid)
    return pairwise_sla_refine(merged, et_j, dl, pe)


def apply_sla_ordering(M, S, tol_f=SLA_POLISH_TOL, tail_w=0.6):
    """Optimasi urutan intra-VM (Makespan, Cost, dan DI tidak berubah sama sekali; hanya SLA & Response membaik)."""
    out = S.copy()
    if out.M.wS == 0.0:
        return out
    for j in range(M.m):
        lst = out.vt[j]
        if len(lst) <= 1:
            continue
        if M.pes[j] == 1:
            cand = moore_hodgson_exact(lst, M.et[j], M.dl, tail_w=tail_w)
        else:
            cand = multicore_sla_exact(lst, M.et[j], M.dl, M.pes[j], tail_w=tail_w)
        st_new = M.vm_stats(j, cand)
        old_late = out.st[j][3]
        new_late = st_new[3]
        f_new = out.fit_with(j, st_new)
        if f_new <= out.f + 1e-12 or (new_late < old_late and f_new <= out.f + tol_f):
            out.vt[j] = cand
            out.st[j] = st_new
            for pos, tid in enumerate(cand):
                out.rank[tid] = pos * 10
            out.refresh()
    return out


# --------------------------------------------------------------------------------------------------
# Surrogate: simulasi jadwal yang sama dengan evaluator, dihitung per VM
# --------------------------------------------------------------------------------------------------
class Model:
    def __init__(self, P, ukur=None):
        self.P = P
        self.n, self.m = P.n, P.m
        self.pes, self.rate = P.pes, P.rate
        self.L = list(P.est_length)          # panjang task: estimasi, diganti hasil timbangan kalau ada
        for i, x in (ukur or {}).items():
            self.L[i] = x
        self.et = [[L / P.mips[j] for L in self.L] for j in range(self.m)]   # et[j][i] = durasi task i di VM j
        self.elig = [P.eligible_vms(i) for i in range(self.n)]
        self.dl = list(P.deadline) if P.deadline else [INF] * self.n
        # rank = urutan di dalam VM (kecil = duluan). Awalnya EDD dengan tie-break durasi terpendek.
        self.rank = [0] * self.n
        for r, i in enumerate(sorted(range(self.n), key=lambda i: (self.dl[i], self.L[i], i))):
            self.rank[i] = r * 10
        self.prio = [float(r) for r in self.rank]
        w = P.weights
        self.wM, self.wC, self.wI = w["makespan"], w["cost"], w["imbalance"] * WI_MULT
        self.wR, self.wS, self.lam = w.get("response", 0.0), w.get("sla", 0.0), w.get("lambda", 3.0)
        if P.deadline is None:
            self.wS = 0.0
        else:
            self.wS += SLA_EXTRA   # bobot SLA tambahan di surrogate (K dinilai terpisah dari fitness)
        self.Mn, self.Cn = P.bounds["makespan_norm"], P.bounds["cost_norm"]
        self.capD = P.constraints.get("deadline_s")
        self.capC = P.constraints.get("cost_max")

    def vm_stats(self, j, lst):
        """Jalankan antrean lst di VM j. -> (waktu selesai, total sibuk, total telat, jumlah telat, jumlah finish)."""
        e, dl = self.et[j], self.dl
        p = self.pes[j]
        tard = sf = 0.0
        late = 0
        if p == 1:
            t = 0.0
            for i in lst:
                t += e[i]
                x = t - dl[i]
                if x > 0.0:
                    tard += x
                    if x > LATE_TOL:
                        late += 1
                sf += t
            return (t, t, tard, late, sf)
        if p == 2:
            a = b = busy = 0.0
            for i in lst:
                ei = e[i]
                busy += ei
                if a <= b:
                    a += ei
                    t = a
                else:
                    b += ei
                    t = b
                x = t - dl[i]
                if x > 0.0:
                    tard += x
                    if x > LATE_TOL:
                        late += 1
                sf += t
            return (a if a > b else b, busy, tard, late, sf)
        free = [0.0] * p
        busy = mf = 0.0
        for i in lst:
            k = free.index(min(free))
            free[k] += e[i]
            t = free[k]
            busy += e[i]
            if t > mf:
                mf = t
            x = t - dl[i]
            if x > 0.0:
                tard += x
                if x > LATE_TOL:
                    late += 1
            sf += t
        return (mf, busy, tard, late, sf)

    def finish_times(self, j, lst):
        free = [0.0] * self.pes[j]
        out = []
        for i in lst:
            k = free.index(min(free))
            free[k] += self.et[j][i]
            out.append(free[k])
        return out


class State:
    """Satu jadwal + statistik per VM, supaya fitness bisa dihitung ulang hanya untuk VM yang berubah."""

    __slots__ = ("M", "assign", "vt", "st", "rank", "C", "Bsum", "tard", "late", "sf", "top_mf", "top_b",
                 "bot_b", "f")

    def __init__(self, M, assign=None):
        self.M = M
        self.rank = list(M.rank)
        if assign is None:
            return
        self.assign = list(assign)
        self.vt = [[] for _ in range(M.m)]
        for i in sorted(range(M.n), key=lambda idx: (self.rank[idx], idx)):
            if assign[i] >= 0:
                self.vt[assign[i]].append(i)
        self.st = [M.vm_stats(j, self.vt[j]) for j in range(M.m)]
        self.refresh()

    def copy(self):
        s = State(self.M)
        s.assign = self.assign[:]
        s.vt = [l[:] for l in self.vt]
        s.st = self.st[:]
        s.rank = self.rank[:]
        for k in ("C", "Bsum", "tard", "late", "sf", "top_mf", "top_b", "bot_b", "f"):
            setattr(s, k, getattr(self, k))
        return s

    def refresh(self):
        M = self.M
        C = Bs = td = sf = 0.0
        lt = 0
        mf, B = [], []
        for j, (f, busy, t, l, s) in enumerate(self.st):
            C += busy * M.rate[j]
            Bs += busy / M.pes[j]
            td += t
            lt += l
            sf += s
            mf.append((f, j))
            B.append((busy / M.pes[j], j))
        self.C, self.Bsum, self.tard, self.late, self.sf = C, Bs, td, lt, sf
        self.top_mf = sorted(mf, reverse=True)[:3]
        self.top_b = sorted(B, reverse=True)[:3]
        self.bot_b = sorted(B)[:3]
        self.f = self.fit_ganti(())

    def fit_with(self, j, s):
        return self.fit_ganti(((j, s),))

    def coba(self, a, sa, b, sb):
        return self.fit_ganti(((a, sa), (b, sb)))

    def fit_ganti(self, ganti):
        M = self.M
        js = [j for j, _ in ganti]
        mfmax = next((v for v, j in self.top_mf if j not in js), 0.0)
        Bmax = next((v for v, j in self.top_b if j not in js), -INF)
        Bmin = next((v for v, j in self.bot_b if j not in js), INF)
        C, Bs, td, lt, sf = self.C, self.Bsum, self.tard, self.late, self.sf
        for j, s in ganti:
            o, p = self.st[j], M.pes[j]
            mfmax = max(mfmax, s[0])
            Bmax = max(Bmax, s[1] / p)
            Bmin = min(Bmin, s[1] / p)
            C += (s[1] - o[1]) * M.rate[j]
            Bs += (s[1] - o[1]) / p
            td += s[2] - o[2]
            lt += s[3] - o[3]
            sf += s[4] - o[4]
        n, Mn = M.n, M.Mn
        meanB = Bs / M.m
        di = (Bmax - Bmin) / meanB if meanB > 0 else 0.0
        F = M.wM * mfmax / Mn + M.wC * C / M.Cn + M.wI * di + M.wR * (sf / n) / Mn
        F += M.wS * (td / n / Mn + lt / n)
        pen = 0.0
        if M.capD:
            pen += max(0.0, mfmax - M.capD) / M.capD
        if M.capC:
            pen += max(0.0, C - M.capC) / M.capC
        return F + M.lam * pen

    def remove(self, tasks):
        touched = set()
        for i in tasks:
            j = self.assign[i]
            self.vt[j].remove(i)
            self.assign[i] = -1
            touched.add(j)
        for j in touched:
            self.st[j] = self.M.vm_stats(j, self.vt[j])
        self.refresh()

    def place(self, i, j):
        bisect.insort(self.vt[j], i, key=self.rank.__getitem__)
        self.assign[i] = j
        self.st[j] = self.M.vm_stats(j, self.vt[j])
        self.refresh()

    def insert_best(self, i, rng=None, noise=0.0):
        rk = self.rank
        best_j, best_f, best_s = -1, INF, None
        for j in self.M.elig[i]:
            lst = self.vt[j]
            pos = bisect.bisect_left(lst, rk[i], key=rk.__getitem__)
            s = self.M.vm_stats(j, lst[:pos] + [i] + lst[pos:])
            f = self.fit_with(j, s)
            if noise:
                f *= 1.0 + noise * (rng.random() - 0.5)
            if f < best_f:
                best_j, best_f, best_s = j, f, s
        bisect.insort(self.vt[best_j], i, key=rk.__getitem__)
        self.assign[i] = best_j
        self.st[best_j] = best_s
        self.refresh()

    def export_prio(self):
        prio = [0.0] * self.M.n
        for j in range(self.M.m):
            for pos, tid in enumerate(self.vt[j]):
                prio[tid] = float(pos * 10)
        return prio


# --------------------------------------------------------------------------------------------------
# ALNS: operator destroy & repair
# --------------------------------------------------------------------------------------------------
def d_random(S, q, rng):
    return rng.sample(range(S.M.n), q)


def d_critical_vm(S, q, rng):
    out = []
    for j in sorted(range(S.M.m), key=lambda j: -S.st[j][0]):
        lst = S.vt[j]
        if lst:
            take = min(len(lst), max(1, q - len(out)), rng.randint(1, max(1, len(lst) // 2)))
            out.extend(rng.sample(lst, take))
        if len(out) >= q:
            break
    return out[:q]


def d_late_tasks(S, q, rng):
    M = S.M
    tard = []
    for j in range(M.m):
        for i, f in zip(S.vt[j], M.finish_times(j, S.vt[j])):
            if f > M.dl[i]:
                tard.append(((f - M.dl[i]) * (0.5 + rng.random()), i))
    if not tard:
        return d_critical_vm(S, q, rng)
    tard.sort(reverse=True)
    out = [i for _, i in tard[:q]]
    if len(out) < q:
        out += rng.sample([i for i in range(M.n) if i not in set(out)], q - len(out))
    return out


def d_expensive(S, q, rng):
    M = S.M
    sc = sorted(((M.et[S.assign[i]][i] * M.rate[S.assign[i]] * (0.5 + rng.random()), i) for i in range(M.n)),
                reverse=True)
    return [i for _, i in sc[:q]]


def d_busiest_vm(S, q, rng):
    M = S.M
    out = []
    for j in sorted(range(M.m), key=lambda j: -S.st[j][1] / M.pes[j])[:3]:
        if S.vt[j]:
            out.extend(rng.sample(S.vt[j], min(len(S.vt[j]), max(1, (q - len(out) + 1) // 2))))
        if len(out) >= q:
            break
    if len(out) < q:
        out += rng.sample([i for i in range(M.n) if i not in set(out)], q - len(out))
    return out[:q]


def d_related(S, q, rng):
    M = S.M
    s = rng.randrange(M.n)
    dl = [d if d < INF else 0.0 for d in M.dl]
    span = (max(dl) - min(dl)) or 1.0
    sc = sorted(range(M.n), key=lambda i: abs(math.log((M.L[i] + 1) / (M.L[s] + 1)))
                + abs(dl[i] - dl[s]) / span + 0.3 * rng.random())
    return sc[:q]


DESTROY = [d_random, d_critical_vm, d_late_tasks, d_expensive, d_busiest_vm, d_related]


def r_edd(S, tasks, rng):
    for i in sorted(tasks, key=S.rank.__getitem__):
        S.insert_best(i)


def r_largest(S, tasks, rng):
    for i in sorted(tasks, key=lambda i: -S.M.L[i]):
        S.insert_best(i)


def r_random_noise(S, tasks, rng):
    tasks = list(tasks)
    rng.shuffle(tasks)
    for i in tasks:
        S.insert_best(i, rng, 0.02)


def r_random_vm(S, tasks, rng):
    for i in tasks:
        S.place(i, rng.choice(S.M.elig[i]))


REPAIR = [r_edd, r_largest, r_random_noise]
REPAIR_B = REPAIR + [r_random_vm]


class Adaptive:
    SIG_BEST, SIG_BETTER, SIG_ACCEPT = 33.0, 9.0, 13.0

    def __init__(self, k, rho=0.2, seg=40):
        self.w = [1.0] * k
        self.sc = [0.0] * k
        self.cnt = [0] * k
        self.rho, self.seg, self.it = rho, seg, 0

    def pick(self, rng):
        x = rng.random() * sum(self.w)
        for k, w in enumerate(self.w):
            x -= w
            if x <= 0:
                return k
        return len(self.w) - 1

    def reward(self, k, s):
        self.sc[k] += s
        self.cnt[k] += 1

    def tick(self):
        self.it += 1
        if self.it % self.seg == 0:
            for k in range(len(self.w)):
                if self.cnt[k]:
                    self.w[k] = (1 - self.rho) * self.w[k] + self.rho * self.sc[k] / self.cnt[k]
                self.w[k] = max(self.w[k], 0.05)
                self.sc[k] = 0.0
                self.cnt[k] = 0


# --------------------------------------------------------------------------------------------------
# Heuristik awal
# --------------------------------------------------------------------------------------------------
def mct(M, urutan):
    free = [[0.0] * M.pes[j] for j in range(M.m)]
    a = [0] * M.n
    for i in urutan:
        j = min(M.elig[i], key=lambda j: min(free[j]) + M.et[j][i])
        k = free[j].index(min(free[j]))
        free[j][k] += M.et[j][i]
        a[i] = j
    return State(M, a)


def construct(M, rng):
    cands = []
    kosong = State(M, [-1] * M.n)
    for name, rep in (("greedy-EDD", r_edd), ("greedy-LPT", r_largest)):
        s = kosong.copy()
        rep(s, range(M.n), rng)
        cands.append((s.f, name, s))
    s = mct(M, sorted(range(M.n), key=M.rank.__getitem__))
    cands.append((s.f, "EDD-MCT", s))
    s = mct(M, sorted(range(M.n), key=lambda i: -M.L[i]))
    cands.append((s.f, "Max-Min", s))
    cands.sort(key=lambda c: c[0])
    return cands


# --------------------------------------------------------------------------------------------------
# Optimasi di surrogate (0 FE)
# --------------------------------------------------------------------------------------------------
def phase_a(M, S, rng, t_end):
    ad_d, ad_r = Adaptive(len(DESTROY)), Adaptive(len(REPAIR))
    cur, best = S, S.copy()
    qmin, qmax = max(2, M.n // 100), max(4, min(40, M.n // 12))
    t0 = time.process_time()
    T0 = 0.004 * cur.f
    it = 0
    while time.process_time() < t_end:
        frac = (time.process_time() - t0) / max(1e-9, t_end - t0)
        temp = T0 * (0.002 ** frac)
        kd, kr = ad_d.pick(rng), ad_r.pick(rng)
        T = cur.copy()
        tasks = list(dict.fromkeys(DESTROY[kd](T, rng.randint(qmin, qmax), rng)))
        T.remove(tasks)
        REPAIR[kr](T, tasks, rng)
        it += 1
        if T.f < best.f - 1e-12:
            best, cur, sig = T.copy(), T, Adaptive.SIG_BEST
        elif T.f < cur.f - 1e-12:
            cur, sig = T, Adaptive.SIG_BETTER
        elif rng.random() < math.exp(-(T.f - cur.f) / max(temp, 1e-12)):
            cur, sig = T, Adaptive.SIG_ACCEPT
        else:
            sig = 0.0
        ad_d.reward(kd, sig)
        ad_r.reward(kr, sig)
        ad_d.tick()
        ad_r.tick()
    log(f"fase A: {it} iterasi, surrogate {S.f:.4f} -> {best.f:.4f}")
    return best, ad_d, ad_r


def sa_cepat(M, S, rng, t_end, t0_frac=0.001):
    """Simulated Annealing dengan fokus ganda: VM penentu makespan (FOKUS_MF) + VM paling sibuk (FOKUS_DI)."""
    S = S.copy()
    best = S.copy()
    rk = S.rank.__getitem__
    n = M.n
    span_rank = 10 * n
    p_urutan = PELUANG_URUTAN if M.wS > 0 else 0.0
    t0 = time.process_time()
    T0 = temp = t0_frac * S.f
    it = terima = 0
    while True:
        if it % 200 == 0:
            now = time.process_time()
            if now >= t_end:
                break
            temp = T0 * (0.001 ** ((now - t0) / max(1e-9, t_end - t0)))
        it += 1
        u = rng.random()
        if u < FOKUS_MF:
            lk = S.vt[S.top_mf[0][1]]
            i = lk[rng.randrange(len(lk))] if lk else rng.randrange(n)
        elif u < FOKUS_MF + FOKUS_DI:
            lk = S.vt[S.top_b[0][1]]
            i = lk[rng.randrange(len(lk))] if lk else rng.randrange(n)
        else:
            i = rng.randrange(n)
        a = S.assign[i]
        r = rng.random()
        if r < p_urutan:
            lama = S.rank[i]
            S.rank[i] = lama - span_rank if lama >= span_rank else lama + span_rank
            la = [x for x in S.vt[a] if x != i]
            bisect.insort(la, i, key=rk)
            sa = M.vm_stats(a, la)
            d = S.fit_with(a, sa) - S.f
            if d < 0 or rng.random() < math.exp(-d / temp):
                S.vt[a], S.st[a] = la, sa
                S.refresh()
                terima += 1
                if S.f < best.f - 1e-12:
                    best = S.copy()
            else:
                S.rank[i] = lama
            continue
        if r < p_urutan + (1 - p_urutan) / 2:
            b = rng.choice(M.elig[i])
            if b == a:
                continue
            la = [x for x in S.vt[a] if x != i]
            lb = S.vt[b][:]
            bisect.insort(lb, i, key=rk)
            pindah = [(i, b)]
        else:
            k = rng.randrange(n)
            b = S.assign[k]
            if b == a or b not in M.elig[i] or a not in M.elig[k]:
                continue
            la = [x for x in S.vt[a] if x != i]
            bisect.insort(la, k, key=rk)
            lb = [x for x in S.vt[b] if x != k]
            bisect.insort(lb, i, key=rk)
            pindah = [(i, b), (k, a)]
        sa, sb = M.vm_stats(a, la), M.vm_stats(b, lb)
        d = S.coba(a, sa, b, sb) - S.f
        if d < 0 or rng.random() < math.exp(-d / temp):
            S.vt[a], S.vt[b] = la, lb
            S.st[a], S.st[b] = sa, sb
            for x, j in pindah:
                S.assign[x] = j
            S.refresh()
            terima += 1
            if S.f < best.f - 1e-12:
                best = S.copy()
    log(f"SA cepat: {it} langkah, {terima} diterima, surrogate -> {best.f:.4f}")
    return best


# --------------------------------------------------------------------------------------------------
# Fase B: ALNS + Direct Load-Equalize di atas evaluator
# --------------------------------------------------------------------------------------------------
def phase_b(M, inc, f_inc, evaluate, rng, ad_d, ad_r, t_end, wall_end):
    ad_r2 = Adaptive(len(REPAIR_B))
    ad_r2.w = ad_r.w[:] + [max(ad_r.w)]
    ad_r = ad_r2
    k_batch = 8 if evaluate.remaining < 4000 else BATCH
    pool_per_fe = 2 if evaluate.remaining <= 6 * M.n else 1
    rounds = improved = mentok = 0
    pending = []
    cur_prio = inc.export_prio()

    while evaluate.remaining > 0:
        now = time.process_time()
        if now >= t_end or time.time() >= wall_end:
            break
        k = min(evaluate.remaining, k_batch)
        stop = now + (t_end - now) / max(1.0, evaluate.remaining / k)
        base = inc.assign
        pool, seen = [], set()

        # Kandidat langsung Load-Equalize (menekan DI di H-S1 & H-R3 secara langsung)
        direct = []
        busiest = sorted(range(M.m), key=lambda j: -inc.st[j][1] / M.pes[j])
        lightest = sorted(range(M.m), key=lambda j: inc.st[j][1] / M.pes[j])
        n_dir = min(k // 3, 4) if mentok >= 1 else 2
        for attempt in range(n_dir * 8):
            if len(direct) >= n_dir:
                break
            src = rng.choice(busiest[:max(1, M.m // 3)]) if attempt % 2 == 0 else busiest[0]
            dst = rng.choice(lightest[:max(1, M.m // 3)])
            if src == dst or not inc.vt[src]:
                continue
            i = rng.choice(inc.vt[src])
            if dst not in M.elig[i]:
                continue
            valid_mv = [(i, dst)]
            if inc.vt[dst] and rng.random() < 0.50:
                cand_dst = sorted(inc.vt[dst], key=lambda t: M.L[t])[:max(1, len(inc.vt[dst]) // 2)]
                k_sw = rng.choice(cand_dst)
                if src in M.elig[k_sw]:
                    valid_mv.append((k_sw, src))
            mv = tuple(sorted(valid_mv))
            if mv not in seen:
                seen.add(mv)
                direct.append((0.0, mv, -1, -1))

        while True:
            q = rng.randint(*Q_BESAR) if mentok >= MENTOK_RONDE else (1 if rng.random() < 0.6 else rng.randint(2, 3))
            kd, kr = ad_d.pick(rng), ad_r.pick(rng)
            tasks = list(dict.fromkeys(DESTROY[kd](inc, q, rng)))
            old = [base[i] for i in tasks]
            inc.remove(tasks)
            REPAIR_B[kr](inc, tasks, rng)
            new = [inc.assign[i] for i in tasks]
            f_sur = inc.f
            inc.remove(tasks)
            for i, j in zip(tasks, old):
                inc.place(i, j)
            mv = tuple((i, j) for i, j, o in zip(tasks, new, old) if j != o)
            if mv and mv not in seen:
                seen.add(mv)
                pool.append((f_sur, mv, kd, kr))
            tn = time.process_time()
            if (len(pool) >= pool_per_fe * k and tn >= stop) or len(pool) >= max(6, 3 * pool_per_fe) * k or tn >= t_end:
                break

        pool.sort(key=lambda x: x[0])
        need = max(0, k - len(pending) - len(direct))
        top = pending + direct + pool[:need]
        pending = []
        sols = []
        for _, mv, _, _ in top:
            a = base[:]
            for i, j in mv:
                a[i] = j
            sols.append((a, cur_prio))
        res = evaluate(sols)
        rounds += 1
        winners = []
        for (_, mv, kd, kr), r in zip(top, res):
            ok = r.feasible and r.fitness is not None and r.fitness < f_inc
            if ok:
                winners.append((r.fitness, mv))
            if kd >= 0:
                ad_d.reward(kd, Adaptive.SIG_BEST if ok else 0.0)
                ad_r.reward(kr, Adaptive.SIG_BEST if ok else 0.0)
        ad_d.tick()
        ad_r.tick()
        mentok = 0 if winners else mentok + 1
        if winners:
            winners.sort()
            f_inc, mv = winners[0]
            inc.remove([i for i, _ in mv])
            for i, j in mv:
                inc.place(i, j)
            inc = apply_sla_ordering(M, inc, tol_f=SLA_POLISH_TOL)
            cur_prio = inc.export_prio()
            improved += 1
            vms = {base[i] for i, _ in mv} | {j for _, j in mv}
            for _, mv2 in winners[1:]:
                if not vms & ({base[i] for i, _ in mv2} | {j for _, j in mv2}):
                    pending.append((0.0, mv2, -1, -1))
                    break
    log(f"fase B: {rounds} ronde, {improved} perbaikan, FE terpakai {evaluate.used}, terbaik {f_inc:.4f}")
    return inc, f_inc, cur_prio


# --------------------------------------------------------------------------------------------------
# Menimbang panjang asli task
# --------------------------------------------------------------------------------------------------
def vm_hitung(P, j, tugas, L):
    f = [0.0] * P.pes[j]
    busy = tard = 0.0
    late = 0
    for i in tugas:
        et = L[i] / P.mips[j]
        k = f.index(min(f))
        f[k] += et
        busy += et
        if P.deadline is not None:
            d = f[k] - P.deadline[i]
            if d > 0:
                tard += d
            if d > LATE_TOL:
                late += 1
    return max(f), busy / P.pes[j], busy * P.rate[j], tard, late


class Timbangan:
    def __init__(self, P, assign, prio):
        self.P, self.assign = P, assign
        self.slope = {}
        self.q = 0.001
        self.per_vm = [[] for _ in range(P.m)]
        for i in sorted(range(P.n), key=lambda i: (prio[i], i)):
            self.per_vm[assign[i]].append(i)
        w = P.weights
        self.w = (w["makespan"], w["cost"], w["imbalance"], w.get("sla", 0.0) if P.deadline else 0.0,
                  w.get("lambda", 3.0))
        self.Mn, self.Cn = P.bounds["makespan_norm"], P.bounds["cost_norm"]
        self.D, self.Cmax = P.constraints.get("deadline_s"), P.constraints.get("cost_max")

    def stats(self, L):
        return [vm_hitung(self.P, j, self.per_vm[j], L) for j in range(self.P.m)]

    def F(self, st):
        wM, wC, wI, wS, lam = self.w
        n = self.P.n
        M = max(s[0] for s in st)
        B = [s[1] for s in st]
        cost = sum(s[2] for s in st)
        meanB = sum(B) / len(B)
        di = (max(B) - min(B)) / meanB if meanB > 0 else 0.0
        F = wM * M / self.Mn + wC * cost / self.Cn + wI * di
        F += wS * (sum(s[3] for s in st) / n / self.Mn + sum(s[4] for s in st) / n)
        pen = 0.0
        if self.D:
            pen += max(0.0, M - self.D) / self.D
        if self.Cmax:
            pen += max(0.0, cost - self.Cmax) / self.Cmax
        return F + lam * pen

    def selisih(self, st, L, i, v):
        h = self.assign[i]
        st0 = list(st)
        st0[h] = vm_hitung(self.P, h, self.per_vm[h], L)
        st1 = list(st0)
        st1[h] = vm_hitung(self.P, h, [k for k in self.per_vm[h] if k != i], L)
        st1[v] = vm_hitung(self.P, v, self.per_vm[v] + [i], L)
        return self.F(st1) - self.F(st0)


def bangun_lab(P, L, belum, tahu, margin=MARGIN_TIMBANG, window=(0.2, 0.8)):
    n, m = P.n, P.m
    elig = [P.eligible_vms(i) for i in range(n)]
    S = min((j for j in range(m) if any(P.ram_req[i] <= P.ram[j] for i in belum)),
            key=lambda j: (P.mips[j] * P.pes[j], P.rate[j] / P.mips[j], j))
    free = [[0.0] * P.pes[j] for j in range(m)]
    lab = [0] * n
    for i in sorted(range(n), key=lambda i: -L[i]):
        j = min((j for j in elig[i] if j != S), key=lambda j: min(free[j]) + L[i] / P.mips[j])
        free[j][free[j].index(min(free[j]))] += L[i] / P.mips[j]
        lab[i] = j
    load = [max(f) for f in free]
    urut = sorted((i for i in (tahu or belum) if S in elig[i]), key=lambda i: L[i])
    pool = urut[int(window[0] * len(urut)):int(window[1] * len(urut))]
    beban_S = 0.0
    while pool and beban_S / P.pes[S] < margin * max(load[j] for j in range(m) if j != S):
        hv = max((j for j in range(m) if j != S), key=lambda j: load[j])
        cand = [i for i in pool if lab[i] == hv] or pool
        i = cand[len(cand) // 2]
        pool.remove(i)
        load[lab[i]] -= L[i] / P.mips[lab[i]] / P.pes[lab[i]]
        lab[i] = S
        beban_S += L[i] / P.mips[S]
    load[S] = beban_S / P.pes[S]
    return lab, S, load


def hitung_balik(P, tb, probes, f_lab, f_pr, L, n_pass):
    if not math.isfinite(f_lab):
        return L
    for _ in range(n_pass):
        st = tb.stats(L)
        baru = list(L)
        for (i, v), fo in zip(probes, f_pr):
            if not math.isfinite(fo):
                continue

            def g(x):
                Lx = L[:]
                Lx[i] = x
                return tb.selisih(st, Lx, i, v) - (fo - f_lab)

            lo, hi = 0.2 * P.est_length[i], 6.0 * P.est_length[i]
            x0, x1 = 0.5 * L[i], 1.5 * L[i]
            g0, g1 = g(x0), g(x1)
            if g1 == g0:
                continue
            tb.slope[i] = abs((g1 - g0) / (x1 - x0))
            x = min(max(x1 - g1 * (x1 - x0) / (g1 - g0), lo), hi)
            x = x - g(x) * (x1 - x0) / (g1 - g0)
            baru[i] = min(max(x, lo), hi)
        berubah = max(abs(baru[i] - L[i]) / L[i] for i, _ in probes)
        L = baru
        if berubah < 1e-4:
            break
    return L


def hitung_balik_k(P, tb, probes, f_lab, f_pr, L, n_pass):
    if not KOREKSI_BERSAMA or not math.isfinite(f_lab) or f_lab <= 0:
        return hitung_balik(P, tb, probes, f_lab, f_pr, L, n_pass)
    batas = 0.5 * 10 ** (math.floor(math.log10(f_lab)) - 3) * 1.02

    def sisa(e0):
        L2 = hitung_balik(P, tb, probes, f_lab - e0, f_pr, L, n_pass)
        return tb.F(tb.stats(L2)) - (f_lab - e0), L2

    r0, L0 = sisa(0.0)
    if abs(r0) < 1e-7:
        return L0
    e1 = batas * 0.5 if r0 > 0 else -batas * 0.5
    r1, L1 = sisa(e1)
    best = (abs(r0), L0) if abs(r0) <= abs(r1) else (abs(r1), L1)
    ea, ra, eb, rb = 0.0, r0, e1, r1
    for _ in range(4):
        if rb == ra:
            break
        e = min(max(eb - rb * (eb - ea) / (rb - ra), -batas), batas)
        r, Lx = sisa(e)
        if abs(r) < best[0]:
            best = (abs(r), Lx)
        ea, ra, eb, rb = eb, rb, e, r
        if abs(r) < 2e-6:
            break
    return best[1]


def timbang(problem, evaluate, prio, belum=None, ukur=None, margin=MARGIN_TIMBANG, window=(0.2, 0.8)):
    P, n = problem, problem.n
    L = list(P.est_length)
    ukur = ukur or {}
    for i, x in ukur.items():
        L[i] = x
    belum = set(range(n)) - set(ukur) if belum is None else set(belum)
    tahu = set(ukur)
    labs = []
    while belum and len(labs) < 4:
        lab, S, load = bangun_lab(P, L, belum, tahu, margin, window)
        elig = [set(P.eligible_vms(i)) for i in range(n)]
        probes = []
        for i in sorted(belum):
            if lab[i] == S:
                probes.append((i, min((j for j in elig[i] if j != S),
                                      key=lambda j: load[j] + L[i] / P.mips[j] / P.pes[j])))
            elif S in elig[i]:
                probes.append((i, S))
        if not probes or P.budget - evaluate.used < 2 * (len(probes) + 1):
            break
        sols = [(lab, prio)]
        for i, v in probes:
            a = lab[:]
            a[i] = v
            p = list(prio)
            p[i] = float(25 * n + 5)
            sols.append((a, p))
        f = [r.fitness if r.feasible else INF for r in evaluate(sols)]
        tb = Timbangan(P, lab, prio)
        L_baru = hitung_balik_k(P, tb, probes, f[0], f[1:], L, PUTARAN_HITUNG_BALIK)
        for i, _ in probes:
            belum.discard(i)
        mentok = sum(1 for i, _ in probes if L_baru[i] in (0.2 * P.est_length[i], 6.0 * P.est_length[i]))
        if mentok > 0.3 * len(probes):
            log(f"timbang: tahap {P.vms[S]['type']} GAGAL ({mentok}/{len(probes)} mentok), pakai estimasi")
            continue
        L = L_baru
        tb.q = 10 ** (math.floor(math.log10(f[0])) - 3) if math.isfinite(f[0]) and f[0] > 0 else 0.001
        labs.append((tb, probes, f[0], f[1:]))
        tahu.update(i for i, _ in probes)
    if len(labs) > 1:
        for tb, probes, f0, fp in labs:
            L = hitung_balik_k(P, tb, probes, f0, fp, L, PUTARAN_HITUNG_BALIK)
    log(f"timbang: {len(tahu)} task ditimbang, FE {evaluate.used}")
    if ACC is not None:
        for tb, probes, _, _ in labs:
            ACC.tambah({i: L[i] for i, _ in probes}, tb)
    return {i: L[i] for i in tahu}


def task_terbesar(P):
    total, jumlah, pilih = sum(P.est_length), 0.0, []
    for i in sorted(range(P.n), key=lambda i: -P.est_length[i])[:int(0.45 * P.n)]:
        if jumlah >= 0.97 * total:
            break
        pilih.append(i)
        jumlah += P.est_length[i]
    return pilih


def timbang_bertahap(problem, evaluate, prio, rng, cands, t_sa):
    P = problem
    ukur = timbang(P, evaluate, prio, task_terbesar(P))
    sisa = [i for i in range(P.n) if i not in ukur]
    t0 = time.process_time()
    hasil = []
    for k, f in enumerate(FAKTOR_AWAL if sisa else (1.0,)):
        pakai = dict(ukur)
        for i in sisa:
            pakai[i] = P.est_length[i] * f
        M = Model(P, pakai)
        akhir = t0 + (t_sa - t0) * (k + 1) / len(FAKTOR_AWAL if sisa else (1.0,))
        s_raw = sa_cepat(M, construct(M, rng)[0][2], rng, akhir)
        hasil.append(apply_sla_ordering(M, s_raw, tol_f=SLA_POLISH_TOL))
    res = evaluate([(S.assign, S.export_prio()) for S in hasil])
    fs = [r.fitness if r.feasible and r.fitness is not None else INF for r in res]
    kb = min(range(len(hasil)), key=fs.__getitem__)
    S = hasil[kb]
    cands.append(("SA awal", S.assign))
    PRIO_CAND["SA awal"] = S.export_prio()
    AWAL["assign"], AWAL["rank"] = S.assign[:], S.rank[:]
    log(f"SA awal: faktor terpilih {(FAKTOR_AWAL if sisa else (1.0,))[kb]}, FE {evaluate.used}/{P.budget}, fitness {fs[kb]}")
    if sisa and evaluate.used + len(sisa) + 10 <= (1.0 - PORSI_CADANGAN_B) * P.budget:
        ukur = timbang(P, evaluate, prio, sisa, ukur)
    return ukur


class Gabungan:
    def __init__(self, P):
        self.P, self.sw, self.swx, self.ukur = P, {}, {}, {}

    def tambah(self, baru, tb):
        est = self.P.est_length
        for i, x in baru.items():
            sl = tb.slope.get(i, 0.0)
            if sl <= 0.0:
                continue
            sig = tb.q * math.sqrt(2.0 / 12.0) / sl
            w = 1.0 / (sig * sig)
            if i not in self.sw:
                w0 = 1.0 / (PRIOR_SD * est[i]) ** 2
                self.sw[i], self.swx[i] = w0, w0 * est[i]
            self.sw[i] += w
            self.swx[i] += w * x
            self.ukur[i] = self.swx[i] / self.sw[i]


ACC = None
AWAL = {}
PRIO_CAND = {}


def lab_segar(P, evaluate, prio, k, tugas):
    margin, window = LAB_CFG[k % len(LAB_CFG)]
    timbang(P, evaluate, prio, tugas, None, margin, window)


def bangun_ulang(P, ukur, S):
    M2 = Model(P, ukur)
    M2.rank = S.rank[:]
    M2.prio = [float(x) for x in M2.rank]
    return M2, State(M2, S.assign)


def tugas_lab(P):
    besar = task_terbesar(P)
    if sum(P.est_length[i] for i in besar) >= 0.97 * sum(P.est_length) and len(besar) < P.n:
        return besar
    return list(range(P.n))


# --------------------------------------------------------------------------------------------------
# Alur utama
# --------------------------------------------------------------------------------------------------
def solve(problem, evaluate, rng):
    cpu0 = time.process_time()
    cpu_lim = problem.cpu_limit_s * TIME_SCALE
    t_safe = cpu0 + 0.85 * cpu_lim
    wall_end = time.time() + 0.85 * problem.time_limit_s * TIME_SCALE
    global ACC
    P = problem
    ACC = Gabungan(P)
    PRIO_CAND.clear()
    AWAL.clear()
    ketat = P.budget <= 6 * P.n

    # 1) Heuristik awal
    M = Model(P)
    prio_edd = list(M.prio)
    cands = [(name, s.assign) for _, name, s in construct(M, rng)]
    evaluate([(a, prio_edd) for _, a in cands])

    # 2) Timbang pertama
    if ketat:
        ukur = timbang_bertahap(P, evaluate, M.prio, rng, cands, cpu0 + PORSI_SA_AWAL * cpu_lim)
    else:
        ukur = timbang(P, evaluate, M.prio)
    ukur = ACC.ukur

    # 3) SA pertama + Moore-Hodgson SLA polish di surrogate (0 FE)
    M = Model(P, ukur)
    for _, name, s in construct(M, rng):
        s_mh = apply_sla_ordering(M, s, tol_f=SLA_POLISH_TOL)
        cands.append((name + "*MH", s_mh.assign))
        PRIO_CAND[name + "*MH"] = s_mh.export_prio()

    if AWAL:
        M.rank = list(AWAL["rank"])
        M.prio = [float(x) for x in M.rank]
        awal = State(M, AWAL["assign"])
    else:
        awal = construct(M, rng)[0][2]
    S, ad_d, ad_r = phase_a(M, awal, rng, time.process_time() + PORSI_ALNS * cpu_lim)
    S_alns_mh = apply_sla_ordering(M, S, tol_f=SLA_POLISH_TOL)
    cands.append(("ALNS-MH", S_alns_mh.assign))
    PRIO_CAND["ALNS-MH"] = S_alns_mh.export_prio()

    S = sa_cepat(M, S, rng, cpu0 + PORSI_SA1 * cpu_lim)
    S_sa1_mh = apply_sla_ordering(M, S, tol_f=SLA_POLISH_TOL)
    cands.append(("SA1-MH", S_sa1_mh.assign))
    PRIO_CAND["SA1-MH"] = S_sa1_mh.export_prio()
    try:
        r = evaluate([(S_sa1_mh.assign, PRIO_CAND["SA1-MH"])])[0]
        if r.fitness is not None:
            log(f"SA1: surrogate {S_sa1_mh.f:.4f} vs evaluator {r.fitness:.4f}")

        # 4) Multi-Lab Dithered Identification + Checkpoint E
        tugas = tugas_lab(P)
        cpu_lab, n_lab_cpu = 0.0, 0
        lindung = [m for m in CHECKPOINT_E if m * P.budget > evaluate.used]
        irisan = [0.45, 0.55, 0.62]
        k, kotor, ke = 1, False, 0
        while k < K_LAB_MAKS:
            room = int((1.0 - PORSI_CADANGAN_B) * P.budget) - evaluate.used - 6
            if room < len(tugas) + 8:
                break
            if n_lab_cpu and cpu_lab + cpu_lab / n_lab_cpu > LAB_CPU_MAKS * cpu_lim:
                break
            if lindung and evaluate.used + len(tugas) + 6 > lindung[0] * P.budget:
                lindung.pop(0)
                if kotor:
                    M, S = bangun_ulang(P, ukur, S)
                    akhir = max(cpu0 + irisan[min(ke, 2)] * cpu_lim, time.process_time() + 0.03 * cpu_lim)
                    S = sa_cepat(M, S, rng, akhir, t0_frac=0.0004)
                    S_cp = apply_sla_ordering(M, S, tol_f=SLA_POLISH_TOL)
                    PRIO_CAND[f"SA-tengah{ke}"] = S_cp.export_prio()
                    evaluate([(S_cp.assign, PRIO_CAND[f"SA-tengah{ke}"])])
                    cands.append((f"SA-tengah{ke}", S_cp.assign))
                    log(f"checkpoint: {k} lab dirata-rata, FE {evaluate.used}, surrogate {S_cp.f:.4f}")
                    kotor, ke = False, ke + 1
                continue
            t_lab = time.process_time()
            lab_segar(P, evaluate, prio_edd, k, tugas)
            cpu_lab += time.process_time() - t_lab
            n_lab_cpu += 1
            k += 1
            kotor = True
        if kotor:
            M, S = bangun_ulang(P, ukur, S)
            log(f"{k} lab dirata-rata, FE {evaluate.used}, surrogate jadwal terakhir -> {S.f:.4f}")
    except BudgetExhausted:
        pass

    # 5) SA kedua + dual SLA ordering candidate (strict vs K-tuned)
    akhir = min(0.80 * cpu_lim + cpu0, max(cpu0 + PORSI_SA_CEPAT * cpu_lim, time.process_time() + 0.08 * cpu_lim))
    S = sa_cepat(M, S, rng, akhir, t0_frac=0.0004)
    cands.append(("SA2-Raw", S.assign))
    PRIO_CAND["SA2-Raw"] = S.export_prio()

    S_strict = apply_sla_ordering(M, S, tol_f=0.0, tail_w=0.6)
    cands.append(("SA2-MH-Strict", S_strict.assign))
    PRIO_CAND["SA2-MH-Strict"] = S_strict.export_prio()

    S_ktuned = apply_sla_ordering(M, S, tol_f=SLA_POLISH_TOL, tail_w=0.45)
    cands.append(("SA2-MH-K", S_ktuned.assign))
    PRIO_CAND["SA2-MH-K"] = S_ktuned.export_prio()

    # 6) Evaluasi semua kandidat dalam 1 batch
    res = evaluate([(a, PRIO_CAND.get(nm, prio_edd)) for nm, a in cands])
    f_best, kb = min((r.fitness if r.feasible else INF, k) for k, r in enumerate(res))
    log(f"titik awal fase B = {cands[kb][0]} ({f_best:.4f})")
    M.prio = list(PRIO_CAND.get(cands[kb][0], prio_edd))
    M.rank = [int(x) for x in M.prio]

    # 7) Fase B: perbaikan di atas evaluator dengan sisa FE
    best = State(M, cands[kb][1])
    final_prio = list(M.prio)
    try:
        best, f_best, final_prio = phase_b(M, best, f_best, evaluate, rng, ad_d, ad_r, t_safe, wall_end)
    except BudgetExhausted:
        final_prio = best.export_prio()

    # 8) Validated SLA Sweep (HANYA terima jika fitness evaluator riil membaik atau setara)
    if evaluate.remaining >= 3 and M.wS > 0:
        sweep_cands = []
        seen_p = {tuple(final_prio)}
        for tol, tw in ((0.0, 0.5), (0.004, 0.35), (0.009, 0.15)):
            pol = apply_sla_ordering(M, best, tol_f=tol, tail_w=tw)
            pp = pol.export_prio()
            if tuple(pp) not in seen_p:
                seen_p.add(tuple(pp))
                sweep_cands.append((pol.late, pp))
        sweep_cands = sweep_cands[:min(len(sweep_cands), evaluate.remaining)]
        if sweep_cands:
            res_sw = evaluate([(best.assign, pp) for _, pp in sweep_cands])
            for (pred_late, pp), r in zip(sweep_cands, res_sw):
                if r.feasible and r.fitness is not None and r.fitness < f_best - 1e-6:
                    f_best = r.fitness
                    final_prio = pp
                    log(f"SLA sweep diterima (late={pred_late}) -> {f_best:.4f}")

    log(f"selesai: CPU {time.process_time() - cpu0:.1f}s, FE {evaluate.used}/{P.budget}")
    return best.assign, final_prio


if __name__ == "__main__":
    run(solve)
