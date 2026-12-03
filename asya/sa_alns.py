"""SA-ALNS — Surrogate-Assisted Adaptive Large Neighborhood Search (Asya, kelompok C-5).

Alur (hybrid heuristik + metaheuristik + surrogate):
  1. Konstruksi heuristik (0 FE): greedy-EDD, greedy-LPT, EDD-MCT, Max-Min.
  2. Fase A — ALNS di surrogate ROBUST (0 FE), dijalankan untuk beberapa tingkat robustness z.
     Durasi aktual = estimasi x galat (±40%), jadi finish time & beban VM diberi margin z*sigma.
     Destroy -> repair, penerimaan Simulated Annealing, bobot operator adaptif (Ropke & Pisinger 2006).
     Surrogate dihitung INKREMENTAL (hanya VM yang berubah), jadi ribuan iterasi muat dalam CPU limit.
  3. Kalibrasi (±7 FE, satu batch): semua kandidat dievaluasi resmi. Yang terbaik secara AKTUAL menjadi
     titik awal, dan z-nya dipakai sebagai surrogate di fase B. Schedule bagus sudah tercatat jauh
     sebelum 10% budget terpakai (komponen Efficiency).
  4. Fase B — ALNS di atas evaluator: tetangga destroy kecil (1-3 task) + repair, diurutkan surrogate,
     hanya top-k per batch yang memakai FE. Incumbent hanya berganti bila fitness AKTUAL membaik.
     Ada repair acak (tanpa surrogate) karena sebagian perbaikan hanya terlihat di data aktual.

Setiap metrik fitness punya operator destroy sendiri:
  makespan -> critical_vm, SLA -> late_tasks, cost -> expensive, load balance -> busiest_vm.
Urutan dalam VM selalu EDD (prio = peringkat deadline). RAM: hanya VM dari eligible_vms() yang dipakai.
"""
import bisect
import math
import sys
import time

from soka_sdk import BudgetExhausted, run

LATE_TOL = 0.05
INF = float("inf")


def log(*a):
    print("[sa-alns]", *a, file=sys.stderr)


# --------------------------------------------------------------------------------------------------
# Model surrogate inkremental
# --------------------------------------------------------------------------------------------------
class Model:
    """Surrogate ROBUST: durasi aktual = estimasi x galat (simpangan log ±CV). Finish time dan beban VM
    diberi margin z*sigma, sigma = akar jumlah varians task di antrean yang sama. z = 0 -> surrogate resmi."""

    def __init__(self, P, z=1.0, cv=0.4):
        self.P = P
        self.n, self.m = P.n, P.m
        self.pes, self.rate = P.pes, P.rate
        self.dl = list(P.deadline) if P.deadline else [INF] * P.n
        self.z, self.cv = z, cv
        # et[j][i] = estimasi waktu eksekusi task i di VM j; vr[j][i] = varians-nya (dibagi per kecepatan VM)
        by_mips, by_var = {}, {}
        for mp in set(P.mips):
            by_mips[mp] = [L / mp for L in P.est_length]
            by_var[mp] = [(cv * L / mp) ** 2 for L in P.est_length]
        self.et = [by_mips[P.mips[j]] for j in range(self.m)]
        self.vr = [by_var[P.mips[j]] for j in range(self.m)]
        self.elig = [P.eligible_vms(i) for i in range(self.n)]
        # urutan dalam VM: EDD, seri dipecah dengan indeks (sama dengan surrogate resmi)
        order = sorted(range(self.n), key=lambda i: (self.dl[i], i))
        self.rank = [0] * self.n
        for r, i in enumerate(order):
            self.rank[i] = r
        self.prio = [float(self.rank[i]) for i in range(self.n)]
        w = P.weights
        self.wM, self.wC, self.wI = w["makespan"], w["cost"], w["imbalance"]
        self.wR, self.wS, self.lam = w.get("response", 0.0), w.get("sla", 0.0), w.get("lambda", 3.0)
        if P.deadline is None:
            self.wS = 0.0
        self.Mn, self.Cn = P.bounds["makespan_norm"], P.bounds["cost_norm"]
        self.capD = P.constraints.get("deadline_s")
        self.capC = P.constraints.get("cost_max")

    @staticmethod
    def prio_of(P):
        dl = list(P.deadline) if P.deadline else [INF] * P.n
        order = sorted(range(P.n), key=lambda i: (dl[i], i))
        pr = [0.0] * P.n
        for r, i in enumerate(order):
            pr[i] = float(r)
        return pr

    def vm_stats(self, j, lst):
        """(finish max robust, busy, tardiness robust, #late robust, sum finish, sigma beban) untuk VM j."""
        e, v, dl, z = self.et[j], self.vr[j], self.dl, self.z
        sqrt = math.sqrt
        tard = 0.0
        late = 0
        sf = 0.0
        mf = 0.0
        p = self.pes[j]
        if p == 1:
            t = var = 0.0
            for i in lst:
                t += e[i]
                var += v[i]
                tr = t + z * sqrt(var)
                x = tr - dl[i]
                if x > 0.0:
                    tard += x
                    if x > LATE_TOL:
                        late += 1
                sf += t
            if lst:
                mf = t + z * sqrt(var)
            return (mf, t, tard, late, sf, sqrt(var))
        free = [0.0] * p
        fv = [0.0] * p
        busy = vsum = 0.0
        for i in lst:
            k = free.index(min(free))
            free[k] += e[i]
            fv[k] += v[i]
            t = free[k]
            busy += e[i]
            vsum += v[i]
            tr = t + z * sqrt(fv[k])
            if tr > mf:
                mf = tr
            x = tr - dl[i]
            if x > 0.0:
                tard += x
                if x > LATE_TOL:
                    late += 1
            sf += t
        return (mf, busy, tard, late, sf, sqrt(vsum))

    def finish_times(self, j, lst):
        e, p = self.et[j], self.pes[j]
        free = [0.0] * p
        out = []
        for i in lst:
            k = free.index(min(free))
            free[k] += e[i]
            out.append(free[k])
        return out


class State:
    """Schedule + agregat per VM agar fitness bisa dihitung ulang dalam O(1) per VM yang berubah."""

    __slots__ = ("M", "assign", "vt", "st", "C", "Bsum", "tard", "late", "sf",
                 "mf1", "mfj", "mf2", "bx1", "bxj", "bx2", "bn1", "bnj", "bn2", "f")

    def __init__(self, M, assign=None):
        self.M = M
        if assign is None:
            return
        self.assign = list(assign)
        self.vt = [[] for _ in range(M.m)]
        for i in sorted(range(M.n), key=M.rank.__getitem__):
            if assign[i] >= 0:
                self.vt[assign[i]].append(i)
        self.st = [M.vm_stats(j, self.vt[j]) for j in range(M.m)]
        self.refresh()

    def copy(self):
        s = State(self.M)
        s.assign = self.assign[:]
        s.vt = [l[:] for l in self.vt]
        s.st = self.st[:]
        for k in ("C", "Bsum", "tard", "late", "sf", "mf1", "mfj", "mf2",
                  "bx1", "bxj", "bx2", "bn1", "bnj", "bn2", "f"):
            setattr(s, k, getattr(self, k))
        return s

    def refresh(self):
        M = self.M
        C = Bs = td = sf = 0.0
        lt = 0
        mf1 = mf2 = -1.0
        mfj = -1
        bx1 = bx2 = -1.0
        bxj = -1
        bn1 = bn2 = INF
        bnj = -1
        z = M.z
        for j, (mf, busy, t, l, s, sd) in enumerate(self.st):
            C += busy * M.rate[j]
            p = M.pes[j]
            Bs += busy / p
            Bh = (busy + z * sd) / p
            Bl = (busy - z * sd) / p
            td += t
            lt += l
            sf += s
            if mf > mf1:
                mf2, mf1, mfj = mf1, mf, j
            elif mf > mf2:
                mf2 = mf
            if Bh > bx1:
                bx2, bx1, bxj = bx1, Bh, j
            elif Bh > bx2:
                bx2 = Bh
            if Bl < bn1:
                bn2, bn1, bnj = bn1, Bl, j
            elif Bl < bn2:
                bn2 = Bl
        self.C, self.Bsum, self.tard, self.late, self.sf = C, Bs, td, lt, sf
        self.mf1, self.mfj, self.mf2 = mf1, mfj, mf2
        self.bx1, self.bxj, self.bx2 = bx1, bxj, bx2
        self.bn1, self.bnj, self.bn2 = bn1, bnj, bn2
        self.f = self.fit_with(-1, None)

    def fit_with(self, j, s):
        """Fitness surrogate bila statistik VM j diganti s (j = -1: tanpa perubahan)."""
        M = self.M
        if j < 0:
            mfmax, C, Bs, td, lt, sf = self.mf1, self.C, self.Bsum, self.tard, self.late, self.sf
            Bmax, Bmin = self.bx1, self.bn1
        else:
            o = self.st[j]
            p, r = M.pes[j], M.rate[j]
            mfmax = self.mf2 if j == self.mfj else self.mf1
            if s[0] > mfmax:
                mfmax = s[0]
            Bh = (s[1] + M.z * s[5]) / p
            Bl = (s[1] - M.z * s[5]) / p
            Bmax = self.bx2 if j == self.bxj else self.bx1
            if Bh > Bmax:
                Bmax = Bh
            Bmin = self.bn2 if j == self.bnj else self.bn1
            if Bl < Bmin:
                Bmin = Bl
            C = self.C + (s[1] - o[1]) * r
            Bs = self.Bsum + (s[1] - o[1]) / p
            td = self.tard + s[2] - o[2]
            lt = self.late + s[3] - o[3]
            sf = self.sf + s[4] - o[4]
        n, Mn = M.n, M.Mn
        meanB = Bs / M.m
        di = max(0.0, Bmax - Bmin) / meanB if meanB > 0 else 0.0
        F = M.wM * mfmax / Mn + M.wC * C / M.Cn + M.wI * di + M.wR * (sf / n) / Mn
        F += M.wS * (td / n / Mn + lt / n)
        pen = 0.0
        if M.capD:
            pen += max(0.0, mfmax - M.capD) / M.capD
        if M.capC:
            pen += max(0.0, C - M.capC) / M.capC
        return F + M.lam * pen

    # --- operasi dasar ---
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
        """Sisipkan task i langsung ke VM j (posisi mengikuti urutan EDD)."""
        bisect.insort(self.vt[j], i, key=self.M.rank.__getitem__)
        self.assign[i] = j
        self.st[j] = self.M.vm_stats(j, self.vt[j])
        self.refresh()

    def insert_best(self, i, rng=None, noise=0.0):
        """Sisipkan task i ke VM eligible yang membuat fitness surrogate paling kecil."""
        M = self.M
        rk = M.rank
        best_j, best_f, best_s = -1, INF, None
        for j in M.elig[i]:
            lst = self.vt[j]
            pos = bisect.bisect_left(lst, rk[i], key=rk.__getitem__)
            s = M.vm_stats(j, lst[:pos] + [i] + lst[pos:])
            f = self.fit_with(j, s)
            if noise:
                f *= 1.0 + noise * (rng.random() - 0.5)
            if f < best_f:
                best_j, best_f, best_s = j, f, s
        bisect.insort(self.vt[best_j], i, key=rk.__getitem__)
        self.assign[i] = best_j
        self.st[best_j] = best_s
        self.refresh()


# --------------------------------------------------------------------------------------------------
# Operator destroy (memilih task yang dicabut)
# --------------------------------------------------------------------------------------------------
def d_random(S, q, rng):
    return rng.sample(range(S.M.n), q)


def d_critical_vm(S, q, rng):
    """Makespan: cabut task dari VM-VM yang selesai paling akhir."""
    vms = sorted(range(S.M.m), key=lambda j: -S.st[j][0])
    out = []
    for j in vms:
        lst = S.vt[j]
        if not lst:
            continue
        take = min(len(lst), max(1, q - len(out)), rng.randint(1, max(1, len(lst) // 2)))
        out.extend(rng.sample(lst, take))
        if len(out) >= q:
            break
    return out[:q]


def d_late_tasks(S, q, rng):
    """SLA: cabut task dengan keterlambatan (surrogate) terbesar."""
    M = S.M
    tard = []
    for j in range(M.m):
        lst = S.vt[j]
        for i, f in zip(lst, M.finish_times(j, lst)):
            x = f - M.dl[i]
            if x > 0:
                tard.append((x * (0.5 + rng.random()), i))
    if not tard:
        return d_critical_vm(S, q, rng)
    tard.sort(reverse=True)
    out = [i for _, i in tard[:q]]
    if len(out) < q:
        rest = [i for i in range(M.n) if i not in set(out)]
        out += rng.sample(rest, q - len(out))
    return out


def d_expensive(S, q, rng):
    """Cost: cabut task dengan biaya eksekusi (et x tarif) terbesar."""
    M = S.M
    sc = [(M.et[S.assign[i]][i] * M.rate[S.assign[i]] * (0.5 + rng.random()), i) for i in range(M.n)]
    sc.sort(reverse=True)
    return [i for _, i in sc[:q]]


def d_busiest_vm(S, q, rng):
    """Load balance: cabut task dari VM dengan beban per core tertinggi."""
    M = S.M
    vms = sorted(range(M.m), key=lambda j: -S.st[j][1] / M.pes[j])
    out = []
    for j in vms[:3]:
        lst = S.vt[j]
        if lst:
            out.extend(rng.sample(lst, min(len(lst), max(1, (q - len(out) + 1) // 2))))
        if len(out) >= q:
            break
    if len(out) < q:
        pool = [i for i in range(M.n) if S.assign[i] >= 0 and i not in set(out)]
        out += rng.sample(pool, q - len(out))
    return out[:q]


def d_related(S, q, rng):
    """Shaw removal: task yang mirip (deadline & panjang) dengan task acak, agar bisa ditukar posisinya."""
    M = S.M
    seed = rng.randrange(M.n)
    L, dl = M.P.est_length, M.dl
    Ls = L[seed]
    ds = dl[seed] if dl[seed] < INF else 0.0
    span = (max(dl) - min(dl)) if dl[0] < INF else 1.0
    span = span or 1.0
    sc = sorted(range(M.n), key=lambda i: abs(math.log((L[i] + 1) / (Ls + 1)))
                + (abs((dl[i] if dl[i] < INF else 0.0) - ds) / span) + 0.3 * rng.random())
    return sc[:q]


DESTROY = [d_random, d_critical_vm, d_late_tasks, d_expensive, d_busiest_vm, d_related]


# --------------------------------------------------------------------------------------------------
# Operator repair (urutan penyisipan greedy)
# --------------------------------------------------------------------------------------------------
def r_edd(S, tasks, rng):
    for i in sorted(tasks, key=S.M.rank.__getitem__):
        S.insert_best(i)


def r_largest(S, tasks, rng):
    L = S.M.P.est_length
    for i in sorted(tasks, key=lambda i: -L[i]):
        S.insert_best(i)


def r_random_noise(S, tasks, rng):
    tasks = list(tasks)
    rng.shuffle(tasks)
    for i in tasks:
        S.insert_best(i, rng, 0.02)


def r_random_vm(S, tasks, rng):
    """Eksplorasi murni (tanpa surrogate): task ke VM eligible acak. Hanya dipakai di fase B, karena
    perbaikan yang terlihat di data AKTUAL kadang justru dianggap buruk oleh surrogate."""
    for i in tasks:
        S.place(i, rng.choice(S.M.elig[i]))


REPAIR = [r_edd, r_largest, r_random_noise]
REPAIR_B = REPAIR + [r_random_vm]


class Adaptive:
    """Pemilihan operator roulette-wheel dengan bobot yang diperbarui per segmen (ALNS)."""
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
# Konstruksi awal (0 FE)
# --------------------------------------------------------------------------------------------------
def construct(M, rng):
    cands = []
    empty = State(M, [-1] * M.n)
    for name, rep in (("greedy-EDD", r_edd), ("greedy-LPT", r_largest)):
        s = empty.copy()
        rep(s, range(M.n), rng)
        cands.append((s.f, name, s))
    # EDD-MCT klasik (minimum completion time per estimasi)
    free = [[0.0] * M.pes[j] for j in range(M.m)]
    a = [0] * M.n
    for i in sorted(range(M.n), key=M.rank.__getitem__):
        bj, bt = None, INF
        for j in M.elig[i]:
            t = min(free[j]) + M.et[j][i]
            if t < bt:
                bj, bt = j, t
        k = free[bj].index(min(free[bj]))
        free[bj][k] = bt
        a[i] = bj
    s = State(M, a)
    cands.append((s.f, "EDD-MCT", s))
    # Max-Min klasik: task terbesar dulu ke VM dengan completion time terkecil (heuristik anchor 50)
    free = [[0.0] * M.pes[j] for j in range(M.m)]
    a = [0] * M.n
    for i in sorted(range(M.n), key=lambda i: -M.P.est_length[i]):
        bj, bt = None, INF
        for j in M.elig[i]:
            t = min(free[j]) + M.et[j][i]
            if t < bt:
                bj, bt = j, t
        k = free[bj].index(min(free[bj]))
        free[bj][k] = bt
        a[i] = bj
    s = State(M, a)
    cands.append((s.f, "Max-Min", s))
    cands.sort(key=lambda c: c[0])
    return cands


# --------------------------------------------------------------------------------------------------
# Satu langkah destroy-repair
# --------------------------------------------------------------------------------------------------
def destroy_repair(S, q, rng, ad_d, ad_r):
    kd, kr = ad_d.pick(rng), ad_r.pick(rng)
    T = S.copy()
    tasks = list(dict.fromkeys(DESTROY[kd](T, q, rng)))
    T.remove(tasks)
    REPAIR[kr](T, tasks, rng)
    return T, kd, kr


def phase_a(M, S, rng, t_end):
    """ALNS di surrogate saja dengan penerimaan Simulated Annealing (0 FE)."""
    ad_d, ad_r = Adaptive(len(DESTROY)), Adaptive(len(REPAIR))
    cur, best = S, S.copy()
    qmin, qmax = max(2, M.n // 100), max(4, min(40, M.n // 12))
    t0 = time.process_time()
    T0 = 0.004 * cur.f  # solusi 0,4% lebih buruk diterima dengan peluang ±37% di awal
    it = 0
    while True:
        now = time.process_time()
        if now >= t_end:
            break
        frac = (now - t0) / max(1e-9, t_end - t0)
        temp = T0 * (0.002 ** frac)  # pendinginan geometris berbasis waktu
        q = rng.randint(qmin, qmax)
        T, kd, kr = destroy_repair(cur, q, rng, ad_d, ad_r)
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
    log(f"fase A: {it} iterasi, surrogate {S.f:.4f} -> {best.f:.4f}; "
        f"bobot destroy {[round(w, 2) for w in ad_d.w]} repair {[round(w, 2) for w in ad_r.w]}")
    return best, ad_d, ad_r


def phase_b(M, inc, f_inc, evaluate, rng, ad_d, ad_r, t_end, wall_end):
    """ALNS di atas evaluator. Tetangga = destroy kecil (1-3 task) + repair, dihitung di tempat lalu
    dibatalkan (tanpa menyalin state) agar murah. Kandidat diurutkan dengan surrogate; hanya top-k
    yang dikirim ke evaluator dalam satu batch. Incumbent hanya berganti bila fitness AKTUAL membaik."""
    ad_r2 = Adaptive(len(REPAIR_B))
    ad_r2.w = ad_r.w[:] + [max(ad_r.w)]  # repair acak mulai dengan bobot setara operator terbaik
    ad_r = ad_r2
    k_batch = 8 if evaluate.remaining < 4000 else 16
    # FE langka (tier tight, <= 6 FE per task) -> saring lebih ketat: 2 kandidat surrogate per FE
    pool_per_fe = 2 if evaluate.remaining <= 6 * M.n else 1
    rounds = improved = 0
    pending = []  # kandidat gabungan (dua perbaikan pada VM berbeda) untuk dicoba di batch berikutnya
    while evaluate.remaining > 0:
        now = time.process_time()
        if now >= t_end or time.time() >= wall_end:
            break
        k = min(evaluate.remaining, k_batch)
        per_round = (t_end - now) / max(1.0, evaluate.remaining / k)
        stop = now + per_round
        base = inc.assign
        pool, seen = [], set()
        while True:
            q = 1 if rng.random() < 0.6 else rng.randint(2, 3)
            kd, kr = ad_d.pick(rng), ad_r.pick(rng)
            tasks = list(dict.fromkeys(DESTROY[kd](inc, q, rng)))
            old = [base[i] for i in tasks]
            inc.remove(tasks)
            REPAIR_B[kr](inc, tasks, rng)
            new = [inc.assign[i] for i in tasks]
            f_sur = inc.f
            inc.remove(tasks)  # batalkan: kembalikan ke VM semula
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
        top = pending + pool[:k - len(pending)]
        pending = []
        sols = []
        for _, mv, _, _ in top:
            a = base[:]
            for i, j in mv:
                a[i] = j
            sols.append((a, M.prio))
        res = evaluate(sols)
        rounds += 1
        winners = []
        for (fs, mv, kd, kr), r in zip(top, res):
            ok = r.feasible and r.fitness is not None and r.fitness < f_inc
            if ok:
                winners.append((r.fitness, mv))
            if kd >= 0:
                ad_d.reward(kd, Adaptive.SIG_BEST if ok else 0.0)
                ad_r.reward(kr, Adaptive.SIG_BEST if ok else 0.0)
        ad_d.tick()
        ad_r.tick()
        if winners:
            winners.sort()
            f_new, mv = winners[0]
            moved = [i for i, _ in mv]
            inc.remove(moved)
            for i, j in mv:
                inc.place(i, j)
            f_inc = f_new
            improved += 1
            # perbaikan kedua yang menyentuh VM lain -> coba gabungkan di batch berikutnya
            vms = {base[i] for i, _ in mv} | {j for _, j in mv}
            for _, mv2 in winners[1:]:
                vms2 = {base[i] for i, _ in mv2} | {j for _, j in mv2}
                if not (vms & vms2):
                    pending.append((0.0, mv2, -1, -1))
                    break
    log(f"fase B: {rounds} ronde, {improved} perbaikan, FE terpakai {evaluate.used}, "
        f"fitness aktual terbaik {f_inc:.4f}")
    return inc, f_inc


def solve(problem, evaluate, rng):
    cpu0 = time.process_time()
    wall0 = time.time()
    cpu_lim = problem.cpu_limit_s
    t_safe = cpu0 + 0.85 * cpu_lim
    wall_end = wall0 + 0.85 * problem.time_limit_s

    # 1) Kandidat awal: heuristik konstruksi + ALNS surrogate dengan beberapa tingkat robustness z.
    Z = (0.0, 1.0, 2.0, 3.0)
    t_phase_a = 0.40 * cpu_lim
    cands = []  # (label, z, assign, surrogate, adaptive)
    for f, name, st in construct(Model(problem, z=0.0), rng):
        cands.append((name, None, st.assign, f, None))
    for z in Z:
        M = Model(problem, z=z)
        S0 = construct(M, rng)[0][2]
        S, ad_d, ad_r = phase_a(M, S0, rng, time.process_time() + t_phase_a / len(Z))
        cands.append((f"ALNS z={z:g}", z, S.assign, S.f, (ad_d, ad_r)))

    # 2) Kalibrasi dengan evaluator: semua kandidat dievaluasi resmi dalam SATU batch (±6 FE).
    prio = Model.prio_of(problem)
    res = evaluate([(c[2], prio) for c in cands])
    scored = sorted(zip((r.fitness if r.feasible else INF for r in res), range(len(cands))))
    for fa, k in scored:
        log(f"  kandidat {cands[k][0]:<12} surrogate {cands[k][3]:.4f} -> aktual {fa:.4f}")
    f_best, kbest = scored[0]
    alns = [(fa, k) for fa, k in scored if cands[k][1] is not None]
    z_star = cands[alns[0][1]][1]
    ad_d, ad_r = cands[alns[0][1]][4]
    log(f"z terpilih = {z_star:g}; titik awal fase B = {cands[kbest][0]} ({f_best:.4f})")

    # 3) Fase B: ALNS di atas evaluator memakai surrogate ter-kalibrasi (z*) sebagai penyaring.
    M = Model(problem, z=z_star)
    best = State(M, cands[kbest][2])
    try:
        best, f_best = phase_b(M, best, f_best, evaluate, rng, ad_d, ad_r, t_safe, wall_end)
    except BudgetExhausted:
        pass
    log(f"selesai: CPU {time.process_time() - cpu0:.1f}s, FE {evaluate.used}/{problem.budget}")
    return best.assign, M.prio


if __name__ == "__main__":
    run(solve)
