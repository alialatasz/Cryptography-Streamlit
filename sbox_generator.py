"""
Genetic Algorithm untuk konstruksi S-Box 8-bit.
Mengoptimalkan nonlinearity, differential uniformity, dan SAC.
Dioptimasi dengan NumPy batch operations, delta-WHT refinement, dan caching.
"""

import random
import time
import numpy as np


# ==============================================================================
# Precomputed Hadamard & Pair Tables untuk Evaluasi Cepat
# ==============================================================================

def _build_hadamard_256():
    """Bangun matriks Walsh-Hadamard 256x256 secara rekursif."""
    h = np.array([[1, 1], [1, -1]], dtype=np.float32)
    for _ in range(7):
        h = np.kron(h, np.array([[1, 1], [1, -1]], dtype=np.float32))
    return h


_H256 = _build_hadamard_256()
_H256_NO0 = np.ascontiguousarray(_H256[:, 1:])       # (256, 255) float32
_H256_I16 = _H256.astype(np.int16)                  # (256, 256) int16
_H256_NO0_I16 = np.ascontiguousarray(_H256_NO0.astype(np.int16))

# Clark-inspired smooth Walsh peak cost lookup table untuk local swap refinement
_COST_LUT = np.array([float(max(0, w - 24)) ** 6 for w in range(257)], dtype=np.float64)

# Tabel pasangan unik {x, x ^ dx} (128 pasang per dx) untuk half-DDT
_PAIR_A = np.zeros((255, 128), dtype=np.intp)
_PAIR_B = np.zeros((255, 128), dtype=np.intp)
for _dx in range(1, 256):
    _xs = [x for x in range(256) if x < (x ^ _dx)]
    _PAIR_A[_dx - 1] = _xs
    _PAIR_B[_dx - 1] = [x ^ _dx for x in _xs]

_ROW_OFF_43 = (np.arange(43, dtype=np.int32) << 8)[:, None]

# Tabel pasangan unik {x, x ^ (1 << i)} untuk SAC (8 x 128)
_SAC_A = np.zeros((8, 128), dtype=np.intp)
_SAC_B = np.zeros((8, 128), dtype=np.intp)
for _bit in range(8):
    _mask = 1 << _bit
    _xs = [x for x in range(256) if x < (x ^ _mask)]
    _SAC_A[_bit] = _xs
    _SAC_B[_bit] = [x ^ _mask for x in _xs]

_BYTE_BITS = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder='little'
).astype(np.int16)


def _fast_nonlinearity(sbox_arr):
    """Hitung minimum nonlinearity dari semua 255 component function via LAT/WHT."""
    arr = np.asarray(sbox_arr, dtype=np.intp)
    wht = _H256 @ _H256_NO0[arr]  # (256, 255)
    max_abs = int(np.rint(max(float(wht.max()), float(-wht.min()))))
    return 128 - (max_abs // 2)


def _fast_du(sbox_arr):
    """Hitung differential uniformity menggunakan simetri half-DDT bertahap (L2-friendly)."""
    arr = np.asarray(sbox_arr, dtype=np.int32)
    diffs = arr[_PAIR_A] ^ arr[_PAIR_B]  # (255, 128)
    mx = 0
    for r in range(0, 255, 43):
        sub = diffs[r:r + 43]
        counts = np.bincount(
            (sub + _ROW_OFF_43[:len(sub)]).ravel(),
            minlength=len(sub) * 256,
        )
        m = int(counts.max())
        if m > mx:
            mx = m
    return 2 * mx


def _fast_sac_deviation(sbox_arr):
    """Hitung deviasi maksimum SAC dari 0.5."""
    arr = np.asarray(sbox_arr, dtype=np.uint8)
    sac_diffs = arr[_SAC_A] ^ arr[_SAC_B]  # (8, 128)
    sac_probs = _BYTE_BITS[sac_diffs].sum(axis=1) / 128.0
    return float(np.max(np.abs(sac_probs - 0.5)))


class GeneticSBoxGenerator:
    """Generator S-Box menggunakan Genetic Algorithm (Memetic GA).

    Chromosome: Permutasi 0-255 (bijective S-Box)
    """

    def __init__(self, population_size=200, generations=1000,
                 crossover_rate=0.8, mutation_rate=0.3,
                 tournament_size=5, elitism_ratio=0.1,
                 w1=1.0, w2=0.5, w3=0.3, seed=None):
        if population_size < 1:
            raise ValueError("population_size harus >= 1")
        if generations < 1:
            raise ValueError("generations harus >= 1")
        if not 0.0 <= crossover_rate <= 1.0:
            raise ValueError("crossover_rate harus berada di [0.0, 1.0]")
        if not 0.0 <= mutation_rate <= 1.0:
            raise ValueError("mutation_rate harus berada di [0.0, 1.0]")
        if not 0.0 <= elitism_ratio <= 1.0:
            raise ValueError("elitism_ratio harus berada di [0.0, 1.0]")
        if tournament_size < 1:
            raise ValueError("tournament_size harus >= 1")

        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elitism_count = min(population_size, max(1, int(population_size * elitism_ratio)))
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.seed = seed
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

    def _initialize_population(self):
        """Inisialisasi populasi random permutasi 0-255."""
        population = []
        for _ in range(self.population_size):
            population.append(self._np_rng.permutation(256).astype(np.int64))
        return population

    def _fitness(self, sbox_arr):
        """Hitung fitness multi-objektif dari satu individu (S-Box)."""
        arr = np.asarray(sbox_arr, dtype=np.intp)
        wht = _H256 @ _H256_NO0[arr]  # (256, 255)
        max_per_c = np.maximum(wht.max(axis=0), -wht.min(axis=0))
        max_abs = int(np.rint(np.max(max_per_c)))
        nl = 128 - (max_abs // 2)
        mean_nl = float(np.mean(128.0 - max_per_c / 2.0))
        worst_count = int(np.sum(np.rint(max_per_c) == max_abs))

        du = _fast_du(arr)

        arr_u8 = arr.astype(np.uint8)
        sac_diffs = arr_u8[_SAC_A] ^ arr_u8[_SAC_B]
        sac_probs = _BYTE_BITS[sac_diffs].sum(axis=1) / 128.0
        sac_abs_dev = np.abs(sac_probs - 0.5)
        sac_dev = float(np.max(sac_abs_dev))
        mean_sac = float(np.mean(sac_abs_dev))

        return (
            self.w1 * nl
            - self.w2 * du
            - self.w3 * sac_dev * 256.0
            + 0.05 * (mean_nl - 96.0)
            - 0.002 * worst_count
            - 0.05 * mean_sac * 256.0
        )

    def _evaluate_batch(self, pop_arr):
        """Evaluasi fitness secara vectorized untuk batch individu (N, 256)."""
        n = len(pop_arr)
        # 1. Nonlinearity via single SGEMM LAT
        m_direct = _H256_NO0[pop_arr.T].reshape(256, -1)
        wht = (_H256 @ m_direct).reshape(256, n, 255)
        max_per_c = np.maximum(wht.max(axis=0), -wht.min(axis=0))  # (n, 255)
        max_abs = np.rint(np.max(max_per_c, axis=1)).astype(np.int64)
        nls = 128 - (max_abs // 2)
        mean_nls = np.mean(128.0 - max_per_c / 2.0, axis=1)
        worst_counts = np.sum(np.rint(max_per_c).astype(np.int64) == max_abs[:, None], axis=1)

        # 2. Differential Uniformity via single-thread L2-friendly half-DDT
        pop_i32 = pop_arr.astype(np.int32)
        dus = np.empty(n, dtype=np.int64)
        for idx in range(n):
            diffs = pop_i32[idx, _PAIR_A] ^ pop_i32[idx, _PAIR_B]
            mx = 0
            for r in range(0, 255, 43):
                sub = diffs[r:r + 43]
                counts = np.bincount(
                    (sub + _ROW_OFF_43[:len(sub)]).ravel(),
                    minlength=len(sub) * 256,
                )
                m = int(counts.max())
                if m > mx:
                    mx = m
            dus[idx] = 2 * mx

        # 3. SAC deviation
        pop_u8 = pop_arr.astype(np.uint8)
        sac_diffs = pop_u8[:, _SAC_A] ^ pop_u8[:, _SAC_B]  # (n, 8, 128)
        sac_probs = _BYTE_BITS[sac_diffs].sum(axis=2) / 128.0  # (n, 8, 8)
        sac_abs_devs = np.abs(sac_probs - 0.5)
        sac_devs = np.max(sac_abs_devs, axis=(1, 2))
        mean_sacs = np.mean(sac_abs_devs, axis=(1, 2))

        fits = (
            self.w1 * nls
            - self.w2 * dus
            - self.w3 * sac_devs * 256.0
            + 0.05 * (mean_nls - 96.0)
            - 0.002 * worst_counts
            - 0.05 * mean_sacs * 256.0
        )
        return fits, nls, dus, sac_devs

    def _tournament_selection(self, population, fitnesses):
        """Seleksi turnamen."""
        k = min(self.tournament_size, len(population))
        indices = self._rng.sample(range(len(population)), k)
        best_idx = max(indices, key=lambda i: fitnesses[i])
        return population[best_idx].copy()

    @staticmethod
    def _order_crossover(parent1, parent2, rng=None):
        """Order Crossover (OX) — mempertahankan sifat permutasi."""
        p1 = np.asarray(parent1, dtype=np.int64)
        p2 = np.asarray(parent2, dtype=np.int64)
        size = len(p1)
        rand = rng if rng is not None else random

        start, end = sorted(rand.sample(range(size), 2))
        child = np.empty(size, dtype=np.int64)
        seg = p1[start:end + 1]
        child[start:end + 1] = seg

        mask = np.ones(size, dtype=bool)
        mask[seg] = False
        rem = p2[mask[p2]]
        child[:start] = rem[:start]
        child[end + 1:] = rem[start:]
        return child

    @staticmethod
    def _swap_mutation(individual, rng=None):
        """Swap Mutation — tukar 2 posisi random."""
        rand = rng if rng is not None else random
        idx1, idx2 = rand.sample(range(len(individual)), 2)
        individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
        return individual

    def _refine_wht(self, individual, steps=25):
        """Refinement lokal terarah (delta-WHT rank-1 update) untuk menurunkan puncak Walsh."""
        ind = individual.copy()
        wht = np.rint(_H256 @ _H256_NO0[ind]).astype(np.int32)
        best_ind = ind.copy()
        best_mx = int(np.max(np.abs(wht)))
        best_cost = float(_COST_LUT[np.abs(wht)].sum())
        cur_cost = best_cost

        for step in range(steps):
            if step % 2 == 0:
                abs_w = np.abs(wht)
                mx = int(np.max(abs_w))
                us, vs = np.where(abs_w == mx)
                pick = self._rng.randrange(len(us))
                u, v = int(us[pick]), int(vs[pick])
                sgn = 1 if wht[u, v] > 0 else -1
                hu = _H256_I16[u]
                hv = _H256_NO0_I16[ind, v]
                good = np.flatnonzero((hu * hv) == sgn)
                g_pos = good[hu[good] == 1]
                g_neg = good[hu[good] == -1]
                if len(g_pos) > 0 and len(g_neg) > 0:
                    a = int(g_pos[self._rng.randrange(len(g_pos))])
                    b = int(g_neg[self._rng.randrange(len(g_neg))])
                else:
                    a, b = self._rng.sample(range(256), 2)
            else:
                a, b = self._rng.sample(range(256), 2)

            va, vb = int(ind[a]), int(ind[b])
            du = _H256_I16[:, a] - _H256_I16[:, b]
            dv = _H256_NO0_I16[vb] - _H256_NO0_I16[va]
            nz_u = np.flatnonzero(du)
            nz_v = np.flatnonzero(dv)

            sub_old = wht[nz_u[:, None], nz_v]
            sub_new = sub_old + np.outer(du[nz_u].astype(np.int32), dv[nz_v].astype(np.int32))
            d_cost = float(
                np.sum(_COST_LUT[np.abs(sub_new)]) - np.sum(_COST_LUT[np.abs(sub_old)])
            )
            if d_cost <= 0.0:
                wht[nz_u[:, None], nz_v] = sub_new
                ind[a], ind[b] = vb, va
                cur_cost += d_cost
                cur_mx = int(np.max(np.abs(wht)))
                if cur_mx < best_mx or (cur_mx == best_mx and cur_cost < best_cost):
                    best_mx = cur_mx
                    best_cost = cur_cost
                    best_ind = ind.copy()

        return best_ind

    def evolve(self, progress_callback=None):
        """Jalankan Genetic Algorithm untuk menghasilkan S-Box optimal.

        Args:
            progress_callback: Callable opsional yang dipanggil setiap generasi dengan
                argumen (gen, total_generations, best_gen_fitness, avg_fitness,
                best_ever_fitness, best_ever_metrics).

        Returns:
            Tuple (best_sbox, history_dict)
        """
        print("\n" + "=" * 60, flush=True)
        print("  GENETIC ALGORITHM - KONSTRUKSI S-BOX", flush=True)
        print("=" * 60, flush=True)
        print(f"  Ukuran Populasi  : {self.population_size}", flush=True)
        print(f"  Jumlah Generasi  : {self.generations}", flush=True)
        print(f"  Crossover Rate   : {self.crossover_rate}", flush=True)
        print(f"  Mutation Rate    : {self.mutation_rate}", flush=True)
        print(f"  Tournament Size  : {self.tournament_size}", flush=True)
        print(f"  Elitism Count    : {self.elitism_count}", flush=True)
        print("=" * 60, flush=True)

        start_time = time.time()

        population = self._initialize_population()
        pop_arr = np.array(population, dtype=np.int64)

        history = {
            'best_fitness': [],
            'avg_fitness': [],
            'best_gen': 0,
            'best_nl': 0,
            'best_du': 256,
            'best_sac': 1.0,
        }

        best_ever_fitness = -float('inf')
        best_ever_sbox = None
        best_ever_metrics = (0, 256, 1.0)
        cache = {}
        climber_ind = None
        climber_stagnant = 0
        last_climber_nl = 0

        for gen in range(self.generations):
            # Evaluasi individu yang belum ada di cache
            keys = [ind.tobytes() for ind in pop_arr]
            uncached_idx = [i for i, k in enumerate(keys) if k not in cache]
            if uncached_idx:
                sub_fits, sub_nls, sub_dus, sub_sacs = self._evaluate_batch(
                    pop_arr[uncached_idx]
                )
                for idx, fit, nl, du, sac in zip(
                    uncached_idx, sub_fits, sub_nls, sub_dus, sub_sacs
                ):
                    cache[keys[idx]] = (float(fit), int(nl), int(du), float(sac))

            # Jaga ukuran cache tetap terkendali untuk penggunaan memori stabil
            if len(cache) > 10000:
                current_keys = set(keys)
                cache = {k: cache[k] for k in current_keys}

            evals = [cache[k] for k in keys]
            fitnesses = [e[0] for e in evals]

            best_gen_fitness = max(fitnesses)
            avg_fitness = sum(fitnesses) / len(fitnesses)
            history['best_fitness'].append(best_gen_fitness)
            history['avg_fitness'].append(avg_fitness)

            best_idx = fitnesses.index(best_gen_fitness)
            if best_gen_fitness > best_ever_fitness:
                best_ever_fitness = best_gen_fitness
                best_ever_sbox = pop_arr[best_idx].copy()
                best_ever_metrics = (evals[best_idx][1], evals[best_idx][2], evals[best_idx][3])
                history['best_gen'] = gen
                history['best_nl'] = best_ever_metrics[0]
                history['best_du'] = best_ever_metrics[1]
                history['best_sac'] = best_ever_metrics[2]

            if progress_callback is not None:
                progress_callback(
                    gen,
                    self.generations,
                    best_gen_fitness,
                    avg_fitness,
                    best_ever_fitness,
                    best_ever_metrics,
                )

            if gen % 100 == 0 or gen == self.generations - 1:
                elapsed = time.time() - start_time
                print(
                    f"  Generasi {gen:>5}/{self.generations} | "
                    f"Best: {best_gen_fitness:>7.2f} | "
                    f"Avg: {avg_fitness:>7.2f} | "
                    f"Best Ever: {best_ever_fitness:>7.2f} "
                    f"(NL={best_ever_metrics[0]}, DU={best_ever_metrics[1]}, "
                    f"SAC={best_ever_metrics[2]:.4f}) | "
                    f"Waktu: {elapsed:>6.1f}s",
                    flush=True,
                )

            if gen == self.generations - 1:
                break

            # Elitism
            sorted_indices = sorted(
                range(len(fitnesses)), key=lambda i: fitnesses[i], reverse=True
            )
            new_population = []
            seen = set()
            for i in sorted_indices[:self.elitism_count]:
                elite = pop_arr[i].copy()
                seen.add(elite.tobytes())
                new_population.append(elite)

            # Persistent memetic climber + elit refinement (jika populasi cukup besar)
            if self.population_size >= 10 and len(new_population) < self.population_size:
                if climber_ind is None or climber_stagnant >= 100:
                    top_pick = sorted_indices[self._rng.randrange(min(5, len(sorted_indices)))]
                    climber_ind = pop_arr[top_pick].copy()
                    climber_stagnant = 0
                    last_climber_nl = evals[top_pick][1]

                climber_ind = self._refine_wht(climber_ind, steps=30)
                climber_nl = _fast_nonlinearity(climber_ind)
                if climber_nl > last_climber_nl:
                    last_climber_nl = climber_nl
                    climber_stagnant = 0
                else:
                    climber_stagnant += 1

                if climber_ind.tobytes() not in seen:
                    seen.add(climber_ind.tobytes())
                    new_population.append(climber_ind.copy())

                # Juga refines satu elite secara periodik agar kombinasi DU/SAC tetap baik
                if len(new_population) < self.population_size:
                    elite_ref = self._refine_wht(pop_arr[sorted_indices[0]], steps=25)
                    if elite_ref.tobytes() not in seen:
                        seen.add(elite_ref.tobytes())
                        new_population.append(elite_ref)

            # Crossover + Mutation untuk sisa populasi
            pop_list = [pop_arr[i] for i in range(self.population_size)]
            while len(new_population) < self.population_size:
                parent1 = self._tournament_selection(pop_list, fitnesses)
                parent2 = self._tournament_selection(pop_list, fitnesses)

                if self._rng.random() < self.crossover_rate:
                    child = self._order_crossover(parent1, parent2, rng=self._rng)
                else:
                    child = parent1.copy()

                if self._rng.random() < self.mutation_rate:
                    child = self._swap_mutation(child, rng=self._rng)

                # Hindari duplikat persis untuk menjaga keragaman populasi
                attempts = 0
                while child.tobytes() in seen and attempts < 5:
                    child = self._swap_mutation(child, rng=self._rng)
                    attempts += 1

                seen.add(child.tobytes())
                new_population.append(child)

            pop_arr = np.array(new_population[:self.population_size], dtype=np.int64)

        total_time = time.time() - start_time
        print(f"\n  Evolusi selesai dalam {total_time:.1f} detik", flush=True)
        print(
            f"  Best Fitness Akhir: {best_ever_fitness:.2f} "
            f"(Gen {history['best_gen']}, NL={best_ever_metrics[0]}, "
            f"DU={best_ever_metrics[1]}, SAC={best_ever_metrics[2]:.4f})",
            flush=True,
        )

        return best_ever_sbox.tolist(), history
