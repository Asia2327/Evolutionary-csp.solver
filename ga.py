"""
ga.py - Youmna'nın bölümü.
Ağırlıklı değişken seçici + fitness + Genetik Algoritma + Rastgele Arama.

Değişiklikler (v2):
  - run_ga ve run_random_search artık pop_size, generations, mutation_rate,
    elite_count, node_limit parametrelerini alıyor (önceden kod içine sabitlenmişti).
  - global değişkenler yerine LAST_RUN sözlüğü kullanılıyor; eski notebook'lar
    için ga_history / ga_best_score / rs_best_score adları da korunuyor.
  - Rastgele aramanın da bir "history" kaydı var (GA ile adil karşılaştırma için).
  - Özellik normalizasyonu (normalize=True) ve ablation için özellik maskesi (active).
"""
import random

from interfaces import FEATURE_NAMES
from solver import solve, default_order, var_features

WEIGHT_MIN, WEIGHT_MAX = -2.0, 2.0
LAST_RUN = {}            # son çalıştırmanın geçmişi ve en iyi skoru
ga_history, ga_best_score, rs_best_score = [], None, None   # geriye uyumluluk


def make_weighted_selector(weights, normalize=True):
    """score(var) = sum(w[i] * feature[i]); en DÜŞÜK skorlu değişken seçilir.

    normalize=True (v2): her adımda her özellik, atanmamış değişkenler arasındaki
    en büyük değerine bölünür (0..1 aralığı). Böylece "neighbor_domains" gibi
    yüzlerce olabilen bir özellik, 1..9 arasındaki "domain_size"ı bastıramaz ve
    aynı ağırlıklar farklı problem boyutlarında aynı anlama gelir.
    """
    if len(weights) != len(FEATURE_NAMES):
        raise ValueError("Invalid number of weights")

    def select_var(csp, assignment, domains):
        unassigned = [v for v in csp.variables if v not in assignment]
        feats = [var_features(csp, v, assignment, domains) for v in unassigned]

        if normalize:
            scale = {n: max(f[n] for f in feats) or 1.0 for n in FEATURE_NAMES}
        else:
            scale = {n: 1.0 for n in FEATURE_NAMES}

        best_var, best_score = None, float("inf")
        for v, f in zip(unassigned, feats):
            s = sum(w * f[n] / scale[n] for w, n in zip(weights, FEATURE_NAMES))
            if s < best_score:
                best_var, best_score = v, s
        return best_var

    return select_var


def apply_mask(weights, active):
    """Ablation için: active[i] False ise o özelliğin ağırlığı 0'a sabitlenir."""
    if active is None:
        return weights
    return [w if a else 0.0 for w, a in zip(weights, active)]


def fitness(weights, train, inference, node_limit=10_000, normalize=True):
    """Eğitim örneklerinde ortalama düğüm sayısı (DÜŞÜK = iyi).
    Çözülemeyen örnek node_limit cezası alır."""
    selector = make_weighted_selector(weights, normalize=normalize)
    total = 0
    for csp in train:
        r = solve(csp, select_var=selector, order_values=default_order,
                  inference=inference, node_limit=node_limit)
        if r.solved and csp.is_solution(r.assignment):
            total += r.nodes
        else:
            total += node_limit
    return total / len(train)


def tournament_selection(population, scores, rng, k=3):
    candidates = rng.sample(range(len(population)), min(k, len(population)))
    best = min(candidates, key=lambda i: scores[i])
    return population[best].copy()


def crossover(parent1, parent2, rng):
    """Aritmetik (blend) çaprazlama."""
    alpha = rng.random()
    return [alpha * a + (1 - alpha) * b for a, b in zip(parent1, parent2)]


def mutation(chromosome, rng, mutation_rate=0.10, step=0.3):
    child = chromosome.copy()
    for i in range(len(child)):
        if rng.random() < mutation_rate:
            child[i] += rng.uniform(-step, step)
            child[i] = max(WEIGHT_MIN, min(WEIGHT_MAX, child[i]))
    return child


def run_ga(train, inference, pop_size=20, generations=10, seed=42,
           mutation_rate=0.2, elite_count=2, node_limit=10_000, verbose=False,
           normalize=True, active=None):
    global ga_history, ga_best_score
    if not train or pop_size < 2 or generations < 1:
        raise ValueError("Invalid GA parameters")

    rng = random.Random(seed)
    population = [apply_mask([rng.uniform(WEIGHT_MIN, WEIGHT_MAX) for _ in FEATURE_NAMES],
                             active) for _ in range(pop_size)]
    history, best_weights, best_score, evals = [], None, float("inf"), 0

    for gen in range(generations):
        scores = [fitness(w, train, inference, node_limit, normalize) for w in population]
        evals += len(population)
        best_idx = min(range(pop_size), key=lambda i: scores[i])
        if scores[best_idx] < best_score:
            best_score = scores[best_idx]
            best_weights = population[best_idx].copy()
        history.append({"generation": gen + 1, "evaluations": evals,
                        "best_fitness": best_score,
                        "average_fitness": sum(scores) / len(scores)})
        if verbose:
            print(f"Gen {gen + 1}: best={best_score:.2f} avg={history[-1]['average_fitness']:.2f}")
        if gen == generations - 1:
            break

        ranked = sorted(range(pop_size), key=lambda i: scores[i])
        new_pop = [population[i].copy() for i in ranked[:min(elite_count, pop_size)]]
        while len(new_pop) < pop_size:
            p1 = tournament_selection(population, scores, rng)
            p2 = tournament_selection(population, scores, rng)
            child = mutation(crossover(p1, p2, rng), rng, mutation_rate)
            new_pop.append(apply_mask(child, active))
        population = new_pop

    LAST_RUN.update({"method": "GA", "history": history, "best_score": best_score,
                     "best_weights": best_weights, "evaluations": evals})
    ga_history, ga_best_score = history, best_score
    return best_weights


def run_random_search(train, inference, n_evals, seed=42, node_limit=10_000,
                      log_every=None, normalize=True, active=None):
    """n_evals = pop_size * generations -> GA ile aynı bütçe."""
    global rs_best_score
    if not train or n_evals < 1:
        raise ValueError("Invalid Random Search parameters")

    rng = random.Random(seed)
    best_weights, best_score, history = None, float("inf"), []
    for i in range(n_evals):
        w = apply_mask([rng.uniform(WEIGHT_MIN, WEIGHT_MAX) for _ in FEATURE_NAMES], active)
        s = fitness(w, train, inference, node_limit, normalize)
        if s < best_score:
            best_score, best_weights = s, w.copy()
        if log_every and (i + 1) % log_every == 0:
            history.append({"evaluations": i + 1, "best_fitness": best_score})

    LAST_RUN.update({"method": "RS", "history": history, "best_score": best_score,
                     "best_weights": best_weights, "evaluations": n_evals})
    rs_best_score = best_score
    return best_weights
