"""
run_experiments.py - Fatma'nın bölümü (tam deney hattı).

1) Öğrenme: GA ve Rastgele Arama (RS) ağırlıkları data/train üzerinde, AYNI bütçeyle
   (pop_size * generations değerlendirme) ve 10 bağımsız seed ile öğrenilir.
   Ablation varyantları da aynı şekilde öğrenilir:
     GA-noNorm     : özellik normalizasyonu kapalı
     GA-noDomain   : domain_size özelliği yok
     GA-noDegree   : degree özelliği yok
     GA-noNbr      : neighbor_domains özelliği yok
2) Test (yalnızca data/test):
     results/results.csv   -> ana karşılaştırma (BT, BT+FC, BT+MAC, BT+MAC+MRV,
                              BT+MAC+MRV+DEG, BT+MAC+RS, BT+MAC+GA)
     results/ablation.csv  -> ablation varyantları + FC ile aktarım (BT+FC+MRV, BT+FC+GA)
3) results/learned_weights.json, results/training_history.csv

Çalıştırma:  python run_experiments.py            (tam deney)
             python run_experiments.py --quick    (hızlı deneme)
"""
import argparse
import csv
import glob
import json
import os
import time
from dataclasses import asdict
from multiprocessing import Pool

from interfaces import RunRecord, FEATURE_NAMES
from problems import load_instance
from solver import solve, first_unassigned, mrv, mrv_degree, default_order
from forward_checking import no_inference, forward_checking, mac
import ga

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

CONFIG = {
    "seeds": list(range(1, 11)),   # 10 bağımsız çalıştırma
    "pop_size": 16,
    "generations": 8,              # bütçe = 16 * 8 = 128 değerlendirme
    "mutation_rate": 0.2,
    "elite_count": 2,
    "train_node_limit": 3000,      # fitness cezası
    "test_node_limit": 20000,
    "inference_for_learning": "MAC",
    "value_order": "default_order",
}

# Öğrenilen yöntemler: ad -> (algoritma, normalize, active maske)
VARIANTS = {
    "GA":          ("GA", True, None),
    "RS":          ("RS", True, None),
    "GA-noNorm":   ("GA", False, None),
    "GA-noDomain": ("GA", True, [False, True, True]),
    "GA-noDegree": ("GA", True, [True, False, True]),
    "GA-noNbr":    ("GA", True, [True, True, False]),
}
MAIN_VARIANTS = ("GA", "RS")


def load_split(split):
    files = sorted(glob.glob(os.path.join(HERE, "data", split, "*.json")))
    return [(os.path.basename(f), load_instance(f)) for f in files]


# ---------------------------------------------------------------
# 1) Öğrenme - her (varyant, seed) ayrı süreçte
# ---------------------------------------------------------------
def learn_one(args):
    variant, seed, cfg = args
    algo, normalize, active = VARIANTS[variant]
    train = [c for _, c in load_split("train")]
    t0 = time.perf_counter()
    if algo == "GA":
        w = ga.run_ga(train, mac, pop_size=cfg["pop_size"], generations=cfg["generations"],
                      seed=seed, mutation_rate=cfg["mutation_rate"],
                      elite_count=cfg["elite_count"], node_limit=cfg["train_node_limit"],
                      normalize=normalize, active=active)
    else:
        w = ga.run_random_search(train, mac, n_evals=cfg["pop_size"] * cfg["generations"],
                                 seed=seed, node_limit=cfg["train_node_limit"],
                                 log_every=cfg["pop_size"], normalize=normalize,
                                 active=active)
    run = dict(ga.LAST_RUN)
    return {"method": variant, "seed": seed, "weights": w, "normalize": normalize,
            "train_fitness": run["best_score"], "evaluations": run["evaluations"],
            "history": run["history"], "train_time_sec": time.perf_counter() - t0}


# ---------------------------------------------------------------
# 2) Test
# ---------------------------------------------------------------
def fixed_methods():
    return {
        "BT":             (first_unassigned, no_inference),
        "BT+FC":          (first_unassigned, forward_checking),
        "BT+MAC":         (first_unassigned, mac),
        "BT+MAC+MRV":     (mrv, mac),
        "BT+MAC+MRV+DEG": (mrv_degree, mac),   # ek referans: klasik MRV+Degree
    }


def run_one(method, select_var, inference, fname, csp, seed, limit):
    r = solve(csp, select_var, default_order, inference, node_limit=limit)
    ok = r.solved and csp.is_solution(r.assignment)
    return RunRecord(problem=csp.problem, instance=fname, size=csp.size, method=method,
                     seed=seed, solved=ok, nodes=r.nodes, backtracks=r.backtracks,
                     checks=r.checks, time_sec=round(r.time_sec, 6), hit_limit=r.hit_limit)


def test_instance(args):
    fname, learned, limit = args
    csp = load_instance(os.path.join(HERE, "data", "test", fname))
    main, abl = [], []
    for name, (sv, inf) in fixed_methods().items():
        main.append(run_one(name, sv, inf, fname, csp, 0, limit))   # deterministik: seed=0
    abl.append(run_one("BT+FC+MRV", mrv, forward_checking, fname, csp, 0, limit))
    for item in learned:
        sel = ga.make_weighted_selector(item["weights"], normalize=item["normalize"])
        rec = run_one(f"BT+MAC+{item['method']}", sel, mac, fname, csp, item["seed"], limit)
        (main if item["method"] in MAIN_VARIANTS else abl).append(rec)
        if item["method"] == "GA":
            abl.append(run_one("BT+FC+GA", sel, forward_checking, fname, csp,
                               item["seed"], limit))
    return fname, main, abl


def save_results(records, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = [asdict(r) for r in records]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = dict(CONFIG)
    if args.quick:
        cfg.update(seeds=[1, 2], pop_size=6, generations=3)

    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.perf_counter()
    # Yavaş işler önce (RS, noNorm), böylece iki çekirdek dengeli dolar
    order = ["RS", "GA-noNorm", "GA", "GA-noDomain", "GA-noDegree", "GA-noNbr"]
    jobs = [(v, s, cfg) for v in order for s in cfg["seeds"]]
    print(f"Training {len(jobs)} runs, budget {cfg['pop_size'] * cfg['generations']} "
          f"evals each", flush=True)
    learned = []
    with Pool(os.cpu_count() or 1) as pool:
        for item in pool.imap_unordered(learn_one, jobs):
            print(f"  {item['method']:12s} seed={item['seed']:2d} "
                  f"fitness={item['train_fitness']:8.2f} "
                  f"w={[round(x, 3) for x in item['weights']]} "
                  f"({item['train_time_sec']:.0f}s)", flush=True)
            learned.append(item)
    learned.sort(key=lambda d: (d["method"], d["seed"]))

    with open(os.path.join(RESULTS, "learned_weights.json"), "w") as f:
        json.dump({"config": cfg, "feature_names": FEATURE_NAMES,
                   "variants": {k: {"algorithm": a, "normalize": n, "active": m}
                                for k, (a, n, m) in VARIANTS.items()},
                   "runs": [{k: v for k, v in d.items() if k != "history"} for d in learned]},
                  f, indent=2)
    with open(os.path.join(RESULTS, "training_history.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "evaluations", "best_fitness"])
        for d in learned:
            for h in d["history"]:
                w.writerow([d["method"], d["seed"], h["evaluations"], h["best_fitness"]])

    print("Testing...", flush=True)
    names = [n for n, _ in load_split("test")]
    main_recs, abl_recs = [], []
    with Pool(os.cpu_count() or 1) as pool:
        for fname, m, a in pool.imap_unordered(
                test_instance, [(n, learned, cfg["test_node_limit"]) for n in names]):
            print(f"  tested {fname}", flush=True)
            main_recs += m
            abl_recs += a
    key = lambda r: (r.problem, r.instance, r.method, r.seed)
    save_results(sorted(main_recs, key=key), os.path.join(RESULTS, "results.csv"))
    save_results(sorted(abl_recs, key=key), os.path.join(RESULTS, "ablation.csv"))
    print(f"Done: {len(main_recs)} main + {len(abl_recs)} ablation rows "
          f"in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
