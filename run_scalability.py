"""
run_scalability.py - Ölçeklenebilirlik deneyi.

Problem boyutu büyüdükçe arama çabası (düğüm, kontrol, süre) nasıl değişiyor?
Öğrenilen ağırlıklar results/learned_weights.json'dan okunur (GA ve RS, 10 seed),
yani bu deney YENİDEN EĞİTİM YAPMAZ; ağırlıklar küçük eğitim örneklerinden
çok daha büyük örneklere aktarılır.

Çıktı: data/scale/*.json, results/scalability.csv
Çalıştırma: python run_scalability.py   (önce run_experiments.py)
"""
import csv
import json
import os
import time
from dataclasses import asdict
from multiprocessing import Pool

from problems import (make_nqueens, make_graph_coloring, make_sudoku,
                      make_sudoku_puzzle, save_instance, load_instance)
from solver import first_unassigned, mrv, mrv_degree
from forward_checking import forward_checking, mac
from run_experiments import run_one, RESULTS, HERE
from make_data import gc_density
import ga

LIMIT = 20000
SCALE = {
    "nqueens": [8, 16, 24, 32, 48, 64],
    "graph_coloring": [(n, s) for n in (50, 100, 150, 200) for s in (1, 2, 3)],   # k=3
    "sudoku": [(e, s) for e in (40, 48, 56, 64) for s in (1, 2)],
}


def make_scale_data():
    out = os.path.join(HERE, "data", "scale")
    os.makedirs(out, exist_ok=True)
    files = []
    for n in SCALE["nqueens"]:
        p = os.path.join(out, f"nqueens_{n}.json")
        save_instance(make_nqueens(n), p, meta={"n": n})
        files.append(p)
    for n, s in SCALE["graph_coloring"]:
        seed = 9000 + 10 * n + s
        d = gc_density(n, 3)
        p = os.path.join(out, f"graph_coloring_{n}_k3_s{seed}.json")
        save_instance(make_graph_coloring(n, d, 3, seed, planted=True), p,
                      meta={"n_nodes": n, "density": round(d, 4), "n_colors": 3,
                            "seed": seed, "planted": True})
        files.append(p)
    for e, s in SCALE["sudoku"]:
        seed = 9500 + 10 * e + s
        puzzle = make_sudoku_puzzle(e, seed)
        p = os.path.join(out, f"sudoku_e{e}_s{seed}.json")
        save_instance(make_sudoku(puzzle), p, meta={"puzzle": puzzle, "empty": e, "seed": seed})
        files.append(p)
    return files


def run_file(args):
    path, learned = args
    csp = load_instance(path)
    fname = os.path.basename(path)
    recs = []
    for name, sv, inf in [("BT+FC", first_unassigned, forward_checking),
                          ("BT+MAC", first_unassigned, mac),
                          ("BT+MAC+MRV", mrv, mac),
                          ("BT+MAC+MRV+DEG", mrv_degree, mac)]:
        recs.append(run_one(name, sv, inf, fname, csp, 0, LIMIT))
    for item in learned:
        sel = ga.make_weighted_selector(item["weights"], normalize=item["normalize"])
        recs.append(run_one(f"BT+MAC+{item['method']}", sel, mac, fname, csp,
                            item["seed"], LIMIT))
    return fname, recs


def main():
    with open(os.path.join(RESULTS, "learned_weights.json")) as f:
        runs = json.load(f)["runs"]
    learned = [r for r in runs if r["method"] in ("GA", "RS")]
    files = make_scale_data()
    t0 = time.perf_counter()
    # büyük örnekler önce (dengeli paralel yük)
    files.sort(key=lambda p: -os.path.getsize(p))
    recs = []
    with Pool(os.cpu_count() or 1) as pool:
        for fname, r in pool.imap_unordered(run_file, [(p, learned) for p in files]):
            print(f"  {fname}", flush=True)
            recs += r
    recs.sort(key=lambda r: (r.problem, r.size, r.instance, r.method, r.seed))
    with open(os.path.join(RESULTS, "scalability.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(recs[0]).keys()))
        w.writeheader()
        w.writerows(asdict(r) for r in recs)
    print(f"Done: {len(recs)} rows in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
