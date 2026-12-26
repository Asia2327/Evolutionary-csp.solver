"""
make_data.py - Ortak eğitim/test örneklerini üretir (data/train, data/test).
Tüm ekip aynı dosyaları kullanır; GA yalnızca train ile eğitilir,
deneyler yalnızca test ile yapılır.

Çalıştırma:  python make_data.py
"""
import os

from problems import (make_nqueens, make_graph_coloring, make_sudoku,
                      make_sudoku_puzzle, save_instance)

HERE = os.path.dirname(os.path.abspath(__file__))
# Ortalama derece, k renk için zor bölgeye yakın seçildi (ön tarama ile).
AVG_DEGREE = {3: 4.6, 4: 8.8}


def gc_density(n, k):
    # planted grafikte kenar yalnızca farklı renkli düğümler arasında (~(1-1/k) çift)
    return AVG_DEGREE[k] / ((1 - 1 / k) * (n - 1))


SPLITS = {
    "train": {
        "nqueens": [8, 12, 16],
        # (düğüm sayısı, renk sayısı, seed)
        "graph_coloring": [(60, 3, 101), (80, 3, 102), (60, 4, 103), (80, 4, 104)],
        "sudoku": [(50, 201)],
    },
    "test": {
        "nqueens": [14, 20, 26, 32],
        "graph_coloring": [(100, 3, 301), (100, 3, 302), (100, 3, 303), (120, 3, 304),
                           (100, 4, 305), (100, 4, 306), (100, 4, 307)],
        "sudoku": [(45, 401), (52, 402), (56, 403), (60, 404)],
    },
}


def main():
    for split, groups in SPLITS.items():
        out = os.path.join(HERE, "data", split)
        os.makedirs(out, exist_ok=True)
        for f in os.listdir(out):
            os.remove(os.path.join(out, f))

        for n in groups["nqueens"]:
            save_instance(make_nqueens(n), os.path.join(out, f"nqueens_{n}.json"),
                          meta={"n": n})

        for n, k, seed in groups["graph_coloring"]:
            d = gc_density(n, k)
            csp = make_graph_coloring(n, d, k, seed, planted=True)
            save_instance(csp, os.path.join(out, f"graph_coloring_{n}_k{k}_s{seed}.json"),
                          meta={"n_nodes": n, "density": round(d, 4),
                                "n_colors": k, "seed": seed, "planted": True})

        for empty, seed in groups["sudoku"]:
            puzzle = make_sudoku_puzzle(empty, seed)
            save_instance(make_sudoku(puzzle),
                          os.path.join(out, f"sudoku_e{empty}_s{seed}.json"),
                          meta={"puzzle": puzzle, "empty": empty, "seed": seed})
        print(split, sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
