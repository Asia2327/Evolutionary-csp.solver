"""
problems.py - Hala'nın bölümü.
N-Queens, Graph Coloring ve Sudoku problemleri + JSON kaydet/yükle.

Değişiklikler (v2):
  - make_graph_coloring(..., planted=True): gizli bir renklendirme önce seçilir,
    kenarlar yalnızca farklı renkli düğümler arasına eklenir. Böylece örnek
    HER ZAMAN çözülebilir olur (eski sürümdeki %0 çözüm sorununun nedeni,
    3 renkle boyanamayan rastgele grafiklerdi).
  - make_sudoku_puzzle(n_empty, seed): geçerli bir tam çözümden hücre silerek
    çözülebilir Sudoku üretir.
  - save_instance artık "size" ve "meta" alanlarını da kaydeder.
"""
import json
import random

from interfaces import CSP


# ---------------------------------------------------------------
# N-Queens
# ---------------------------------------------------------------
class NQueens(CSP):
    def constraint(self, A, a, B, b):
        row_A = int(A[1:])
        row_B = int(B[1:])
        return a != b and abs(a - b) != abs(row_A - row_B)


def make_nqueens(n):
    variables = [f"Q{i}" for i in range(n)]
    domains = {var: list(range(n)) for var in variables}
    neighbors = {var: [o for o in variables if o != var] for var in variables}
    csp = NQueens(variables, domains, neighbors, name=f"{n}-Queens")
    csp.size = n
    return csp


# ---------------------------------------------------------------
# Graph Coloring
# ---------------------------------------------------------------
class GraphColoring(CSP):
    def constraint(self, A, a, B, b):
        return a != b


def make_graph_coloring(n_nodes, density, n_colors, seed, planted=True):
    rng = random.Random(seed)
    variables = [f"V{i}" for i in range(n_nodes)]
    domains = {var: list(range(n_colors)) for var in variables}
    neighbors = {var: [] for var in variables}

    # Gizli renklendirme (planted): çözülebilirliği garanti eder
    hidden = [rng.randrange(n_colors) for _ in range(n_nodes)]

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if planted and hidden[i] == hidden[j]:
                continue
            if rng.random() < density:
                a, b = variables[i], variables[j]
                neighbors[a].append(b)
                neighbors[b].append(a)

    csp = GraphColoring(variables, domains, neighbors,
                        name=f"GraphColoring-{n_nodes}")
    csp.size = n_nodes
    return csp


# ---------------------------------------------------------------
# Sudoku
# ---------------------------------------------------------------
class Sudoku(CSP):
    def constraint(self, A, a, B, b):
        return a != b


def make_sudoku(puzzle_string):
    puzzle = str(puzzle_string)
    if len(puzzle) != 81:
        raise ValueError("Sudoku puzzle must contain exactly 81 characters.")
    if not all(ch in "0123456789" for ch in puzzle):
        raise ValueError("Puzzle must contain only digits 0-9.")

    variables = [f"R{r}C{c}" for r in range(9) for c in range(9)]
    domains = {}
    for i, var in enumerate(variables):
        digit = int(puzzle[i])
        domains[var] = [digit] if digit != 0 else list(range(1, 10))

    neighbors = {var: [] for var in variables}
    for r in range(9):
        for c in range(9):
            var = f"R{r}C{c}"
            for rr in range(9):
                for cc in range(9):
                    other = f"R{rr}C{cc}"
                    same_row = r == rr
                    same_col = c == cc
                    same_box = (r // 3 == rr // 3 and c // 3 == cc // 3)
                    if other != var and (same_row or same_col or same_box):
                        neighbors[var].append(other)

    csp = Sudoku(variables, domains, neighbors, name="Sudoku")
    csp.size = puzzle.count("0")
    return csp


def make_sudoku_puzzle(n_empty, seed):
    """Geçerli bir tam Sudoku çözümü üret, sonra n_empty hücreyi sil."""
    rng = random.Random(seed)

    def pattern(r, c):
        return (3 * (r % 3) + r // 3 + c) % 9

    def shuffled(seq):
        seq = list(seq)
        rng.shuffle(seq)
        return seq

    groups = range(3)
    rows = [g * 3 + r for g in shuffled(groups) for r in shuffled(range(3))]
    cols = [g * 3 + c for g in shuffled(groups) for c in shuffled(range(3))]
    nums = shuffled(range(1, 10))
    board = [[nums[pattern(r, c)] for c in cols] for r in rows]

    cells = [d for row in board for d in row]
    for idx in rng.sample(range(81), n_empty):
        cells[idx] = 0
    return "".join(str(d) for d in cells)


# ---------------------------------------------------------------
# JSON kaydet / yükle
# ---------------------------------------------------------------
_TYPES = {"nqueens": NQueens, "graph_coloring": GraphColoring, "sudoku": Sudoku}


def save_instance(csp, path, meta=None):
    for key, cls in _TYPES.items():
        if isinstance(csp, cls):
            problem_type = key
            break
    else:
        raise ValueError("Unsupported CSP type")

    data = {
        "type": problem_type,
        "name": csp.name,
        "size": getattr(csp, "size", len(csp.variables)),
        "meta": meta or {},
        "variables": csp.variables,
        "domains": csp.domains,
        "neighbors": csp.neighbors,
    }
    with open(path, "w") as f:
        json.dump(data, f)


def load_instance(path):
    with open(path, "r") as f:
        data = json.load(f)
    csp = _TYPES[data["type"]](data["variables"], data["domains"],
                               data["neighbors"], name=data["name"])
    csp.problem = data["type"]
    csp.size = data.get("size", len(csp.variables))
    csp.meta = data.get("meta", {})
    return csp
