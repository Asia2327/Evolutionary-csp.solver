"""
interfaces.py - The shared contract between the 4 parts of the project.
DO NOT change this file without agreement from all 4 members.

Team:
  1. Assia  - backtracking solver + MRV / Degree / LCV + variable features
  2. Youmna - genetic algorithm + random search + weighted selector
  3. Hala   - problems (N-Queens, Graph Coloring, Sudoku) + FC + AC-3/MAC
  4. Fatma  - experiments + statistics + plots + literature review
"""
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

Var = str
Value = Any
Assignment = Dict[Var, Value]      # {"X1": 3, "X2": 1, ...}
Domains = Dict[Var, List[Value]]   # current (pruned) domains


# ---------------------------------------------------------------
# 1) CSP  (Hala writes subclasses: NQueens, GraphColoring, Sudoku)
# ---------------------------------------------------------------
class CSP:
    def __init__(self, variables: List[Var], domains: Domains,
                 neighbors: Dict[Var, List[Var]], name: str = "csp"):
        self.variables = variables
        self.domains = domains          # original domains
        self.neighbors = neighbors      # binary constraint graph
        self.name = name
        self.checks = 0                 # constraint-check counter

    def constraint(self, A: Var, a: Value, B: Var, b: Value) -> bool:
        """True if A=a and B=b are compatible. Subclasses override this."""
        raise NotImplementedError

    def check(self, A: Var, a: Value, B: Var, b: Value) -> bool:
        """Always call this (not constraint) so checks are counted."""
        self.checks += 1
        return self.constraint(A, a, B, b)

    def consistent(self, var: Var, val: Value, assignment: Assignment) -> bool:
        return all(self.check(var, val, o, assignment[o])
                   for o in self.neighbors[var] if o in assignment)

    def is_solution(self, assignment: Assignment) -> bool:
        if len(assignment) != len(self.variables):
            return False
        return all(self.constraint(v, assignment[v], o, assignment[o])
                   for v in self.variables for o in self.neighbors[v])


# Hala also implements (problems + instance files in data/train, data/test):
# def make_nqueens(n) -> CSP
# def make_graph_coloring(n_nodes, density, n_colors, seed, planted=True) -> CSP
# def make_sudoku(puzzle_string) -> CSP        # 81 chars, "0" = empty
# def save_instance(csp, path) / def load_instance(path) -> CSP   (JSON)


# ---------------------------------------------------------------
# 1b) Inference  (Hala implements, Assia's backtracking calls it)
#     Return the NEW pruned domains after var=value,
#     or None if some domain became empty (-> backtrack).
# ---------------------------------------------------------------
Inference = Callable[[CSP, Var, Value, Assignment, Domains], Optional[Domains]]
# def no_inference(csp, var, value, assignment, domains) -> Optional[Domains]
# def forward_checking(csp, var, value, assignment, domains) -> Optional[Domains]
# def mac(csp, var, value, assignment, domains) -> Optional[Domains]   # AC-3


# ---------------------------------------------------------------
# 2) Solver  (Assia)
# ---------------------------------------------------------------
@dataclass
class Result:
    solved: bool
    assignment: Optional[Assignment]
    nodes: int
    backtracks: int
    checks: int
    time_sec: float
    hit_limit: bool          # True if node_limit was reached


# Hook types (from AIMA Fig. 6.5: SELECT-VAR, ORDER-VALUES, INFERENCE)
SelectVar = Callable[[CSP, Assignment, Domains], Var]
OrderValues = Callable[[CSP, Var, Assignment, Domains], List[Value]]

# Assia implements:
# def solve(csp: CSP, select_var: SelectVar, order_values: OrderValues,
#           inference: Inference, node_limit: int = 100_000) -> Result
# Ready-made heuristics: first_unassigned, random_var, mrv, mrv_degree
#                        (SelectVar) and default_order, lcv (OrderValues)


# ---------------------------------------------------------------
# 2b) Variable features  (Assia)
#     Numbers computed for each UNASSIGNED variable at each step.
#     Youmna's weighted selector uses them, so the list and order
#     must stay fixed once agreed.
# ---------------------------------------------------------------
FEATURE_NAMES = ["domain_size", "degree", "neighbor_domains"]
# domain_size      : len(domains[var])                 (current, pruned)
# degree           : number of UNASSIGNED neighbors of var
# neighbor_domains : sum of len(domains[o]) over UNASSIGNED neighbors o
#                    (small = var sits in a tight region)

Features = Dict[str, float]        # {"domain_size": 3, "degree": 2, ...}

# Assia implements:
# def var_features(csp: CSP, var: Var, assignment: Assignment,
#                  domains: Domains) -> Features


# ---------------------------------------------------------------
# 3) Evolution  (Youmna)
#     A chromosome is a list of weights, one per feature, in the
#     same order as FEATURE_NAMES. The selector picks the variable
#     with the LOWEST score:
#         score(var) = sum(w[i] * features[i])
#     Example: w = [1.0, -0.5, 0.2]  ~ "MRV, break ties by degree"
# ---------------------------------------------------------------
Weights = List[float]

# Youmna implements:
# def make_weighted_selector(weights: Weights) -> SelectVar
# def fitness(weights, train, inference, node_limit) -> float
#     # average nodes over the training instances; LOWER is better;
#     # unsolved (hit_limit) gets node_limit as penalty
# def run_ga(train, inference, pop_size, generations, seed, ...) -> Weights
# def run_random_search(train, inference, n_evals, seed, ...) -> Weights
#     # n_evals = pop_size * generations  -> same budget as the GA


# ---------------------------------------------------------------
# 4) Experiments  (Fatma)
#     Every run produces one row; all rows go into one CSV file
#     (results/results.csv) used for statistics and plots.
#     Only TEST instances (data/test) are used here.
# ---------------------------------------------------------------
@dataclass
class RunRecord:
    problem: str         # "nqueens" / "graph_coloring" / "sudoku"
    instance: str        # file name in data/test
    size: int            # n, number of nodes, or number of empty cells
    method: str          # "BT", "BT+FC", "BT+MAC", "BT+MAC+MRV", "BT+MAC+GA", "BT+MAC+RS"
    seed: int
    solved: bool
    nodes: int
    backtracks: int
    checks: int
    time_sec: float
    hit_limit: bool

# Fatma implements:
# def run_experiment(methods, test_instances, seeds) -> List[RunRecord]
# def save_results(records, path="results/results.csv")
# def make_plots(path="results/results.csv")
