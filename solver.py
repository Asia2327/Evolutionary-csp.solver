"""
solver.py - Assia'nın bölümü.
Geri izleme çözücüsü, değişken seçme ve değer sıralama yöntemleri, değişken özellikleri.
Diğer notebook'lar bu dosyayı şöyle kullanır: from solver import solve, mrv, lcv, ...
"""
import random
import time

from interfaces import Result, FEATURE_NAMES


# ---------------------------------------------------------------
# Çözücü
# ---------------------------------------------------------------
def solve(csp, select_var, order_values, inference, node_limit=100_000):
    csp.checks = 0
    stats = {"nodes": 0, "backtracks": 0, "hit_limit": False}
    start = time.perf_counter()
    domains = {v: list(vals) for v, vals in csp.domains.items()}

    def backtrack(assignment, domains):
        # Tüm değişkenlere değer atandıysa çözüm bulundu
        if len(assignment) == len(csp.variables):
            return dict(assignment)

        var = select_var(csp, assignment, domains)
        for value in order_values(csp, var, assignment, domains):
            # Düğüm sınırına ulaşıldıysa dur
            if stats["nodes"] >= node_limit:
                stats["hit_limit"] = True
                return None
            # Bu değer atanmış komşularla çelişiyorsa atla
            if not csp.consistent(var, value, assignment):
                continue

            stats["nodes"] += 1
            assignment[var] = value
            new_domains = inference(csp, var, value, assignment, domains)
            if new_domains is not None:
                result = backtrack(assignment, new_domains)
                if result is not None:
                    return result
            # Başarısız oldu: atamayı geri al
            del assignment[var]
            if stats["hit_limit"]:
                return None
        stats["backtracks"] += 1
        return None

    solution = backtrack({}, domains)
    return Result(
        solved=solution is not None,
        assignment=solution,
        nodes=stats["nodes"],
        backtracks=stats["backtracks"],
        checks=csp.checks,
        time_sec=time.perf_counter() - start,
        hit_limit=stats["hit_limit"],
    )


# ---------------------------------------------------------------
# Değişken seçme yöntemleri (SelectVar)
# ---------------------------------------------------------------
def first_unassigned(csp, assignment, domains):
    for var in csp.variables:
        if var not in assignment:
            return var


def random_var(csp, assignment, domains):
    unassigned = [v for v in csp.variables if v not in assignment]
    return random.choice(unassigned)


def degree(csp, var, assignment):
    # Atanmamış komşu sayısı
    return sum(1 for o in csp.neighbors[var] if o not in assignment)


def mrv(csp, assignment, domains):
    unassigned = [v for v in csp.variables if v not in assignment]
    return min(unassigned, key=lambda v: len(domains[v]))


def mrv_degree(csp, assignment, domains):
    unassigned = [v for v in csp.variables if v not in assignment]
    return min(unassigned, key=lambda v: (len(domains[v]), -degree(csp, v, assignment)))


# ---------------------------------------------------------------
# Değer sıralama yöntemleri (OrderValues)
# ---------------------------------------------------------------
def default_order(csp, var, assignment, domains):
    return list(domains[var])


def lcv(csp, var, assignment, domains):
    def ruled_out(value):
        # Bu değer atanırsa komşuların alanlarından kaç değer elenir?
        count = 0
        for other in csp.neighbors[var]:
            if other not in assignment:
                for b in domains[other]:
                    if not csp.check(var, value, other, b):
                        count += 1
        return count
    return sorted(domains[var], key=ruled_out)


# ---------------------------------------------------------------
# Değişken özellikleri (Youmna'nın genetik algoritması kullanır)
# Sıra FEATURE_NAMES ile aynı olmalı.
# ---------------------------------------------------------------
def var_features(csp, var, assignment, domains):
    unassigned_neighbors = [o for o in csp.neighbors[var] if o not in assignment]
    return {
        "domain_size": len(domains[var]),
        "degree": len(unassigned_neighbors),
        "neighbor_domains": sum(len(domains[o]) for o in unassigned_neighbors),
    }
