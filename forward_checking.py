"""
forward_checking.py - Hala'nın bölümü (çıkarım / inference).
no_inference, forward_checking ve mac (AC-3) burada.
Hiçbiri csp.domains'i veya gelen domains sözlüğünü değiştirmez.

Değişiklik (v2): MAC kuyruğu list.pop(0) yerine collections.deque kullanıyor (daha hızlı),
aynı ark kuyrukta iki kez tutulmuyor.
"""
from collections import deque


def no_inference(csp, var, value, assignment, domains):
    """Alanları değiştirme (sadece var=value sabitlenir)."""
    new_domains = {v: list(values) for v, values in domains.items()}
    new_domains[var] = [value]
    return new_domains


def forward_checking(csp, var, value, assignment, domains):
    """var=value ile çelişen değerleri atanmamış komşulardan sil.
    Bir alan boşalırsa None döndür."""
    new_domains = {v: list(values) for v, values in domains.items()}
    new_domains[var] = [value]

    for neighbor in csp.neighbors[var]:
        if neighbor in assignment:
            continue
        new_domains[neighbor] = [
            candidate for candidate in new_domains[neighbor]
            if csp.check(var, value, neighbor, candidate)
        ]
        if not new_domains[neighbor]:
            return None
    return new_domains


def mac(csp, var, value, assignment, domains):
    """Maintaining Arc Consistency (AC-3)."""
    new_domains = {v: list(values) for v, values in domains.items()}
    new_domains[var] = [value]

    queue = deque((n, var) for n in csp.neighbors[var] if n not in assignment)
    in_queue = set(queue)

    while queue:
        Xi, Xj = queue.popleft()
        in_queue.discard((Xi, Xj))

        updated = [x for x in new_domains[Xi]
                   if any(csp.check(Xi, x, Xj, y) for y in new_domains[Xj])]

        if len(updated) < len(new_domains[Xi]):
            if not updated:
                return None
            new_domains[Xi] = updated
            for Xk in csp.neighbors[Xi]:
                if Xk != Xj and Xk not in assignment and (Xk, Xi) not in in_queue:
                    queue.append((Xk, Xi))
                    in_queue.add((Xk, Xi))
    return new_domains
