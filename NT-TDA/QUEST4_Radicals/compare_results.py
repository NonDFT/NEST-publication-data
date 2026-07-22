import csv
import math
import re
from pathlib import Path

xcs = ["BLYP", "B3LYP", "BHandHLYP", "CAM-B3LYP", "PBE0", "TPSS"]
methods = ["tda", "sftda", "nttda"]

reference = {
    "allyl": "A2", "bef": "A1", "beh": "A1", "bh2": "A1", "ch3": "B2",
    "cn": "A1", "co+": "A1", "f2bo": "B2", "f2bs": "B2", "h2bo": "B2",
    "hco": "A'", "hoc": "A'", "h2po": "A'", "h2ps": "A'", "nh2": "B1",
    "nitromethyl": "B1", "ph2": "B1", "vinyl": "A'",
}

benchmarks = {
    "allyl": [("B1", 3.39), ("A1", 4.99)],
    "bef": [("Pi", 4.14), ("Sigma+", 6.21)],
    "beh": [("Pi(1)", 2.49), ("Pi(2)", 6.46)],
    "bh2": [("B1", 1.18)],
    "ch3": [("A1'", 5.85), ("E'(1)", 6.96), ("E'(2)", 7.18), ("A2''", 7.65)],
    "cn": [("Pi", 1.34), ("Sigma+", 3.22)],
    "co+": [("Pi", 3.28), ("Sigma+", 5.81)],
    "f2bo": [("B1", 0.73), ("A1", 2.80)],
    "f2bs": [("B1", 0.51), ("A1", 2.99)],
    "h2bo": [("B1", 2.15), ("A1", 3.49)],
    "hco": [("A''", 2.09), ("A'", 5.45)],
    "hoc": [("A''", 0.92)],
    "h2po": [("A''", 2.80), ("A'", 4.21)],
    "h2ps": [("A''", 1.16), ("A'", 2.72)],
    "nh2": [("A1", 2.12)],
    "nitromethyl": [("B2", 2.05), ("A2", 2.38), ("A1", 2.56), ("B1", 5.35)],
    "ph2": [("A1", 2.77)],
    "vinyl": [("A''(1)", 3.26), ("A''(2)", 4.69), ("A'(1)", 5.60), ("A'(2)", 6.20)],
}

c2v = {
    ("A1", "A1"): "A1", ("A1", "A2"): "A2", ("A1", "B1"): "B1",
    ("A1", "B2"): "B2", ("A2", "A2"): "A1", ("A2", "B1"): "B2",
    ("A2", "B2"): "B1", ("B1", "B1"): "A1", ("B1", "B2"): "A2",
    ("B2", "B2"): "A1",
}


def multiply(a, b):
    if "'" in a or "'" in b:
        return "A'" if a == b else "A''"
    return c2v[(a, b)] if (a, b) in c2v else c2v[(b, a)]


def read_roots(method, xc, molecule):
    text = (Path("logs") / method / xc / f"{molecule}.log").read_text()
    roots = []
    for line in text.splitlines():
        if "Excited State" not in line:
            continue
        energy = float(re.search(r"(-?\d+\.\d+) eV", line).group(1))
        transition = re.search(r"Excited State\s+\d+:\s+(\S+)", line).group(1)
        state = re.search(r"\(State:\s+(\S+)\)", line)
        label = state.group(1) if state else transition
        roots.append(["A''" if label == 'A"' else label, energy])

    if method != "tda":
        zero = roots[0][1]
        return [[label, energy - zero] for label, energy in roots[1:]]

    if molecule in {"bef", "beh", "cn", "co+"}:
        return roots

    match = re.search(r"Reference symmetry = (\S+)", text)
    refsym = match.group(1) if match else reference[molecule]
    return [[multiply(refsym, label), energy] for label, energy in roots]


def linear_states(roots, molecule):
    groups = []
    for _, energy in roots:
        if not groups or abs(energy - groups[-1][0]) > 1e-4:
            groups.append([energy])
        else:
            groups[-1].append(energy)
    pi = [sum(group) / len(group) for group in groups if len(group) >= 2]
    if molecule == "beh":
        return {"Pi(1)": pi[0], "Pi(2)": pi[1]}
    sigma = next(group[0] for group in groups[1:] if len(group) == 1)
    return {"Pi": pi[0], "Sigma+": sigma}


def ch3_states(roots):
    pairs = []
    used = set()
    unknown = [energy for sym, energy in roots if sym == "???"]
    for i in range(0, len(unknown), 2):
        if i + 1 < len(unknown) and abs(unknown[i] - unknown[i + 1]) < 0.05:
            pairs.append((unknown[i] + unknown[i + 1]) / 2)
    for i, (sym_i, energy_i) in enumerate(roots):
        if i in used or sym_i not in {"A1", "B1"}:
            continue
        other = "B1" if sym_i == "A1" else "A1"
        candidates = [(abs(energy_i - energy_j), j, energy_j)
                      for j, (sym_j, energy_j) in enumerate(roots)
                      if j not in used and j != i and sym_j == other
                      and abs(energy_i - energy_j) < 0.05]
        if candidates:
            _, j, energy_j = min(candidates)
            used.update({i, j})
            pairs.append((energy_i + energy_j) / 2)
    pairs.sort()
    a1 = min(energy for i, (sym, energy) in enumerate(roots)
             if sym == "A1" and i not in used)
    b2 = min(energy for sym, energy in roots if sym == "B2")
    return {"A1'": a1, "E'(1)": pairs[0], "E'(2)": pairs[1], "A2''": b2}


def assign(method, xc, molecule):
    roots = read_roots(method, xc, molecule)
    if molecule in {"bef", "beh", "cn", "co+"}:
        return linear_states(roots, molecule)
    if molecule == "ch3":
        return ch3_states(roots)

    values = {}
    count = {}
    for state, _ in benchmarks[molecule]:
        symmetry = state.split("(")[0]
        index = count.get(symmetry, 0)
        energies = [energy for sym, energy in roots if sym == symmetry]
        if index >= len(energies):
            raise RuntimeError(f"Missing state: {xc} {method} {molecule} {state}")
        values[state] = energies[index]
        count[symmetry] = index + 1
    return values


rows = []
for xc in xcs:
    calculated = {method: {molecule: assign(method, xc, molecule)
                           for molecule in benchmarks} for method in methods}
    for molecule, states in benchmarks.items():
        if molecule == "ch3":
            assignment = "D3h_to_C2v"
        elif molecule in {"bef", "beh", "cn", "co+"}:
            assignment = "degenerate_pair_and_energy_order"
        elif molecule in {"allyl", "vinyl"}:
            assignment = "symmetry_and_energy_order"
        else:
            assignment = "symmetry"
        for state, tbe in states:
            row = {"functional": xc, "molecule": molecule, "state": state,
                   "tbe_ev": tbe, "assignment": assignment}
            for method in methods:
                energy = calculated[method][molecule][state]
                row[f"{method}_ev"] = energy
                row[f"{method}_error_ev"] = energy - tbe
            rows.append(row)

fields = ["functional", "molecule", "state", "tbe_ev", "assignment",
          "tda_ev", "tda_error_ev", "sftda_ev", "sftda_error_ev",
          "nttda_ev", "nttda_error_ev"]
with open("comparison.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: f"{row[key]:.5f}" if isinstance(row[key], float)
                         else row[key] for key in fields})

print(f"Wrote comparison.csv with {len(rows)} rows")

with open("error_summary.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["functional", "method", "n", "mse_ev", "mae_ev", "rmse_ev", "max_abs_error_ev"])
    for xc in xcs:
        xc_rows = [row for row in rows if row["functional"] == xc]
        for method in methods:
            errors = [row[f"{method}_error_ev"] for row in xc_rows]
            writer.writerow([xc, method, len(errors),
                             f"{sum(errors) / len(errors):.5f}",
                             f"{sum(abs(error) for error in errors) / len(errors):.5f}",
                             f"{math.sqrt(sum(error ** 2 for error in errors) / len(errors)):.5f}",
                             f"{max(abs(error) for error in errors):.5f}"])

print("Wrote error_summary.csv")
