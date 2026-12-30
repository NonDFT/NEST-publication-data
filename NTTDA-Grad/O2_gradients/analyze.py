"""Print the 36 rows of main-text Table 1 and write them to CSV."""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FUNCTIONALS = ("SVWN", "BLYP", "B3LYP", "TPSS")
TERMS = {
    -1: (("1Delta_g", (1, 2)), ("1Sigma_g+", (3,)), ("1Sigma_u-", (4,))),
    0: (("3Sigma_g-", (1,)), ("3Pi_g", (2, 3)), ("3Delta_u", (4, 5))),
    1: (("5Sigma_u-", (1,)), ("5Pi_g", (2, 3)), ("5Sigma_g-", (4,))),
}


def table_terms(xc, ds):
    if xc == "SVWN" and ds == 0:
        return (*TERMS[0][:2], ("3Delta_u", (5, 6)))
    return TERMS[ds]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, default=HERE / "results/table1_oxygen.csv")
    args = parser.parse_args()
    fields = ("term", "functional", "deltaS", "roots", "omega_eV",
              "analytic_Eh_bohr", "numeric_Eh_bohr", "signed_difference_Eh_bohr")
    print(f"{'Term':<12} {'Functional':<11} {'omega/eV':>10} "
          f"{'Analytic':>12} {'FD':>12} {'Difference':>12}")
    if all((args.input / f"{xc}.json").exists() for xc in FUNCTIONALS):
        runs = {}
        for xc in FUNCTIONALS:
            rows = json.loads((args.input / f"{xc}.json").read_text())["rows"]
            runs[xc] = {(row["deltaS"], tuple(row["roots"])): row for row in rows}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for ds, terms in TERMS.items():
                for term, _ in terms:
                    for xc in FUNCTIONALS:
                        roots = dict(table_terms(xc, ds))[term]
                        row = runs[xc][ds, roots]
                        fd = next(entry for entry in row["finite_differences"] if entry["step_bohr"] == 0.0005)
                        omega, analytic = row["omega_ev"], row["analytic"]
                        numerical, delta = fd["numerical"], fd["signed_difference"]
                        writer.writerow((term, xc, ds, "/".join(map(str, roots)), omega, analytic, numerical, delta))
                        print(f"{term:<12} {xc:<11} {omega:10.4f} {analytic:12.7f} {numerical:12.7f} {delta:12.2e}")
    else:
        csv_path = args.input if args.input.is_file() else args.input / "table1_oxygen.csv"
        with csv_path.open() as stream:
            for row in csv.DictReader(stream):
                print(f"{row['term']:<12} {row['functional']:<11} {float(row['omega_eV']):10.4f} "
                      f"{float(row['analytic_Eh_bohr']):12.7f} {float(row['numeric_Eh_bohr']):12.7f} "
                      f"{float(row['signed_difference_Eh_bohr']):12.2e}")


if __name__ == "__main__":
    main()
