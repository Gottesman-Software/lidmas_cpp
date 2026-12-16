"""Print the lidmas_gkp commands that regenerate the CSV files in results/engine.

Each CSV row records its distance, sigma, decoder, inner code, noise model,
shots and seed.  lidmas_gkp seeds every block of shots from (seed, d, index of
sigma in the --sigma list, block), so a point is reproduced exactly, for any
number of threads, when it is rerun with the same sigma list.  The commands
below therefore group the rows of each file by distance and pass the sigma
values in file order.

Usage:  python engine_commands.py [ENGINE] [OUT_DIR]   (prints one command per line)
"""
import csv
import glob
import os
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = sys.argv[1] if len(sys.argv) > 1 else "./build-thesis/lidmas_gkp"
OUT = sys.argv[2] if len(sys.argv) > 2 else "regenerated"


def fmt(x):
    return str(x).strip()


def commands(path):
    rows = list(csv.DictReader(open(path)))
    name = os.path.splitext(os.path.basename(path))[0]
    groups = OrderedDict()
    for r in rows:
        key = (r["d"], r["shots"], r["seed"], r["decoder"], r.get("inner", ""), r.get("noise", ""),
               r.get("corr_first", ""), r.get("algo", "mwpm"), r.get("anc_ratio", ""),
               r.get("rounds", ""))
        groups.setdefault(key, []).append(r)
    out = []
    for i, (key, rs) in enumerate(groups.items()):
        d, shots, seed, dec, inner, noise, cf, algo, anc, rounds = key
        a = [ENGINE]
        if noise == "phenomenological":
            a.append("--noise=phenomenological")
            if rounds and rounds != d:
                a.append(f"--rounds={rounds}")
            sm = {fmt(r["sigma_meas"]) for r in rs if r.get("sigma_meas")}
            if sm and sm != {fmt(r["sigma"]) for r in rs}:
                a.append("--sigma-meas=" + ",".join(fmt(r["sigma_meas"]) for r in rs))
        if inner:
            a.append(f"--inner={inner}")
        a += [f"--d={d}", "--sigma=" + ",".join(fmt(r["sigma"]) for r in rs), f"--shots={shots}",
              f"--decoder={dec}", f"--seed={seed}"]
        if dec == "correlated" and cf:
            a.append(f"--corr-first={cf}")
        if algo and algo != "mwpm":
            a.append(f"--algo={algo}")
        if anc and float(anc) > 0:
            a.append(f"--anc-ratio={fmt(anc)}")
        suffix = "" if len(groups) == 1 else f"_part{i + 1}"
        a.append(f"--out={OUT}/{name}{suffix}.csv")
        out.append(" ".join(a))
    return out


def main():
    print(f"mkdir -p {OUT}")
    for path in sorted(glob.glob(os.path.join(HERE, "results", "engine", "*.csv"))):
        name = os.path.basename(path)
        if name.startswith("diag_pass_order"):
            print(f"# {name}: pass-order diagnostic with several --corr-first/--corr-passes settings; see README")
            continue
        print(f"# {name}")
        for c in commands(path):
            print(c)


if __name__ == "__main__":
    main()
