"""Bit-identity check for the MPI build of lidmas_gkp.

    python examples/thesis/mpi_identity.py REFERENCE_BINARY MPI_BINARY OUT_DIR

REFERENCE_BINARY is a build without MPI (or an earlier release); MPI_BINARY is
built with -DLIDMAS_WITH_MPI=ON. For all three noise models, the failure counts
of the MPI build under 1, 2, 3, 4 and 7 ranks with 1 or 3 threads each must equal
those of the reference on 4 threads. Shot counts are not multiples of the block
size, so the last block is partial and ranks receive unequal numbers of blocks.
Exits with status 1 on any mismatch.
"""
import csv, os, subprocess, sys

base, mpi, outdir = sys.argv[1:4]
os.makedirs(outdir, exist_ok=True)
cases = {
    "code_capacity": "--noise=code_capacity --d=5,9 --sigma=0.50,0.56 --shots=10333 --decoder=analog --seed=11",
    "phenomenological": "--noise=phenomenological --d=5,7 --sigma=0.40,0.46 --shots=3333 --seed=12",
    "circuit_level": "--noise=circuit_level --d=3,5 --sigma-gkp=0.19 --shots=1111 --seed=13",
}


def counts(path):
    rows = list(csv.DictReader(open(path)))
    keys = [k for k in ("fail_x", "fail_z", "nonconv") if k in rows[0]]
    return tuple(tuple(r[k] for k in keys) for r in rows)


def run(cmd, out):
    subprocess.run(cmd + [f"--out={out}"], check=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    return counts(out)


bad = 0
for name, args in cases.items():
    a = args.split()
    ref = run([base] + a + ["--threads=4"], f"{outdir}/{name}-base.csv")
    print(f"{name}: reference (4 threads) {ref}")
    for np_ in (1, 2, 3, 4, 7):
        for t in (1, 3):
            got = run(["mpirun", "--oversubscribe", "-np", str(np_), mpi] + a + [f"--threads={t}"],
                      f"{outdir}/{name}-r{np_}-t{t}.csv")
            ok = got == ref
            bad += not ok
            print(f"  ranks={np_} threads={t}: {'same' if ok else 'DIFF ' + str(got)}")
print("ALL IDENTICAL" if bad == 0 else f"{bad} MISMATCHES")
sys.exit(1 if bad else 0)
