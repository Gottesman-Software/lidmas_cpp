# First exercise: watch an error-correcting code start to work

**Time:** about 10 minutes. **You need:** basic Python, and to know what a qubit is.

In this exercise you simulate a quantum error-correcting code, make it bigger, and find the noise level where a bigger code stops helping. That level is called the *threshold*. Then you give the decoder more information and watch the threshold move.

## 1. Install (1 minute)

The easiest place to run this is Linux with Python 3.9 to 3.12, where a ready-made package is used. A free [Google Colab](https://colab.research.google.com) notebook is also Linux. In a notebook, put `!` in front of each command.

```bash
python -m pip install "lidmas[gkp]"
```

On other systems, or with a newer Python, pip builds LiDMaS+ from source. That needs a C++20 compiler and takes longer.

## 2. Run your first simulation (1 minute)

```bash
python -m lidmas.gkp_reference --d=3 --sigma=0.5 --shots=5000 --seed=1 --out=first.csv
```

You should see:

```text
d=3 sigma=0.5000 (3.01 dB) LER_X=0.0982 LER_Z=0.1012
```

What the line means:

- `d=3` is the code distance, which is the size of the code. Bigger codes use more qubits.
- `sigma=0.5` is the noise. Each qubit here is a GKP qubit, stored in an oscillator, and noise shifts it by a random amount of about this size.
- `LER_X` and `LER_Z` are logical error rates: how often the whole code ended with the wrong answer, for the two kinds of error. Here, about 10 times in 100.

## 3. Make the code bigger (2 minutes)

Now run three sizes at five noise levels:

```bash
python -m lidmas.gkp_reference --d=3,5,7 --sigma=0.48:0.64:0.04 --shots=5000 --decoder=hard --seed=1 --out=hard.csv
```

Compare `d=3` with `d=7` at the lowest noise, 0.48. Then compare them at the highest, 0.64.

**Question 1.** When does a bigger code help, and when does it make things worse?

## 4. Give the decoder more information (2 minutes)

The `hard` decoder treats every qubit as equally reliable. The `analog` decoder also looks at how close each measurement was to the edge between two answers, and trusts the unclear ones less.

```bash
python -m lidmas.gkp_reference --d=3,5,7 --sigma=0.48:0.64:0.04 --shots=5000 --decoder=analog --seed=1 --out=analog.csv
```

This run takes up to a minute or so and prints nothing until the end.

## 5. Plot both (2 minutes)

Save this as `plot.py` and run `python plot.py`, or paste it into a notebook cell:

```python
import csv
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, name in zip(axes, ["hard", "analog"]):
    with open(f"{name}.csv") as f:
        rows = list(csv.DictReader(f))
    for d in ["3", "5", "7"]:
        points = [(float(r["sigma"]), float(r["ler_mean"])) for r in rows if r["d"] == d]
        ax.semilogy(*zip(*points), marker="o", label=f"d = {d}")
    ax.set_title(f"{name} decoder")
    ax.set_xlabel("noise, sigma")
axes[0].set_ylabel("logical error rate")
axes[0].legend()
fig.tight_layout()
fig.savefig("threshold.png", dpi=150)
```

The lines for the three sizes cross in each picture. The crossing is the threshold.

**Question 2.** Roughly where do the lines cross for each decoder?

**Question 3.** At noise 0.48 and `d=7`, how many times fewer errors does the analog decoder make?

## Check your answers

Average of `LER_X` and `LER_Z`, with the commands above:

| Decoder | Distance | 0.48 | 0.52 | 0.56 | 0.60 | 0.64 |
|---|---|---|---|---|---|---|
| hard | 3 | 0.077 | 0.128 | 0.187 | 0.242 | 0.290 |
| hard | 5 | 0.051 | 0.108 | 0.182 | 0.251 | 0.344 |
| hard | 7 | 0.037 | 0.100 | 0.189 | 0.290 | 0.368 |
| analog | 3 | 0.022 | 0.052 | 0.096 | 0.147 | 0.206 |
| analog | 5 | 0.008 | 0.030 | 0.074 | 0.144 | 0.240 |
| analog | 7 | 0.003 | 0.015 | 0.062 | 0.141 | 0.263 |

1. At 0.48 the biggest code makes the fewest errors. At 0.64 it makes the most. A bigger code only helps when the noise is below the threshold.
2. Hard: about 0.56. Analog: about 0.60. Small codes and few shots only give a rough value. With larger codes and many more shots, LiDMaS+ gets 0.5435 (hard) and 0.6025 (analog).
3. About 11 times fewer: 0.0034 against 0.0372.

The same seed gives the same numbers. Change `--seed=1` to `--seed=2` and they move a little, because only 5,000 shots were run. That is why every rate in the CSV file comes with a 95% range (`ler_x_lo` and `ler_x_hi`).

## What next

- **Try it:** add `9` to `--d`. Does the crossing stay in the same place?
- **See it:** [LiDMaS+ Studio](https://gottesman-software.github.io/lidmas_cpp/studio/) draws single shots in your browser.
- **Help out:** look at the issues marked [good first issue](https://github.com/Gottesman-Software/lidmas_cpp/labels/good%20first%20issue).
