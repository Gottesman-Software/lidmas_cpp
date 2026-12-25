# Reproducibility and Citation

## Reproducibility

LiDMaS+ is designed for deterministic reruns:

- explicit seed control in CLI,
- deterministic per-trial seed mixing,
- scripted workflows under `examples/`,
- centralized artifact outputs in `examples/results/`.

For quick CI/local validation:

```bash
lidmas --smoke
```

If installed from source only, use `./build/lidmas --smoke`.

## Validation checklist

1. Build from a clean checkout.
2. Run `--smoke`.
3. Run one full sweep (`pauli` or `hybrid`) with fixed `--seed`.
4. Confirm CSV schema and CI fields are present.
5. (Optional) run matching example script and compare generated figure + CSV paths.

## Citation

If you use LiDMaS+ in academic work, cite the software release used for experiments (tag + commit hash). If a JOSS/arXiv record exists for your version, cite that record directly.

## PyPI package

- Package name: `lidmas`
- Install: `python -m pip install --upgrade lidmas`
- Check installed version:

```bash
python -c "import importlib.metadata as m; print(m.version('lidmas'))"
```

Citation metadata is in `CITATION.cff` (GitHub shows it under "Cite this
repository"). Suggested software citation:

```text
Wayo, D. D. K. (2026). LiDMaS+ (Version 1.4.2) [Computer software].
Zenodo. https://doi.org/10.5281/zenodo.25626993
```

Each release has its own Zenodo version DOI (for v1.4.2,
`10.5281/zenodo.25626993`); the concept DOI `10.5281/zenodo.24978249`
covers all versions and resolves to the latest one. Cite the version DOI
of the release you used.

## License

LiDMaS+ is released under the MIT License. See `LICENSE`.
