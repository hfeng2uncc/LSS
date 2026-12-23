# Protein–ligand complex PLSL features

`src/persistent_local_sheaf_features.py` generates persistent local sheaf
Laplacian (PLSL) descriptors for protein–ligand complexes. The single-complex
command uses local PDBbind structures and runs with Python 3.10 or newer.

## Installation

```bash
python -m pip install -r requirements.txt
```

The feature generator is self-contained apart from these Python dependencies.
The example below uses the bundled PDBbind-v2013 complex `2r58`.

## Generate features for one complex

The generator reads the following two files for the bundled example.

```text
examples/
└── 2r58/
    ├── 2r58_protein.pdb
    └── 2r58_ligand.mol2
```

```bash
python src/persistent_local_sheaf_features.py 2r58 \
    --structures ./examples --output ./features/2r58
```

This example computes degrees 0 and 1 up to the default upper bound of 8 Å.
Use `--upper` to change the bound and
`--degree 0`, `--degree 1`, or `--degree 2`. For example, to compute degree
2 with an 8 Å filtration upper bound, run the following command.

```bash
python src/persistent_local_sheaf_features.py 2r58 \
    --structures ./examples \
    --output ./features/2r58_upper_8 \
    --degree 2 --upper 8
```

The generator retains protein heavy atoms within 12 Å of the ligand and
uses unit atom weights, inverse-distance pair weights, and a Vietoris–Rips
filtration sampled every 0.5 Å starting at 2 Å. The default upper bound is
8 Å. The descriptors aggregate nine local spectral statistics with a sum
and a mean, separately for protein and ligand atoms in each of the 40
element pairs.

## Output

Each requested degree has an output folder such as `L1/` containing
`2r58.npz` and `schema.json`. The `element` array has shape
`(4, 10, 2, 2, 13, 9)` at the default upper bound, giving 18,720 features
per degree. The axes represent protein element, ligand element, molecular
side, aggregation, filtration threshold, and spectral statistic, in that
order. The schema records the labels and values for these axes. Previously
generated files with a matching schema are reused.

```python
import numpy as np

with np.load("features/2r58/L1/2r58.npz", allow_pickle=False) as output:
    vector = output["element"].ravel()
```
