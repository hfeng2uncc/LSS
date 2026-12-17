# PLPL

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Title** - Local sheaf spectal analysis for protein–ligand binding energies.

**Authors** - Jian Liu and Hongsong Feng

---

## Introduction

Developing informative molecular representations of protein--ligand interactions is essential for accurate binding affinity prediction and remains a challenging problem in structure-based drug discovery. In this work, we develop a mathematical framework, termed the persistent local path Laplacian (PLPL), that constructs local path complexes from directed molecular graphs across multiple distance thresholds, allowing localized and directional structural relationships to be characterized through spectral information. The resulting multiscale descriptors encode structural and chemical characteristics of protein--ligand interactions and are integrated with machine learning algorithms for binding affinity prediction. We systematically evaluate PLPL on six benchmark datasets, where it achieves strong predictive performance that is competitive with or superior to existing approaches, demonstrating the effectiveness of local path spectral representations for protein--ligand binding affinity prediction and highlighting their potential for broader applications in structure-based molecular learning.

> **Keywords**: persistent local path Laplacian, protein–ligand binding, topological data analysis, machine learning.

---

## Model Architecture

The diagram shows how persistent local path Laplacian features are used to predict protein–ligand binding affinity.

![Model Architecture](concept.png)

<!-- The [paper](https://arxiv.org/abs/2603.21503) describes the architecture and its components in more detail. -->

---

## Persistent local path spectral features for a protein-ligand complex

Use Python 3.10 or later and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python extract_features.py --pdb 1a99
```

The program reads `1a99_protein.pdb` and `1a99_ligand.mol2` from the
`1a99/` subdirectory or directly from the current directory. Set `--data-dir` to point to another PDBbind root. Outputs go to `1a99_features/` by default.

The element-pair extractor in `pair_features.py` pairs protein C, N, O, S with ligand C, N, O, S, P, F, Cl, Br, I. Each of the 36 groups forms its own graph. For every group, the protein pocket includes atoms within 12 Å of any ligand atom.

The nine default thresholds span 2 to 6 Å in 0.5 Å increments. Edges can connect atoms within or across the two partners. Different elements are oriented by elemental electronegativity. Equal elements use the original bond-environment scores, with bidirectional edges for equal scores. Use `--radii` to set the threshold list.

The program evaluates local path Laplacian spectra separately at each threshold. For L0 and L1, the program computes nine per-atom spectral statistics and pools them by sum and mean separately for protein and ligand. This gives 72 features per group per threshold and **23,328 features per complex** with the default settings. Missing groups retain their all-zero feature blocks. Column order follows the original pipeline.


The output directory contains `features.csv` with one data row, `features.npz` with `ids`, `X`, and `names`, and `metadata.json` with the extraction settings. With the defaults, `X` has shape `(1, 23328)`. Use `--output` to change the output directory.