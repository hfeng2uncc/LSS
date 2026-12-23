"""Generate atom-aggregated local sheaf spectra across a Rips filtration."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import tempfile
from time import perf_counter

from Bio.PDB import PDBParser
import numpy as np
from scipy.linalg import eigvalsh
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist, pdist, squareform

ROOT = Path(__file__).resolve().parents[1]
PROTEIN_ELEMENTS = ("C", "N", "O", "S")
LIGAND_ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H")
LIGAND_GROUPS = (
    ("C",), ("N",), ("O",), ("S",), ("C", "N"), ("C", "O"), ("C", "S"),
    ("N", "O"), ("N", "S"), ("O", "S"), ("N", "P"), ("F", "Cl", "Br", "I"),
    ("C", "O", "N", "S", "F", "P", "Cl", "Br", "I"),
)
ATOM_FEATURES = (
    "betti_number", "spectral_gap", "positive_sum", "positive_mean",
    "positive_median", "positive_std", "positive_var", "positive_max",
    "positive_square_sum",
)
REDUCTIONS = ("sum", "mean")
DEGREES = (0, 1)


def read_cloud(directory, pdb_id):
    structure = PDBParser(QUIET=True).get_structure(
        pdb_id, directory / f"{pdb_id}_protein.pdb"
    )
    protein = [
        (atom.coord, atom.element)
        for residue in next(structure.get_models()).get_residues()
        if residue.id[0] == " "
        for atom in residue if atom.element != "H"
    ]
    ligand_xyz, ligand_elements = read_ligand(directory, pdb_id)
    if not protein:
        raise ValueError(f"{pdb_id}: empty protein")
    protein_xyz, elements = zip(*protein)
    protein_xyz = np.array(protein_xyz, dtype=float)
    if not np.isfinite(protein_xyz).all():
        raise ValueError(f"{pdb_id}: nonfinite protein coordinates")
    pocket = cdist(protein_xyz, ligand_xyz).min(axis=1) <= 12
    return protein_xyz[pocket], np.array(elements)[pocket], ligand_xyz, ligand_elements


def read_ligand(directory, pdb_id, *, with_charges=False):
    ligand = []
    charges = []
    ligand_file = directory / f"{pdb_id}_ligand.mol2"
    in_atoms = False
    with ligand_file.open() as stream:
        for line in stream:
            if line.startswith("@<TRIPOS>"):
                if in_atoms:
                    break
                in_atoms = line.strip() == "@<TRIPOS>ATOM"
            elif in_atoms and line.strip() and not line.lstrip().startswith("#"):
                fields = line.split()
                ligand.append((tuple(map(float, fields[2:5])), fields[5].split(".")[0].title()))
                if with_charges:
                    if len(fields) < 9:
                        raise ValueError(f"{ligand_file}: missing partial charge")
                    charges.append(float(fields[8]))
    if not ligand:
        raise ValueError(f"{pdb_id}: empty ligand")
    ligand_xyz, ligand_elements = zip(*ligand)
    ligand_xyz = np.array(ligand_xyz)
    if not np.isfinite(ligand_xyz).all():
        raise ValueError(f"{pdb_id}: nonfinite ligand coordinates")
    if with_charges:
        charges = np.asarray(charges)
        if not np.isfinite(charges).all():
            raise ValueError(f"{pdb_id}: nonfinite ligand charges")
        return ligand_xyz, np.array(ligand_elements), charges
    return ligand_xyz, np.array(ligand_elements)


def describe(betti, positive):
    values = np.zeros(len(ATOM_FEATURES))
    values[0] = betti
    if positive.size:
        variance = positive.var()
        values[1:] = (
            positive[0], positive.sum(), positive.mean(), np.median(positive),
            np.sqrt(variance), variance, positive[-1], positive @ positive,
        )
    return values


def atom_features(distances, weights, center, scales, degrees=DEGREES):
    """Use D0[j]=w(v,j) and D1[(i,j),:]=w(i,j)*[-w(v,j), w(v,i)]."""
    neighbors = np.flatnonzero((distances[center] <= scales[-1]) & (distances[center] > 0))
    neighbors = neighbors[np.argsort(distances[center, neighbors], kind="stable")]
    radii = distances[center, neighbors]
    if degrees == (0,):
        cumulative = np.concatenate(([0.0], np.cumsum(weights[center, neighbors] ** 2)))
        eigenvalues = cumulative[np.searchsorted(radii, scales, side="right")]
        return np.array([[describe(int(value == 0), np.array([value]) if value else np.empty(0))
                          for value in eigenvalues]])
    local_edges = distances[np.ix_(neighbors, neighbors)]
    local_weights = weights[np.ix_(neighbors, neighbors)]
    result = np.empty((len(degrees), len(scales), len(ATOM_FEATURES)))
    previous = None
    for step, scale in enumerate(scales):
        n = np.searchsorted(radii, scale, side="right")
        if n == 0:
            result[:, step] = [describe(int(degree == 0), np.empty(0)) for degree in degrees]
            continue
        edges = (local_edges[:n, :n] <= scale) & (local_edges[:n, :n] > 0)
        signature = (n, np.count_nonzero(edges))
        if signature != previous:
            w = weights[center, neighbors[:n]]
            w2 = w * w
            squared_pairs = (local_weights[:n, :n] ** 2) * edges
            outer = np.outer(w, w)
            laplacian = outer * (1 - squared_pairs)
            laplacian.flat[::n + 1] += squared_pairs @ w2
            # One null direction per connected component of D1. The
            # augmentation removes one of those directions.
            betti = connected_components(edges, directed=False, return_labels=False) - 1
            spectrum = np.linalg.eigvalsh(laplacian)[betti:]
            if spectrum[0] <= n * np.finfo(float).eps * spectrum[-1]:
                i, j = np.nonzero(np.triu(edges, 1))
                stacked = np.zeros((1 + len(i), n))
                stacked[0] = w
                rows = np.arange(1, len(stacked))
                stacked[rows, i] = -w[j] * local_weights[i, j]
                stacked[rows, j] = w[i] * local_weights[i, j]
                spectrum = np.linalg.svd(stacked, compute_uv=False)[:n - betti][::-1] ** 2
                if spectrum[0] <= 0:
                    raise FloatingPointError("Cannot resolve the L1 spectral gap")
            l1 = describe(betti, spectrum)
            current = (l1,) if degrees == (1,) else (describe(0, np.array([w2.sum()])), l1)
            previous = signature
        result[:, step] = current
    return result


def cloud_features(xyz, scales, degrees=DEGREES):
    # Keep atom multiplicity for aggregation and merge coincident vertices as
    # in local_sheaf_laplacian.py. The scalar attributes are all equal.
    xyz, inverse = np.unique(xyz, axis=0, return_inverse=True)
    distances = squareform(pdist(xyz)) if len(xyz) > 1 else np.zeros((1, 1))
    weights = np.divide(1, distances, out=np.zeros_like(distances), where=distances > 0)
    local = np.array([atom_features(distances, weights, i, scales, degrees)
                      for i in range(len(xyz))])
    return local[inverse]


def link_edge_spectrum(edges, center_weights, pair_weights):
    """Spectrum of the weighted Hodge Laplacian on edges of the augmented link."""
    u, v = np.nonzero(np.triu(edges, 1))
    edge_count = len(u)
    if not edge_count:
        return 0, np.empty(0)

    size = len(edges)
    edge_indices = np.full((size, size), -1, dtype=int)
    edge_indices[u, v] = np.arange(edge_count)
    lower = csr_matrix((
        (pair_weights[u, v, None] * np.column_stack((-center_weights[v], center_weights[u]))).ravel(),
        np.column_stack((u, v)).ravel(),
        np.arange(edge_count + 1) * 2,
    ), shape=(edge_count, size))

    # Each triangle has one smallest vertex a and a unique opposite edge (b,c).
    triangles = []
    for a in range(size):
        neighbors = np.flatnonzero(edges[a, a + 1:]) + a + 1
        b, c = np.nonzero(np.triu(edges[np.ix_(neighbors, neighbors)], 1))
        if len(b):
            triangles.append(np.column_stack((np.full(len(b), a), neighbors[b], neighbors[c])))
    if triangles:
        a, b, c = np.concatenate(triangles).T
        indices = np.column_stack((edge_indices[b, c], edge_indices[a, c], edge_indices[a, b]))
        data = np.column_stack((
            center_weights[a] * pair_weights[a, b] * pair_weights[a, c],
            -center_weights[b] * pair_weights[a, b] * pair_weights[b, c],
            center_weights[c] * pair_weights[a, c] * pair_weights[b, c],
        ))
        upper = csr_matrix((data.ravel(), indices.ravel(), np.arange(len(a) + 1) * 3),
                           shape=(len(a), edge_count))
    else:
        upper = csr_matrix((0, edge_count))
    stacked = vstack((lower.T, upper), format="csr")
    eigenvalues = eigvalsh((stacked.T @ stacked).toarray(), driver="evd")
    tolerance = edge_count * np.finfo(float).eps * eigenvalues[-1]
    zeros = np.searchsorted(eigenvalues, tolerance, side="right")
    # Resolve numerically ambiguous rank using the equivalent unweighted complex,
    # then recover small positive values from the weighted coboundaries.
    if np.any((eigenvalues > tolerance / 8) & (eigenvalues <= 8 * tolerance)):
        signs = stacked.sign()
        reference = eigvalsh((signs.T @ signs).toarray(), driver="evd")
        zeros = np.searchsorted(reference, edge_count * np.finfo(float).eps * reference[-1],
                                side="right")
        if zeros < edge_count and eigenvalues[zeros] <= tolerance:
            singular = np.linalg.svd(stacked.toarray(), compute_uv=False)
            eigenvalues[zeros:] = singular[:edge_count - zeros][::-1] ** 2
    return zeros, eigenvalues[zeros:]


def cloud_l2_features(xyz, scales):
    xyz, inverse = np.unique(xyz, axis=0, return_inverse=True)
    distances = squareform(pdist(xyz))
    weights = np.divide(1, distances, out=np.zeros_like(distances), where=distances > 0)
    local = np.zeros((len(xyz), 1, len(scales), len(ATOM_FEATURES)))
    for center, radii in enumerate(distances):
        neighbors = np.flatnonzero((radii > 0) & (radii <= scales[-1]))
        local_distances = distances[np.ix_(neighbors, neighbors)]
        local_weights = weights[np.ix_(neighbors, neighbors)]
        births = np.maximum(local_distances, np.maximum.outer(radii[neighbors], radii[neighbors]))
        previous = -1
        for step, scale in enumerate(scales):
            edges = (births <= scale) & (local_distances > 0)
            count = np.count_nonzero(edges)
            if count != previous:
                included = np.flatnonzero(edges.any(axis=1))
                indices = np.ix_(included, included)
                current = describe(*link_edge_spectrum(
                    edges[indices], weights[center, neighbors[included]], local_weights[indices],
                ))
                previous = count
            local[center, 0, step] = current
    return local[inverse]


def group_features(protein, ligand, scales, cloud_spectra=cloud_features):
    local = cloud_spectra(np.concatenate((protein, ligand)), scales)
    return np.array([
        [getattr(np, reduction)(atoms, axis=0) for reduction in REDUCTIONS]
        for atoms in (local[:len(protein)], local[len(protein):])
    ])


def ligand_features(directory, pdb_id, scales, degrees=DEGREES):
    xyz, elements = read_ligand(directory, pdb_id)
    return ligand_features_from_atoms(xyz, elements, scales, degrees)


def ligand_features_from_atoms(xyz, elements, scales, degrees=DEGREES):
    supported = np.isin(elements, LIGAND_ELEMENTS)
    xyz, elements = xyz[supported], elements[supported]
    features = np.zeros((len(LIGAND_GROUPS), len(REDUCTIONS), len(degrees),
                         len(scales), len(ATOM_FEATURES)))
    if len(xyz):
        local = (cloud_l2_features(xyz, scales) if degrees == (2,)
                 else cloud_features(xyz, scales, degrees))
        for index, group in enumerate(LIGAND_GROUPS):
            atoms = local[np.isin(elements, group)]
            if len(atoms):
                features[index] = [getattr(np, reduction)(atoms, axis=0)
                                   for reduction in REDUCTIONS]
    return features


def save_degree(path, features):
    stream = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.savez_compressed(stream, element=features)
        path.hardlink_to(temporary)
    except FileExistsError:
        pass
    finally:
        temporary.unlink(missing_ok=True)


def generate(job):
    pdb_id, structures, output, scales, ligand_only, degrees = job
    paths = {degree: output / f"L{degree}" / f"{pdb_id}.npz" for degree in degrees}
    missing = [degree for degree, path in paths.items() if not path.exists()]
    if not missing:
        return pdb_id
    features = (ligand_features if ligand_only else complex_features)(
        structures / pdb_id, pdb_id, scales, degrees
    )
    for degree in missing:
        save_degree(paths[degree], np.take(features, degrees.index(degree), axis=-3))
    return pdb_id


def complex_features(directory, pdb_id, scales, degrees=DEGREES):
    cloud = read_cloud(directory, pdb_id)
    return complex_features_from_atoms(*cloud, scales, degrees)


def complex_features_from_atoms(p_xyz, p_element, l_xyz, l_element, scales, degrees=DEGREES):
    ligand_groups = [l_xyz[l_element == element] for element in LIGAND_ELEMENTS]
    features = np.zeros((len(PROTEIN_ELEMENTS), len(LIGAND_ELEMENTS), 2,
                         len(REDUCTIONS), len(degrees), len(scales), len(ATOM_FEATURES)))
    def cloud_spectra(xyz, thresholds):
        if degrees == (2,):
            return cloud_l2_features(xyz, thresholds)
        return cloud_features(xyz, thresholds, degrees)
    for i, element in enumerate(PROTEIN_ELEMENTS):
        protein = p_xyz[p_element == element]
        for j, ligand in enumerate(ligand_groups):
            if len(protein) and len(ligand):
                features[i, j] = group_features(protein, ligand, scales, cloud_spectra)
    return features


def generate_report(job):
    start = perf_counter()
    try:
        pdb_id, _, output, _, _, degrees = job
        if all((output / f"L{degree}" / f"{pdb_id}.npz").exists() for degree in degrees):
            return pdb_id, None, None
        return generate(job), None, perf_counter() - start
    except Exception as error:
        return job[0], f"{type(error).__name__}: {error}", perf_counter() - start


def measure_ligand(job):
    pdb_id, structures, _, scales, _, degrees = job
    start = perf_counter()
    try:
        features = ligand_features(structures / pdb_id, pdb_id, scales, degrees)
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite ligand features")
        return pdb_id, None, perf_counter() - start
    except Exception as error:
        return pdb_id, f"{type(error).__name__}: {error}", perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb_id", nargs="?", metavar="PDB_ID",
                        help="Generate features for one locally available PDBbind complex")
    parser.add_argument("--dataset", choices=("v2007", "v2013", "v2016"), default="v2007")
    parser.add_argument("--split", choices=("all", "core", "refine"), default="all")
    parser.add_argument("--structures", type=Path,
                        help="Structure directory (default for PDB_ID: repository examples/)")
    parser.add_argument("--output", type=Path,
                        help="Output directory (default: ./results/<PDB_ID or dataset>)")
    parser.add_argument("--ids", nargs="+", help="Explicit PDB IDs instead of the split list")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--upper", type=int, choices=range(2, 11), default=8,
                        help="Upper Rips distance threshold in angstroms (default: 8)")
    parser.add_argument("--timings", type=Path, help="Write per-molecule elapsed times to a new CSV")
    degree_mode = parser.add_mutually_exclusive_group()
    degree_mode.add_argument("--l2-only", action="store_true", help="Compute only local degree two")
    degree_mode.add_argument("--degree", type=int, choices=(0, 1, 2))
    parser.add_argument("--timing-only", action="store_true",
                        help="Time ligand feature computation without writing feature arrays")
    parser.add_argument("--ligand-only", action="store_true",
                        help="Compute features for the 13 ligand atom groups")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.timing_only and not (args.ligand_only and args.timings):
        parser.error("--timing-only requires --ligand-only and --timings")
    if args.pdb_id:
        if args.ids is not None:
            parser.error("Use either PDB_ID or --ids")
        args.ids = [args.pdb_id.lower()]
    structures = args.structures
    if structures is None:
        if not args.pdb_id:
            parser.error("Batch runs require --structures")
        structures = ROOT / "examples"
    if not structures.is_dir():
        parser.error(f"Structure directory not found: {structures}")
    ids = args.ids
    if ids is None:
        split_file = ROOT / "datasets" / args.dataset / f"{args.dataset}-{args.split}.txt"
        if not split_file.is_file():
            parser.error(f"Split list not found: {split_file}. Supply PDB IDs with --ids.")
        ids = split_file.read_text().split()
        if not ids:
            parser.error(f"Split list is empty: {split_file}")
    if any(len(pdb_id) != 4 or not pdb_id.isalnum() or not pdb_id.isascii() for pdb_id in ids):
        parser.error("Expected four-character PDB IDs")
    if args.pdb_id:
        pdb_id = ids[0]
        suffixes = ("ligand.mol2",) if args.ligand_only else ("protein.pdb", "ligand.mol2")
        for suffix in suffixes:
            path = structures / pdb_id / f"{pdb_id}_{suffix}"
            if not path.is_file():
                parser.error(f"Input file not found: {path}")
    ids = list(dict.fromkeys(ids))
    scales = np.arange(2, args.upper + 0.5, 0.5)
    output = args.output or Path("results") / (ids[0] if args.pdb_id else args.dataset)
    if args.ligand_only and args.output is None:
        output = output / ("ligand" if args.upper == 10 else f"ligand_upper_{args.upper}")
    if not args.timing_only:
        output.mkdir(parents=True, exist_ok=True)
    structure_path = structures.resolve()
    metadata = {
        "axes": ["protein_group", "ligand_element", "atom_side", "atom_reduction",
                 "scale", "spectral_feature"],
        "protein_group": list(PROTEIN_ELEMENTS),
        "ligand_element": list(LIGAND_ELEMENTS), "atom_side": ["protein", "ligand"],
        "atom_reduction": list(REDUCTIONS),
        "scale": scales.tolist(), "spectral_feature": list(ATOM_FEATURES),
        "protein_cutoff_angstrom": 12, "complex": "Rips induced augmented link",
        "vertex_weight": 1, "pair_weight": "inverse_distance",
        "structures": ("examples" if structure_path == ROOT / "examples"
                       else str(structure_path)),
    }
    if args.ligand_only:
        metadata = {
            "axes": ["ligand_group", "atom_reduction", "scale", "spectral_feature"],
            "ligand_group": [list(group) for group in LIGAND_GROUPS],
            "point_cloud_elements": list(LIGAND_ELEMENTS),
            **{key: metadata[key] for key in (
                "atom_reduction", "scale", "spectral_feature", "complex",
                "vertex_weight", "pair_weight", "structures",
            )},
        }
    degrees = (2,) if args.l2_only else DEGREES if args.degree is None else (args.degree,)
    for degree in (() if args.timing_only else degrees):
        directory = output / f"L{degree}"
        directory.mkdir(exist_ok=True)
        metadata_path = directory / "schema.json"
        degree_metadata = dict(metadata, local_degree=degree)
        if not metadata_path.exists():
            stream = tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False)
            temporary = Path(stream.name)
            try:
                with stream:
                    stream.write(json.dumps(degree_metadata, indent=2) + "\n")
                metadata_path.hardlink_to(temporary)
            except FileExistsError:
                pass
            finally:
                temporary.unlink(missing_ok=True)
        existing_metadata = json.loads(metadata_path.read_text())
        if structure_path == ROOT / "examples" and existing_metadata.get("structures") == str(structure_path):
            existing_metadata["structures"] = "examples"
        if existing_metadata != degree_metadata:
            parser.error(f"Existing feature schema differs at {metadata_path}")
    jobs = ((pdb_id, structures, output, scales, args.ligand_only, degrees) for pdb_id in ids)
    failures = 0
    timings = args.timings.open("x", newline="") if args.timings else nullcontext()
    report = measure_ligand if args.timing_only else generate_report
    with timings as stream, ProcessPoolExecutor(max_workers=args.workers) as pool:
        if stream:
            writer = csv.writer(stream)
            writer.writerow(["PDBID", "degrees", "upper_angstrom", "elapsed_seconds", "status", "error"])
            stream.flush()
        for index, (pdb_id, error, elapsed) in enumerate(pool.map(report, jobs), 1):
            failures += error is not None
            if stream:
                status = "error" if error else "skipped" if elapsed is None else "ok"
                writer.writerow([pdb_id, "+".join(f"L{k}" for k in degrees), args.upper,
                                 "" if elapsed is None else f"{elapsed:.9f}", status, error or ""])
                stream.flush()
            if error or index % 10 == 0 or index == len(ids):
                print(f"[{index}/{len(ids)}] {pdb_id} {error or 'ok'}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
