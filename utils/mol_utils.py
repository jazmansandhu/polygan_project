"""
utils/mol_utils.py — RDKit molecular utilities
Handles SMILES ↔ graph conversion, fingerprints, Tanimoto similarity.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, rdMolDescriptors
from rdkit.Chem import RDConfig
import sys, os

# ── Atom feature encoding ─────────────────────────────────────────────────────
ATOM_TYPES  = [6, 7, 8, 9, 16, 17, 35, 15, 1, 0]   # C N O F S Cl Br P H other
BOND_TYPES  = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]


def atom_features(atom) -> np.ndarray:
    """10-dim atom feature vector: one-hot atom type + charge + hybridisation."""
    atomic_num = atom.GetAtomicNum()
    idx = ATOM_TYPES.index(atomic_num) if atomic_num in ATOM_TYPES else 9
    one_hot = [0.0] * len(ATOM_TYPES)
    one_hot[idx] = 1.0
    return np.array(one_hot, dtype=np.float32)


def bond_features(bond) -> np.ndarray:
    """4-dim bond feature vector: one-hot bond type."""
    bt = bond.GetBondType()
    idx = BOND_TYPES.index(bt) if bt in BOND_TYPES else 0
    one_hot = [0.0] * len(BOND_TYPES)
    one_hot[idx] = 1.0
    return np.array(one_hot, dtype=np.float32)


def smiles_to_graph(smiles: str):
    """
    Convert SMILES → attributed graph dict.
    Returns:
        {
          'node_features': np.ndarray [N, 10],
          'adj':           np.ndarray [N, N],
          'edge_features': np.ndarray [N, N, 4],
          'n_atoms':       int,
          'smiles':        str
        }
    or None if invalid.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None

    n = mol.GetNumAtoms()
    node_feat  = np.zeros((n, len(ATOM_TYPES)), dtype=np.float32)
    adj        = np.zeros((n, n), dtype=np.float32)
    edge_feat  = np.zeros((n, n, len(BOND_TYPES)), dtype=np.float32)

    for i, atom in enumerate(mol.GetAtoms()):
        node_feat[i] = atom_features(atom)

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = bond_features(bond)
        adj[i, j] = adj[j, i] = 1.0
        edge_feat[i, j] = edge_feat[j, i] = bf

    return {
        "node_features": node_feat,
        "adj":           adj,
        "edge_features": edge_feat,
        "n_atoms":       n,
        "smiles":        smiles,
    }


def graph_to_smiles(graph: dict) -> str:
    """Return the SMILES stored in the graph dict."""
    return graph.get("smiles", "")


def get_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """2048-bit Morgan fingerprint as numpy bool array. Returns zeros if invalid."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=np.uint8)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.uint8)
    arr[:] = fp.ToList()
    return arr


def tanimoto_similarity(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Tanimoto similarity between two binary fingerprint vectors."""
    intersection = float(np.sum(fp1 & fp2))
    union = float(np.sum(fp1 | fp2))
    return intersection / union if union > 0 else 0.0


def tanimoto_distance(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """d_T = 1 − Tanimoto similarity (Eq. 2 from paper)."""
    return 1.0 - tanimoto_similarity(fp1, fp2)


def min_tanimoto_distance(smiles: str, reference_fps: list) -> float:
    """Min Tanimoto distance from a molecule to a list of reference fingerprints."""
    fp = get_fingerprint(smiles)
    if not reference_fps:
        return 1.0
    distances = [tanimoto_distance(fp, ref) for ref in reference_fps]
    return float(min(distances))


def is_valid(smiles: str) -> bool:
    """Check if SMILES is chemically valid via RDKit."""
    if not smiles:
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    try:
        Chem.SanitizeMol(mol)
        return True
    except Exception:
        return False


def get_mw(smiles: str) -> float:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    return Descriptors.MolWt(mol)


def get_atoms_set(smiles: str) -> set:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()
    return {atom.GetAtomicNum() for atom in mol.GetAtoms()}
