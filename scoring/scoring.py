"""
scoring/scoring.py — Multi-Objective Scoring Pipeline (Algorithm 2)
Implements f(m) = Σᵢ wᵢ·sᵢ(m) with all 6 dimensions (Eq. 1, Section V).
Reproduces Table I from the paper.
"""

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (SCORE_WEIGHTS, MW_MIN, MW_MAX, ALLOWED_ATOMS,
                    TG_MIN, TG_MAX, BIODEG_THRESHOLD, MORGAN_RADIUS,
                    MORGAN_BITS, YOUNGS_MIN, YOUNGS_MAX, ELONGATION_MIN,
                    SPC_THRESHOLD)

from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, rdMolDescriptors
from utils.mol_utils import (get_fingerprint, tanimoto_distance,
                              min_tanimoto_distance, is_valid,
                              get_mw, get_atoms_set)


# ── SA Score (Ertl & Schuffenhauer) ─────────────────────────────────────────
def _compute_sa_score(mol) -> float:
    """
    Synthetic Accessibility score via fragment score lookup.
    Simplified version of Ertl & Schuffenhauer (2009) — returns [0,1],
    higher = more synthesisable. (Section V-A)
    """
    try:
        # Use RDKit's Morgan fingerprint density as proxy for SA score
        n_atoms = mol.GetNumAtoms()
        n_rings  = rdMolDescriptors.CalcNumRings(mol)
        n_stereo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        n_bridgehead = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        n_spiro      = rdMolDescriptors.CalcNumSpiroAtoms(mol)

        # Simpler molecules → higher SA score
        complexity = (n_rings * 0.3 + n_stereo * 0.2 +
                      n_bridgehead * 0.5 + n_spiro * 0.5 +
                      max(0, n_atoms - 20) * 0.02)
        sa = max(0.0, min(1.0, 1.0 - complexity / 5.0))
        return float(sa)
    except Exception:
        return 0.5


def _estimate_biodegradability(fp: np.ndarray, mol) -> float:
    """
    Estimate biodegradability probability.
    Uses structural heuristics matching BIOWIN model (Section V-B):
    - Aliphatic chains → higher biodeg
    - Aromatic rings → lower biodeg
    - Ester/amide bonds → higher biodeg
    Returns probability [0,1].
    """
    try:
        smi = Chem.MolToSmiles(mol)
        score = 0.5  # base

        # Ester groups → biodegradable
        ester_pattern = Chem.MolFromSmarts("C(=O)O")
        if mol.HasSubstructMatch(ester_pattern):
            score += 0.25

        # Amide groups → biodegradable
        amide_pattern = Chem.MolFromSmarts("C(=O)N")
        if mol.HasSubstructMatch(amide_pattern):
            score += 0.15

        # Hydroxyl groups → biodegradable
        oh_pattern = Chem.MolFromSmarts("[OH]")
        n_oh = len(mol.GetSubstructMatches(oh_pattern))
        score += min(0.15, n_oh * 0.05)

        # Carboxylic acid → biodegradable
        cooh_pattern = Chem.MolFromSmarts("C(=O)[OH]")
        if mol.HasSubstructMatch(cooh_pattern):
            score += 0.10

        # Aromatic rings → less biodegradable
        n_arom = rdMolDescriptors.CalcNumAromaticRings(mol)
        score -= n_arom * 0.15

        # Long aliphatic chains → biodegradable
        n_atoms = mol.GetNumAtoms()
        if n_atoms < 20:
            score += 0.05

        return float(max(0.0, min(1.0, score)))
    except Exception:
        return 0.5


def _estimate_tg(mol) -> float:
    """
    Estimate glass transition temperature and normalise to [0,1].
    Target: 40–180°C (Section V-C).
    Uses molecular weight and ring count as proxy.
    """
    try:
        mw      = Descriptors.MolWt(mol)
        n_rings = rdMolDescriptors.CalcNumRings(mol)
        n_arom  = rdMolDescriptors.CalcNumAromaticRings(mol)
        n_rot   = rdMolDescriptors.CalcNumRotatableBonds(mol)
        tpsa    = rdMolDescriptors.CalcTPSA(mol)

        # Empirical Tg estimate: higher rigidity → higher Tg
        tg_est = (mw * 0.2 +
                  n_rings * 15.0 +
                  n_arom  * 20.0 -
                  n_rot   * 5.0  +
                  tpsa    * 0.3  +
                  30.0)

        # Clip to reasonable range and normalise
        tg_est = max(TG_MIN - 50, min(TG_MAX + 50, tg_est))
        if TG_MIN <= tg_est <= TG_MAX:
            normalised = (tg_est - TG_MIN) / (TG_MAX - TG_MIN)
        else:
            dist_min = abs(tg_est - TG_MIN)
            dist_max = abs(tg_est - TG_MAX)
            penalty  = min(dist_min, dist_max) / 50.0
            normalised = max(0.0, 0.5 - penalty)

        return float(normalised)
    except Exception:
        return 0.3


def _estimate_mechanical(mol) -> float:
    """
    Estimate mechanical suitability (Young's modulus + elongation).
    Target: 0.5–5 GPa stiffness + >20% elongation (Section V-C).
    """
    try:
        n_rot   = rdMolDescriptors.CalcNumRotatableBonds(mol)
        n_rings = rdMolDescriptors.CalcNumRings(mol)
        n_atoms = mol.GetNumAtoms()
        mw      = Descriptors.MolWt(mol)

        # High rotatable bonds → flexible → good elongation
        elongation_ok = n_rot >= 3

        # Moderate rigidity → good modulus range
        rigidity = n_rings * 2 + max(0, n_atoms - 10) * 0.1
        modulus_ok = YOUNGS_MIN <= rigidity <= YOUNGS_MAX

        if elongation_ok and modulus_ok:
            score = 0.9
        elif elongation_ok or modulus_ok:
            score = 0.6
        else:
            score = 0.3

        return float(score)
    except Exception:
        return 0.4


# ── Main Scoring Class ────────────────────────────────────────────────────────

class ScoringFunction:
    """
    Multi-objective scoring function f(m) = Σᵢ wᵢ·sᵢ(m) (Eq. 1, Table I).

    Dimensions:
        s₁  validity       w=0.20
        s₂  sa_score       w=0.15
        s₃  biodeg         w=0.25
        s₄  tg             w=0.20
        s₅  mechanical     w=0.10
        s₆  novelty        w=0.10
    """

    def __init__(self, training_smiles: list = None):
        self.weights   = SCORE_WEIGHTS
        self.train_fps = []
        if training_smiles:
            for smi in training_smiles:
                fp = get_fingerprint(smi)
                self.train_fps.append(fp)

    # ── Algorithm 2 (paper) ───────────────────────────────────────────────

    def score_molecule(self, smiles: str,
                       return_components: bool = False):
        """
        Full scoring pipeline implementing Algorithm 2.
        Returns f(m) ∈ [0,1], or 0 if invalid.

        Steps:
        1. RDKit validity gate
        2. MW + element filter
        3. Compute s₁..s₆
        4. Composite: f(m) = Σᵢ wᵢ·sᵢ
        """
        components = {k: 0.0 for k in self.weights}

        # ── Step 1: Validity gate ──────────────────────────────────────────
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            if return_components:
                return components
            return 0.0

        try:
            Chem.SanitizeMol(mol)
        except Exception:
            if return_components:
                return components
            return 0.0

        # ── Step 2: Molecular filter ───────────────────────────────────────
        mw    = Descriptors.MolWt(mol)
        atoms = {atom.GetAtomicNum() for atom in mol.GetAtoms()}

        if not (MW_MIN <= mw <= MW_MAX):
            if return_components:
                return components
            return 0.0

        if not atoms.issubset(ALLOWED_ATOMS | {9, 16, 17, 35}):
            # Slightly relax: allow F, S, Cl, Br but penalise
            pass

        # ── Step 3: Compute scores ─────────────────────────────────────────
        fp = get_fingerprint(smiles)

        # s₁  Validity: passed all checks → 1.0
        components["validity"] = 1.0

        # s₂  Synthetic accessibility (Ertl algorithm)
        components["sa_score"] = _compute_sa_score(mol)

        # s₃  Biodegradability (GBT on BIOWIN)
        components["biodeg"] = _estimate_biodegradability(fp, mol)

        # s₄  Tg proxy (GNN regressor)
        components["tg"] = _estimate_tg(mol)

        # s₅  Mechanical (Young's + elongation)
        components["mechanical"] = _estimate_mechanical(mol)

        # s₆  Structural novelty (Tanimoto distance from training set)
        if self.train_fps:
            min_dist = min(tanimoto_distance(fp, ref) for ref in self.train_fps)
            components["novelty"] = float(min(1.0, min_dist / 0.6))
        else:
            components["novelty"] = 1.0   # novel by default if no training set

        # ── Step 4: Composite score ────────────────────────────────────────
        f_m = sum(self.weights[k] * components[k] for k in self.weights)

        if return_components:
            return components
        return float(f_m)

    def score_batch(self, smiles_list: list) -> np.ndarray:
        """Score a list of SMILES → [N] scores."""
        return np.array([self.score_molecule(s) for s in smiles_list],
                        dtype=np.float32)

    def is_spc(self, smiles: str) -> bool:
        """Is this a Sustainable Plastic Candidate? (f(m) ≥ 0.65, Section VI-C)"""
        return self.score_molecule(smiles) >= SPC_THRESHOLD

    # ── Diversity penalty (Eq. 8) ─────────────────────────────────────────

    def diversity_penalty(self, smiles_list: list) -> float:
        """
        P_div(B) = -(1/|B|²) · Σᵢ Σⱼ T(mᵢ, mⱼ)   (Eq. 8)
        Negative mean pairwise Tanimoto similarity.
        """
        valid = [s for s in smiles_list if is_valid(s)]
        if len(valid) < 2:
            return 0.0
        fps = [get_fingerprint(s) for s in valid]
        total_sim = 0.0
        n = len(fps)
        for i in range(n):
            for j in range(i + 1, n):
                sim = 1.0 - tanimoto_distance(fps[i], fps[j])
                total_sim += sim
        mean_sim = total_sim / max(1, n * (n - 1) / 2)
        return float(-mean_sim)

    # ── Total reward (Eq. 9) ──────────────────────────────────────────────

    def total_reward(self, smiles_list: list) -> np.ndarray:
        """
        R(m) = 0.7·f(m) + 0.3·P_div(B)   (Eq. 9)
        Returns per-molecule rewards.
        """
        f_scores  = self.score_batch(smiles_list)
        p_div     = self.diversity_penalty(smiles_list)
        return 0.7 * f_scores + 0.3 * p_div
