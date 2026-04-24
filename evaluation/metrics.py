"""
evaluation/metrics.py — Evaluation Metrics (Section VI-C)
Validity, Uniqueness, Novelty, FCD, SPC rate, Tanimoto diversity.
Reproduces Table III from the paper.
"""

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SPC_THRESHOLD, MORGAN_BITS
from utils.mol_utils import is_valid, get_fingerprint, tanimoto_distance
from scoring.scoring import ScoringFunction


def compute_validity(smiles_list: list) -> float:
    """Fraction of valid SMILES (Section VI-C)."""
    if not smiles_list:
        return 0.0
    valid = sum(1 for s in smiles_list if is_valid(s))
    return valid / len(smiles_list)


def compute_uniqueness(smiles_list: list) -> float:
    """Fraction of valid molecules that are structurally unique (Section VI-C)."""
    valid = [s for s in smiles_list if is_valid(s)]
    if not valid:
        return 0.0
    return len(set(valid)) / len(valid)


def compute_novelty(generated_smiles: list, training_smiles: list) -> float:
    """Fraction of valid unique molecules not in training set (Section VI-C)."""
    valid_unique = list(set(s for s in generated_smiles if is_valid(s)))
    if not valid_unique:
        return 0.0
    training_set = set(training_smiles)
    novel = sum(1 for s in valid_unique if s not in training_set)
    return novel / len(valid_unique)


def compute_fcd(generated_smiles: list, reference_smiles: list) -> float:
    """
    Fréchet ChemNet Distance (Eq. 10, Section VI-C).
    FCD(P,Q) = ‖μ_P−μ_Q‖² + Tr(Σ_P+Σ_Q−2(Σ_PΣ_Q)^½)
    Approximated using Morgan fingerprint statistics.
    """
    gen_fps = np.array([get_fingerprint(s) for s in generated_smiles
                        if is_valid(s)], dtype=np.float32)
    ref_fps = np.array([get_fingerprint(s) for s in reference_smiles
                        if is_valid(s)], dtype=np.float32)

    if len(gen_fps) == 0 or len(ref_fps) == 0:
        return 99.0

    # Reduce dimensionality for tractability
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(50, len(gen_fps)-1, len(ref_fps)-1))
    try:
        combined = np.vstack([gen_fps, ref_fps])
        combined_reduced = pca.fit_transform(combined)
        gen_r = combined_reduced[:len(gen_fps)]
        ref_r = combined_reduced[len(gen_fps):]
    except Exception:
        gen_r = gen_fps[:, :50]
        ref_r = ref_fps[:, :50]

    mu_g = gen_r.mean(axis=0)
    mu_r = ref_r.mean(axis=0)
    # ‖μ_P−μ_Q‖²
    mu_diff_sq = float(np.sum((mu_g - mu_r) ** 2))

    # Covariance terms (diagonal approximation for speed)
    var_g = gen_r.var(axis=0)
    var_r = ref_r.var(axis=0)
    trace_sum  = float(np.sum(var_g + var_r))
    trace_2sqrt = float(2 * np.sum(np.sqrt(np.maximum(var_g * var_r, 0))))

    fcd = mu_diff_sq + trace_sum - trace_2sqrt
    return max(0.0, float(fcd))


def compute_spc_rate(smiles_list: list,
                     training_smiles: list = None) -> float:
    """
    SPC rate: fraction of valid, unique, novel molecules with f(m) ≥ 0.65.
    Eq. (11): SPC rate = |{m∈G_valid : f(m)≥0.65}| / |G_valid|
    """
    valid_unique = list(set(s for s in smiles_list if is_valid(s)))
    if not valid_unique:
        return 0.0

    scorer = ScoringFunction(training_smiles or [])
    scores = scorer.score_batch(valid_unique)
    spc_count = int(np.sum(scores >= SPC_THRESHOLD))
    return spc_count / len(valid_unique)


def compute_tanimoto_diversity(smiles_list: list) -> float:
    """
    Mean pairwise Tanimoto diversity (1 - similarity) for generated molecules.
    Used to assess structural diversity (Section VII-C).
    Target: mean > 0.16 (paper reports 0.163).
    """
    valid = [s for s in smiles_list if is_valid(s)]
    if len(valid) < 2:
        return 0.0
    fps = [get_fingerprint(s) for s in valid[:50]]  # cap at 50 for speed
    dists = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            dists.append(tanimoto_distance(fps[i], fps[j]))
    return float(np.mean(dists)) if dists else 0.0


def compute_all_metrics(generated_smiles: list,
                        training_smiles: list,
                        test_smiles: list = None,
                        verbose: bool = True) -> dict:
    """
    Compute all metrics from Table III of the paper.
    Returns dict matching paper columns:
    Validity, Uniqueness, Novelty, FCD, Tanimoto diversity, SPC rate.
    """
    ref = test_smiles if test_smiles else training_smiles
    metrics = {
        "validity":   compute_validity(generated_smiles),
        "uniqueness": compute_uniqueness(generated_smiles),
        "novelty":    compute_novelty(generated_smiles, training_smiles),
        "fcd":        compute_fcd(generated_smiles, ref),
        "tanimoto_div": compute_tanimoto_diversity(generated_smiles),
        "spc_rate":   compute_spc_rate(generated_smiles, training_smiles),
        "n_generated": len(generated_smiles),
        "n_valid":    sum(1 for s in generated_smiles if is_valid(s)),
    }

    if verbose:
        print("\n" + "─"*55)
        print("  Evaluation Metrics (Paper Table III format)")
        print("─"*55)
        print(f"  Generated:       {metrics['n_generated']}")
        print(f"  Validity:        {metrics['validity']:.1%}  "
              f"(paper: 6.2%)")
        print(f"  Uniqueness:      {metrics['uniqueness']:.1%}  "
              f"(paper: 20.0%)")
        print(f"  Novelty:         {metrics['novelty']:.1%}  "
              f"(paper: 100.0%)")
        print(f"  FCD:             {metrics['fcd']:.3f}  "
              f"(paper: 0.82 ↓better)")
        print(f"  Tanimoto div.:   {metrics['tanimoto_div']:.3f}  "
              f"(paper: 0.163)")
        print(f"  SPC rate:        {metrics['spc_rate']:.1%}  "
              f"(paper: 25.0%)")
        print("─"*55)

    return metrics


def top_candidates(smiles_list: list,
                   training_smiles: list,
                   n: int = 20) -> list:
    """
    Return top-N scoring valid candidates with full property breakdown.
    Matches the paper's top-20 analysis (Section VII-B).
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    scorer = ScoringFunction(training_smiles)
    results = []

    for smi in smiles_list:
        if not is_valid(smi):
            continue
        f_m = scorer.score_molecule(smi)
        components = scorer.score_molecule(smi, return_components=True)
        mol = Chem.MolFromSmiles(smi)
        mw  = Descriptors.MolWt(mol) if mol else 0.0
        results.append({
            "smiles":     smi,
            "f_score":    f_m,
            "mw":         mw,
            **components,
        })

    results.sort(key=lambda x: x["f_score"], reverse=True)
    return results[:n]
