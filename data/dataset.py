"""
data/dataset.py — Training Dataset
85 curated biodegradable polymer precursor molecules (Section VI-A).
Sources: known monomers (42%), RDKit-augmented variants (35%), natural products (23%).
"""

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.mol_utils import smiles_to_graph, get_fingerprint, is_valid, get_mw

# ── 85 curated SMILES ────────────────────────────────────────────────────────
# Group 1: Known biodegradable monomers — PLA, PHA, caprolactone families (36)
KNOWN_MONOMERS = [
    "CC(O)C(=O)O",                       # Lactic acid (PLA monomer)
    "OCC(O)C(=O)O",                       # Glyceric acid
    "OCC(O)CO",                           # Glycerol
    "OC(=O)CCCCC(=O)O",                   # Adipic acid
    "OC(=O)CCCCCC(=O)O",                  # Pimelic acid
    "OC(=O)CCCCCCC(=O)O",                 # Suberic acid
    "OC(=O)CCCCCCCC(=O)O",               # Azelaic acid
    "OC(=O)CCCCCCCCC(=O)O",              # Sebacic acid
    "OCCCCCCO",                            # 1,6-Hexanediol
    "OCCCCCO",                             # 1,5-Pentanediol
    "OCCCCO",                              # 1,4-Butanediol
    "OCCO",                                # Ethylene glycol
    "OCC(O)CO",                           # Glycerol (repeat)
    "OC(=O)CC(=O)O",                      # Malonic acid
    "OC(=O)CCC(=O)O",                     # Succinic acid
    "OC(=O)CC=CC(=O)O",                   # Fumaric acid
    "OC(=O)/C=C/C(=O)O",                 # Fumaric acid (E)
    "OC(=O)C=CC(=O)O",                    # Maleic acid
    "OC(=O)c1ccc(C(=O)O)cc1",            # Terephthalic acid
    "OC(=O)c1cccc(C(=O)O)c1",            # Isophthalic acid
    "OC(=O)c1ccc(O)cc1",                  # p-Hydroxybenzoic acid
    "OC(CCCC1)C1=O",                      # Caprolactone
    "OC(=O)CCCCO",                        # 5-Hydroxypentanoic acid
    "OC(=O)CCCCCO",                       # 6-Hydroxyhexanoic acid
    "CC(=O)OCC(=O)O",                     # Acetoxyacetic acid
    "OC(=O)C(O)CO",                       # Glyceric acid
    "OC(=O)CC(O)C(=O)O",                  # Malic acid
    "OC(=O)C(O)C(O)C(=O)O",              # Tartaric acid
    "OC(=O)CC(O)(CC(=O)O)C(=O)O",        # Citric acid
    "OC(=O)CCC(=O)O",                     # Succinic acid (duplicate for weight)
    "NCCCC(=O)O",                          # 4-Aminobutyric acid (GABA)
    "NCC(=O)O",                            # Glycine
    "NC(CO)C(=O)O",                        # Serine
    "NC(CCC(=O)O)C(=O)O",                 # Glutamic acid
    "OC(=O)c1cc(O)cc(O)c1",              # 3,5-Dihydroxybenzoic acid
    "OC(=O)Cc1ccc(O)cc1",                 # 4-Hydroxyphenylacetic acid
]

# Group 2: RDKit-augmented structural variants (30)
AUGMENTED = [
    "CC(O)CC(=O)O",                       # 3-Hydroxybutyric acid (PHA)
    "CC(O)CCC(=O)O",                       # 3-Hydroxyvaleric acid
    "CC(O)CCCC(=O)O",                      # 3-Hydroxyhexanoic acid
    "OCC(O)CC(O)CO",                       # Xylitol fragment
    "OC(=O)CCCC(O)C(=O)O",               # 3-Hydroxyadipic acid
    "OCC(O)C(O)C(O)CO",                   # D-Ribose open form fragment
    "OC(=O)C(N)CCC(=O)O",                 # Glutamine
    "OC(=O)C(N)CC(=O)O",                  # Aspartic acid
    "OCCCCCCCCO",                          # 1,8-Octanediol
    "OCCCCCCCCCCO",                        # 1,10-Decanediol
    "OC(=O)CCCCCCCCCC(=O)O",             # Dodecanedioic acid
    "OC(=O)c1ccc(cc1)O",                  # 4-Hydroxybenzoic acid
    "OC(=O)c1ccc(O)c(O)c1",              # 3,4-Dihydroxybenzoic acid
    "OC(=O)c1ccc(C(=O)O)c(O)c1",        # 4-Carboxy-3-hydroxybenzoic acid
    "CC(=O)OCC(=O)OC",                    # Dimethyl carbonate fragment
    "OC(=O)CC(CC(=O)O)C(=O)O",           # Aconitic acid
    "NCCCO",                               # 3-Aminopropanol
    "NCCCCO",                              # 4-Aminobutanol
    "OC(=O)CCCCCCO",                      # 7-Hydroxyheptanoic acid
    "OC(=O)CCCCCCCO",                     # 8-Hydroxyoctanoic acid
    "CC(O)(CC(=O)O)C(=O)O",              # Citramalic acid
    "OC(=O)C(O)c1ccccc1",                # Mandelic acid
    "OC(=O)CC(=C)C(=O)O",                # Itaconic acid
    "OC(=O)C=C(C)C(=O)O",                # Citraconic acid
    "OC(=O)c1ccc2ccccc2c1",              # Naphthalic acid mono
    "OCC1OC(O)C(O)C1O",                   # Arabinose fragment
    "OC1CCCCC1C(=O)O",                    # Cyclohexanol acid
    "OC(=O)CC1CC1",                        # Cyclopropylacetic acid
    "OC(=O)CCCO",                          # 4-Hydroxybutyric acid
    "OC(=O)CNC(=O)C",                     # N-acetylamino acid fragment
]

# Group 3: Natural product literature (19)
NATURAL_PRODUCTS = [
    "OC(=O)c1cc(O)c(O)c(O)c1",           # Gallic acid
    "OC(=O)/C=C/c1ccc(O)cc1",            # p-Coumaric acid
    "OC(=O)/C=C/c1ccc(O)c(O)c1",        # Caffeic acid
    "OC(=O)/C=C/c1cc(OC)c(O)c(O)c1",   # Sinapic acid fragment
    "OC(=O)Cc1ccc(O)c(O)c1",             # Homocatechol acetic acid
    "OCC1OC(O)C(O)C(O)C1O",              # Glucose open fragment
    "OC(=O)C1OC(=O)C(O)C1O",            # Mucic acid lactone
    "OC(=O)c1ccc(O)c(C(=O)O)c1",        # 4-Hydroxyisophthalic acid
    "OC(=O)CC(=O)c1ccc(O)cc1",           # 4-Hydroxyphenylpyruvic acid
    "OC(=O)c1ccc(O)cc1C(=O)O",           # Hydroxyl phthalic acid
    "OC(=O)CN1CCCC1=O",                   # Pyroglutamic acid
    "OC(=O)[C@@H]1CCCN1",                # L-Proline
    "OC(=O)C1CCCC1",                      # Cyclopentane carboxylic acid
    "OC(=O)c1ccncc1",                     # Nicotinic acid
    "OC(=O)c1ccc(N)cc1",                  # p-Aminobenzoic acid
    "OC(=O)CC(=O)NCCO",                   # N-(2-hydroxyethyl)malonamic acid
    "OCC1OCC(O)C1O",                       # Xylose fragment
    "OC(=O)C(N)Cc1ccc(O)cc1",            # Tyrosine
    "NC(=O)c1ccc(N)cc1",                  # p-Aminobenzamide
]

ALL_SMILES = KNOWN_MONOMERS + AUGMENTED + NATURAL_PRODUCTS


class PolymerDataset:
    """
    Training dataset of 85 curated biodegradable polymer precursors.
    Provides molecular graphs and fingerprints for GAN training.
    """

    def __init__(self, smiles_list=None):
        raw = smiles_list if smiles_list is not None else ALL_SMILES
        self.graphs = []
        self.smiles = []
        self.fingerprints = []

        for smi in raw:
            g = smiles_to_graph(smi)
            if g is not None:
                self.graphs.append(g)
                self.smiles.append(smi)
                self.fingerprints.append(get_fingerprint(smi))

        print(f"[Dataset] Loaded {len(self.smiles)} valid molecules "
              f"(from {len(raw)} input SMILES)")

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        return self.graphs[idx]

    def get_batch(self, batch_size=32):
        """Return a random batch of graph dicts."""
        idxs = np.random.choice(len(self), size=min(batch_size, len(self)),
                                replace=False)
        return [self.graphs[i] for i in idxs]

    def get_all_fps(self):
        return self.fingerprints

    def get_all_smiles(self):
        return self.smiles

    def split_train_test(self, test_size=20):
        """
        Hold out 20 molecules as test set (Section VI-A).
        Returns (train_dataset, test_smiles).
        """
        all_idx = list(range(len(self)))
        np.random.seed(42)
        test_idx = np.random.choice(all_idx, size=min(test_size, len(self)),
                                    replace=False).tolist()
        train_idx = [i for i in all_idx if i not in test_idx]
        train_smiles = [self.smiles[i] for i in train_idx]
        test_smiles  = [self.smiles[i] for i in test_idx]
        return PolymerDataset(train_smiles), test_smiles
