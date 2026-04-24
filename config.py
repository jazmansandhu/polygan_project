"""
config.py — PolyGAN-S Hyperparameters
All values taken directly from the paper (Section VI-B and equations).
"""

# ── Architecture ─────────────────────────────────────────────────────────────
LATENT_DIM      = 128        # z ~ N(0, I^128)
GIN_LAYERS      = 6          # 6-layer GIN
HIDDEN_DIM      = 256        # GIN hidden dimension
NODE_FEATURES   = 10         # atom feature vector size
EDGE_FEATURES   = 4          # bond feature vector size
MAX_NODES       = 30         # maximum atoms per molecule
ATOM_VOCAB      = 10         # C, H, N, O, F, Cl, Br, S, P, other
BOND_VOCAB      = 4          # single, double, triple, aromatic
FRAG_VOCAB_SIZE = 20         # fragment vocabulary size (side-chain attachment)

# ── Adversarial Training ──────────────────────────────────────────────────────
EPOCHS          = 20
BATCH_SIZE      = 32
LR_G            = 2e-4       # generator learning rate
LR_D            = 2e-4       # discriminator learning rate
BETA1           = 0.5        # Adam β₁ (WGAN-GP standard)
BETA2           = 0.9        # Adam β₂
N_CRITIC        = 5          # discriminator updates per generator update
LAMBDA_GP       = 10         # WGAN-GP gradient penalty coefficient λ (Eq. 4)
DIVERSITY_COEF  = 0.1        # diversity penalty coefficient

# ── RL Fine-Tuning ────────────────────────────────────────────────────────────
RL_STEPS        = 50         # fine-tuning steps
LR_RL           = 5e-5       # RL learning rate
RL_ALPHA_START  = 0.0        # RL weight α start (annealed 0 → 0.5)
RL_ALPHA_END    = 0.5        # RL weight α end
BASELINE_DECAY  = 0.9        # EMA decay for REINFORCE baseline

# ── Scoring Function (Eq. 1: f(m) = Σᵢ wᵢ·sᵢ(m)) ────────────────────────────
SCORE_WEIGHTS = {
    "validity":      0.20,   # s₁ — RDKit sanitisation (Table I)
    "sa_score":      0.15,   # s₂ — Ertl synthetic accessibility
    "biodeg":        0.25,   # s₃ — biodegradability probability (highest weight)
    "tg":            0.20,   # s₄ — glass transition temperature
    "mechanical":    0.10,   # s₅ — Young's modulus + elongation
    "novelty":       0.10,   # s₆ — Tanimoto distance from training set
}

# ── Molecular Filters ─────────────────────────────────────────────────────────
MW_MIN          = 100.0      # minimum molecular weight (g/mol)
MW_MAX          = 600.0      # maximum molecular weight (g/mol)
ALLOWED_ATOMS   = {6, 7, 8, 1}  # C=6, N=7, O=8, H=1  (Section III-B)

# ── SPC Threshold ─────────────────────────────────────────────────────────────
SPC_THRESHOLD   = 0.65       # f(m) ≥ 0.65 → Sustainable Plastic Candidate

# ── Property Targets ─────────────────────────────────────────────────────────
TG_MIN          = 40.0       # °C — minimum target Tg (Section V-C)
TG_MAX          = 180.0      # °C — maximum target Tg
BIODEG_THRESHOLD= 0.70       # biodegradability probability threshold
SA_THRESHOLD    = 0.80       # SA score threshold for high synthesisability
YOUNGS_MIN      = 0.5        # GPa — minimum Young's modulus
YOUNGS_MAX      = 5.0        # GPa — maximum Young's modulus
ELONGATION_MIN  = 20.0       # % — minimum elongation at break

# ── Evaluation ────────────────────────────────────────────────────────────────
N_GENERATE      = 320        # molecules to generate for evaluation
MORGAN_RADIUS   = 2          # Morgan fingerprint radius
MORGAN_BITS     = 2048       # Morgan fingerprint bit length
NOVELTY_THRESH  = 0.40       # Tanimoto distance threshold for novelty (d_T > 0.40)

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_DIR     = "results/"
MODEL_SAVE_PATH = "results/polygan_s.pkl"
