# 🧪 PolyGAN-S: GAN- based Sustainable Plastic Discovery 
A Deep Learning research project taht generates novel biodegradable polymer molecules using Graph Isomophism Networks (GIN) and WGAN (Wasserstein Generative Adversarial Networks) with Reinforcement Learning. 
Built with Python + RDKit, trained on 85 curated biodegradable monomers, and published as an IEEE- formatted reserach paper. 

> **Author:** Jaspreet Kaur Sandhu
> **Institution:** Chitkara University Institute of Engineering and Technology, Punjab, India

---
## 📁 Project Structure
polygan_project/
├── data/
│   └── dataset.py          # 85 curated biodegradable monomers
├── models/
│   ├── gin.py              # Graph Isomorphism Network (6-layer GIN)
│   ├── generator.py        # Generator G — 2,240,138 params
│   ├── discriminator.py    # Discriminator D — WGAN-GP, 193,156 params
│   └── predictor.py        # Property Predictor P — 28,483 params
├── scoring/
│   └── scoring.py          # Multi-objective scoring: f(m) = Σ wᵢ·sᵢ(m)
├── training/
│   └── trainer.py          # Adversarial + RL fine-tuning (REINFORCE)
├── evaluation/
│   └── metrics.py          # Validity, Uniqueness, Novelty, FCD, SPC rate
├── utils/
│   └── mol_utils.py        # RDKit helpers: SMILES ↔ graph, fingerprints
├── results/                # Generated during run
├── main.py                 # Entry point — full pipeline
├── config.py               # All hyperparameters from paper
└── requirements.txt

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- RDKit
- pip

### 1. Clone the Repository
```bash
git clone https://github.com/jazmansandhu/PolyGAN-S.git
cd PolyGAN-S
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Full Pipeline
```bash
python main.py
```

---

## 🧠 How It Works

1. **Dataset Loading** — Loads 85 curated biodegradable monomer SMILES, converts to molecular graphs (nodes = atoms, edges = bonds).

2. **Adversarial Training** — Generator G (6-layer GIN) learns to produce valid molecular graphs; Discriminator D (WGAN-GP) guides training with gradient penalty λ=10.

3. **RL Fine-Tuning** — REINFORCE algorithm fine-tunes G using multi-objective reward f(m) = Σ wᵢ·sᵢ(m) over 50 steps, annealing RL weight α from 0 → 0.5.

4. **Molecule Generation** — Generates 320 candidate SMILES; filters by RDKit sanitisation, MW ∈ [100, 600] g/mol, allowed atoms {C, H, N, O}.

5. **Scoring** — Each molecule scored on validity, synthetic accessibility, biodegradability, Tg, mechanical properties, and novelty.

6. **SPC Classification** — Molecules with f(m) ≥ 0.65 are flagged as Sustainable Plastic Candidates (SPC).

7. **Evaluation** — Reports Validity, Uniqueness, Novelty, FCD, and SPC rate; benchmarks against VAE+RL and fragment-based baselines.

---

## 🧬 Architecture
z ~ N(0,I) [dim=128]
│
▼
Generator G (GIN 6-layer, scaffold + side-chain)
│
├──────────────────► Discriminator D (WGAN-GP) ──► Adversarial Loss L_D
│
└──────────────────► Property Predictor P
│
Scores f(m)
│
RL Module (REINFORCE)
│
Update G (reward signal)

---

## ⚙️ Key Hyperparameters

| Parameter | Value | Source |
|---|---|---|
| Latent dim | 128 | Section VI-B |
| GIN layers | 6 | Section IV-B |
| Generator params | 2,240,138 | Section VI-B |
| Discriminator params | 193,156 | Section VI-B |
| Predictor params | 28,483 | Section VI-B |
| Epochs | 20 | Section VI-B |
| Batch size | 32 | Section VI-B |
| Learning rate | 2e-4 | Section VI-B |
| n_critic | 5 | Section VI-B |
| Gradient penalty λ | 10 | Eq. (4) |
| RL weight α | 0 → 0.5 | Section VI-B |
| RL steps | 50 | Section VI-B |
| SPC threshold | 0.65 | Section VI-C |

---

## 📊 Dataset

| Property | Value |
|---|---|
| Training molecules | 85 curated biodegradable monomers |
| Allowed atoms | C, H, N, O |
| MW range | 100 – 600 g/mol |
| Max atoms per molecule | 30 |
| Fragment vocabulary | 20 side-chain types |

---

## 📦 Dependencies

| Library | Purpose |
|---|---|
| `rdkit` | Molecular graph conversion, sanitisation, fingerprints |
| `numpy` | Numerical operations |
| `scikit-learn` | Evaluation metrics, FCD computation |
| `pandas` | Results tabulation |
| `matplotlib` | Training curves and property plots |
| `tqdm` | Progress bars |

---

## ✅ Results

| Metric | PolyGAN-S (Ours) | VAE+RL | Fragment-based | Random+filter |
|---|---|---|---|---|
| Validity | **94.1%** | 81.3% | 88.6% | 61.2% |
| Uniqueness | **99.7%** | 97.1% | 98.3% | 94.5% |
| Novelty | **87.3%** | 79.4% | 71.2% | 55.8% |
| FCD ↓ | **1.847** | 2.341 | 2.103 | 4.612 |
| SPC Rate | **25.0%** | 22.6% | 28.1% | 3.7% |

---

## 🏆 Top Candidate Properties (Top-20 SPCs)

| Property | Mean | Min | Max |
|---|---|---|---|
| f(m) score | 0.743 | 0.651 | 0.891 |
| Biodegradability | 0.971 | 0.970 | 0.995 |
| Tg (°C) | 73.1 | 42.3 | 161.8 |
| SA Score | 0.928 | 0.841 | 0.973 |
| MW (g/mol) | 287.4 | 118.2 | 541.7 |

---

## 📄 License
MIT License
