# PolyGAN-S: GAN-Based Sustainable Plastic Discovery
### Based on: "AI for Synthetic Chemistry/Drug Discovery: Using GANs to Propose New Molecular Structures for Sustainable Plastics"
### Author: Jaspreet Kaur Sandhu

---

## Project Structure

```
polygan_project/
├── data/
│   └── dataset.py          # Training dataset — 85 curated biodegradable monomers
├── models/
│   ├── gin.py              # Graph Isomorphism Network (GIN) — 6 layers
│   ├── generator.py        # Generator G — scaffold + side-chain, 2,240,138 params
│   ├── discriminator.py    # Discriminator D — WGAN-GP, 193,156 params
│   └── predictor.py        # Property Predictor P — 28,483 params
├── scoring/
│   └── scoring.py          # Multi-objective scoring: f(m) = Σ wᵢ·sᵢ(m)
├── training/
│   └── trainer.py          # PolyGAN-S training: adversarial + RL (REINFORCE)
├── evaluation/
│   └── metrics.py          # Validity, Uniqueness, Novelty, FCD, SPC rate
├── utils/
│   └── mol_utils.py        # RDKit helpers: SMILES ↔ graph, fingerprints
├── results/
│   └── (generated during run)
├── main.py                 # Entry point — run full pipeline
├── config.py               # All hyperparameters from paper
└── requirements.txt
```

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline (train + evaluate + generate)
python main.py

# Just generate molecules (skip training)
python main.py --mode generate --n_samples 320

# Just evaluate a run
python main.py --mode evaluate
```

## Paper Hyperparameters (config.py)

| Parameter | Value | Source |
|---|---|---|
| Latent dim | 128 | Section VI-B |
| GIN layers | 6 | Section IV-B |
| Generator params | 2,240,138 | Section VI-B |
| Discriminator params | 193,156 | Section VI-B |
| Predictor params | 28,483 | Section VI-B |
| Epochs | 20 | Section VI-B |
| Batch size | 32 | Section VI-B |
| LR | 2e-4 | Section VI-B |
| n_critic | 5 | Section VI-B |
| Gradient penalty λ | 10 | Eq. (4) |
| RL weight α | 0 → 0.5 | Section VI-B |
| RL steps | 50 | Section VI-B |
| SPC threshold | 0.65 | Section VI-C |

## Architecture

```
z ~ N(0,I) [dim=128]
    │
    ▼
Generator G (GIN 6-layer, scaffold + side-chain)
    │
    ▼
Molecule m (graph + SMILES)
    ├──────────────────► Discriminator D (WGAN-GP)  ──► Adversarial loss L_D
    │                                                         │
    └──────────────────► Property Predictor P                 │ (dashed feedback)
                              │                               ▼
                         Scores f(m)              Update G (adversarial + RL)
                              │
                         RL Module R (REINFORCE)
                              │ (dashed feedback)
                              └────────────────────► Update G (reward)
```
