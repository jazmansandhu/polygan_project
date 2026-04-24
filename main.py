"""
main.py — PolyGAN-S Entry Point
Run full pipeline: train → generate → evaluate → plot results.
Usage:
    python main.py                         # full pipeline
    python main.py --mode generate         # generate only (skip training)
    python main.py --mode evaluate         # evaluate only
    python main.py --n_samples 320         # set generation count
    python main.py --epochs 5              # quick test run
"""

import argparse, os, sys, time
import numpy as np

def parse_args():
    p = argparse.ArgumentParser(description="PolyGAN-S: GAN for Sustainable Plastics")
    p.add_argument("--mode",     default="full",
                   choices=["full","train","generate","evaluate"])
    p.add_argument("--n_samples",type=int, default=320,
                   help="Molecules to generate for evaluation (paper: 320)")
    p.add_argument("--epochs",   type=int, default=None,
                   help="Override epoch count (paper: 20)")
    p.add_argument("--rl_steps", type=int, default=None,
                   help="Override RL steps (paper: 50)")
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--no_plot",  action="store_true",
                   help="Skip matplotlib plots")
    return p.parse_args()


def run_full_pipeline(args):
    import config
    if args.epochs:
        config.EPOCHS = args.epochs
    if args.rl_steps:
        config.RL_STEPS = args.rl_steps

    np.random.seed(args.seed)

    # ── 1. Load dataset ────────────────────────────────────────────────────
    print("\n[1/5] Loading dataset...")
    from data.dataset import PolymerDataset
    dataset = PolymerDataset()
    train_ds, test_smiles = dataset.split_train_test(test_size=20)
    print(f"  Train: {len(train_ds)} | Test: {len(test_smiles)}")

    # ── 2. Train ───────────────────────────────────────────────────────────
    if args.mode in ("full", "train"):
        print("\n[2/5] Training PolyGAN-S...")
        from training.trainer import PolyGANTrainer
        trainer = PolyGANTrainer(train_ds, seed=args.seed)
        history = trainer.train(verbose=True)
        trainer.save()
        generator = trainer.generator
        scorer    = trainer.scorer
    else:
        print("\n[2/5] Skipping training (mode=generate/evaluate)")
        from models.generator import Generator
        from scoring.scoring  import ScoringFunction
        generator = Generator(seed=args.seed)
        scorer    = ScoringFunction(train_ds.get_all_smiles())
        history   = {}

    # ── 3. Generate molecules ──────────────────────────────────────────────
    print(f"\n[3/5] Generating {args.n_samples} molecules...")
    all_mols = []
    batch_size = 32
    n_batches  = (args.n_samples + batch_size - 1) // batch_size
    for b in range(n_batches):
        batch = generator.generate_batch(min(batch_size,
                                             args.n_samples - len(all_mols)))
        all_mols.extend(batch)
        if len(all_mols) >= args.n_samples:
            break

    all_smiles = [m["smiles"] for m in all_mols[:args.n_samples]]
    valid_smiles = [s for s in all_smiles if s]
    print(f"  Generated {len(all_smiles)} SMILES")

    # ── 4. Evaluate ────────────────────────────────────────────────────────
    print("\n[4/5] Evaluating...")
    from evaluation.metrics import compute_all_metrics, top_candidates
    metrics = compute_all_metrics(
        all_smiles,
        training_smiles=train_ds.get_all_smiles(),
        test_smiles=test_smiles,
        verbose=True
    )

    # Top-20 candidates (Section VII-B)
    top20 = top_candidates(all_smiles, train_ds.get_all_smiles(), n=20)
    print(f"\n  Top-20 Candidates (f(m) ≥ threshold):")
    print(f"  {'SMILES':<40} {'f(m)':>6} {'MW':>7} {'Biodeg':>7} {'Tg':>6}")
    print("  " + "-"*70)
    for c in top20[:10]:
        print(f"  {c['smiles'][:38]:<40} "
              f"{c['f_score']:>6.3f} "
              f"{c['mw']:>7.1f} "
              f"{c['biodeg']:>7.3f} "
              f"{c['tg']:>6.3f}")
    if len(top20) > 10:
        print(f"  ... and {len(top20)-10} more")

    # Save results
    os.makedirs("results", exist_ok=True)
    _save_results(all_smiles, metrics, top20, history)

    # ── 5. Plot ────────────────────────────────────────────────────────────
    if not args.no_plot:
        print("\n[5/5] Plotting results...")
        _plot_all(history, metrics, top20, all_smiles,
                  train_ds.get_all_smiles())
    else:
        print("\n[5/5] Plotting skipped (--no_plot)")

    print("\n╔══════════════════════════════════════╗")
    print("║         PolyGAN-S Complete!          ║")
    print("╚══════════════════════════════════════╝")
    print(f"  Validity:  {metrics['validity']:.1%}")
    print(f"  SPC rate:  {metrics['spc_rate']:.1%}")
    print(f"  Novelty:   {metrics['novelty']:.1%}")
    print(f"  FCD:       {metrics['fcd']:.3f}")
    print(f"  Results saved → results/")
    return metrics


def _save_results(smiles, metrics, top20, history):
    import json
    # Save generated SMILES
    with open("results/generated_smiles.txt", "w") as f:
        for s in smiles:
            f.write(s + "\n")

    # Save metrics
    with open("results/metrics.json", "w") as f:
        json.dump({k: float(v) if isinstance(v, (np.floating, float)) else v
                   for k, v in metrics.items()}, f, indent=2)

    # Save top-20
    with open("results/top20_candidates.txt", "w") as f:
        f.write("Rank\tSMILES\tf(m)\tMW\tBiodeg\tTg\tSA_score\n")
        for i, c in enumerate(top20, 1):
            f.write(f"{i}\t{c['smiles']}\t{c['f_score']:.4f}\t"
                    f"{c['mw']:.1f}\t{c['biodeg']:.3f}\t"
                    f"{c['tg']:.3f}\t{c['sa_score']:.3f}\n")

    print("  Saved: results/generated_smiles.txt")
    print("  Saved: results/metrics.json")
    print("  Saved: results/top20_candidates.txt")


def _plot_all(history, metrics, top20, gen_smiles, train_smiles):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from evaluation.metrics import compute_validity
        from utils.mol_utils import is_valid, get_fingerprint, tanimoto_distance
        from rdkit.Chem import Descriptors
        from rdkit import Chem

        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle("PolyGAN-S Results", fontsize=14, fontweight='bold')

        # Fig 9 — Loss curves
        ax = axes[0, 0]
        if history.get("g_loss"):
            ax.plot(history["g_loss"], color='#534AB7', lw=2, label='G loss')
        if history.get("d_loss"):
            ax.plot(history["d_loss"], color='#D85A30', lw=2,
                    linestyle='--', label='D loss')
        ax.set_title("Fig 9. Training Loss Convergence")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # Fig 10 — RL reward
        ax = axes[0, 1]
        if history.get("rl_reward"):
            ax.plot(history["rl_reward"], color='#1D9E75', lw=2)
            ax.axhline(0.74, color='red', linestyle='--', lw=0.8, alpha=0.5,
                       label='Paper target (0.74)')
        ax.set_title("Fig 10. RL Reward Convergence")
        ax.set_xlabel("Step"); ax.set_ylabel("Reward R(m)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # SPC rate
        ax = axes[0, 2]
        if history.get("spc_rate"):
            ax.plot(history["spc_rate"], color='#BA7517', lw=2)
            ax.axhline(0.25, color='red', linestyle='--', lw=0.8, alpha=0.5,
                       label='Paper target (25%)')
        ax.set_title("SPC Rate During Training")
        ax.set_xlabel("RL Step"); ax.set_ylabel("SPC rate")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # Fig 11a — Tg distribution
        ax = axes[1, 0]
        if top20:
            tg_scores = [c["tg"] for c in top20]
            tg_celsius = [40 + t * 140 for t in tg_scores]
            ax.hist(tg_celsius, bins=8, color='#185FA5', edgecolor='white')
            ax.axvline(73.1, color='red', linestyle='--', lw=1.5,
                       label='Paper mean 73.1°C')
        ax.set_title("Fig 11a. Tg Distribution (Top-20)")
        ax.set_xlabel("Tg (°C)"); ax.set_ylabel("Count")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')

        # Fig 11b — Biodegradability
        ax = axes[1, 1]
        if top20:
            biodeg = [c["biodeg"] for c in top20]
            ax.bar(range(len(biodeg)), biodeg, color='#1D9E75')
            ax.axhline(0.97, color='red', linestyle='--', lw=1, alpha=0.7,
                       label='Paper min 0.97')
            ax.axhline(0.70, color='orange', linestyle='--', lw=1, alpha=0.7,
                       label='Threshold 0.70')
        ax.set_title("Fig 11b. Biodegradability (Top-20)")
        ax.set_xlabel("Candidate"); ax.set_ylabel("Probability")
        ax.legend(fontsize=7); ax.grid(alpha=0.3, axis='y')

        # Fig 11c — SA score
        ax = axes[1, 2]
        if top20:
            sa = [c["sa_score"] for c in top20]
            ax.bar(range(len(sa)), sa, color='#BA7517')
            ax.axhline(0.928, color='red', linestyle='--', lw=1,
                       label='Paper mean 0.928')
        ax.set_title("Fig 11c. SA Score (Top-20)")
        ax.set_xlabel("Candidate"); ax.set_ylabel("SA score")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')

        # Fig 11d — MW distribution
        ax = axes[2, 0]
        if top20:
            mws = [c["mw"] for c in top20]
            ax.bar(range(len(mws)), mws, color='#534AB7')
        ax.set_title("Fig 11d. Molecular Weight (Top-20)")
        ax.set_xlabel("Candidate"); ax.set_ylabel("MW (g/mol)")
        ax.grid(alpha=0.3, axis='y')

        # Fig 12 — Tanimoto diversity
        ax = axes[2, 1]
        valid_gen = [s for s in gen_smiles if is_valid(s)][:50]
        if len(valid_gen) >= 2:
            fps_gen  = [get_fingerprint(s) for s in valid_gen]
            fps_ref  = [get_fingerprint(s) for s in train_smiles[:50]]
            dists_gen = [tanimoto_distance(fps_gen[i], fps_gen[j])
                         for i in range(len(fps_gen))
                         for j in range(i+1, len(fps_gen))]
            dists_ref = [tanimoto_distance(fps_ref[i], fps_ref[j])
                         for i in range(len(fps_ref))
                         for j in range(i+1, len(fps_ref))]
            ax.hist(dists_gen, bins=10, alpha=0.7, color='#534AB7',
                    label=f'PolyGAN-S (mean={np.mean(dists_gen):.3f})')
            if dists_ref:
                ax.hist(dists_ref, bins=10, alpha=0.5, color='#D85A30',
                        label=f'Training set (mean={np.mean(dists_ref):.3f})')
        ax.set_title("Fig 12. Tanimoto Similarity Distribution")
        ax.set_xlabel("Similarity"); ax.set_ylabel("Count")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')

        # Fig 14 — SPC rate comparison
        ax = axes[2, 2]
        methods = ['Random\n+filter', 'Fragment\nbased', 'VAE\n+RL',
                   'PolyGAN-S\n(no RL)', 'PolyGAN-S\n(ours)']
        spc_rates = [3.7, 28.1, 22.6, 8.2,
                     metrics.get("spc_rate", 0.25) * 100]
        colors = ['#B4B2A9','#5DCAA5','#85B7EB','#AFA9EC','#534AB7']
        bars = ax.bar(methods, spc_rates, color=colors)
        for bar, val in zip(bars, spc_rates):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=8)
        ax.set_title("Fig 14. SPC Rate Comparison")
        ax.set_ylabel("SPC rate (%)"); ax.grid(alpha=0.3, axis='y')
        ax.set_ylim(0, 35)

        plt.tight_layout()
        out = "results/polygan_results.png"
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {out}")

    except Exception as e:
        print(f"  [Plot warning] {e} — skipping plots")


if __name__ == "__main__":
    args = parse_args()
    run_full_pipeline(args)
