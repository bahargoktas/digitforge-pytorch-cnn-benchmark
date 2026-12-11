"""Command-line interface for reproducible benchmark runs."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .engine import train_one


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MLP and CNN on the scikit-learn digits dataset")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    results = [train_one(model, args.epochs, args.batch_size, args.lr, args.seed, args.output)
               for model in ("mlp", "cnn")]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps({
        "dataset": "sklearn.load_digits (1797 samples, 8x8 pixels)",
        "split": "stratified random 70/15/15; not writer-independent",
        "seed": args.seed, "epochs": args.epochs,
        "models": [result.to_dict() for result in results],
    }, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    positions = range(len(results))
    ax.bar([i - 0.18 for i in positions], [r.test_accuracy for r in results], width=0.35, label="Accuracy")
    ax.bar([i + 0.18 for i in positions], [r.test_macro_f1 for r in results], width=0.35, label="Macro F1")
    ax.set_xticks(list(positions), [r.model.upper() for r in results])
    ax.set_ylabel("Holdout score")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "model_comparison.png", dpi=150)
    plt.close(fig)
    for r in results:
        print(f"{r.model.upper()}: accuracy={r.test_accuracy:.4f}, macro_f1={r.test_macro_f1:.4f}, selected_epoch={r.selected_epoch}")


if __name__ == "__main__":
    main()
