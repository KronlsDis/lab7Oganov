import argparse
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "lab4Oganov/src"))
from benchmark import run, save_results, plt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--launcher", default="mpiexec")
    args = parser.parse_args()
    sizes = [100, 1000, 10000, 100000]
    all_rows = []
    for N in sizes:
        rows = []
        for p in (1, 2, 4, 8):
            rows.extend(run(Path(__file__).with_name("experiment.py"), p,
                            [N, "--repeats", args.repeats], args.launcher))
            print(N, p, flush=True)
        save_results(rows, args.output, str(N))
        all_rows.extend(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    for method, p in [("sequential",1),("optimized",1),("parallel",2),("parallel",4),("parallel",8)]:
        rows = [r for r in all_rows if r["method"] == method and r["processes"] == p]
        ax.loglog([r["N"] for r in rows], [r["seconds"] for r in rows], "o-", label=f"{method}, p={p}")
    ax.set_xlabel("Число уравнений N")
    ax.set_ylabel("Время, с")
    ax.grid()
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "sizes.png", dpi=150)
    plt.close(fig)
    for field, label in (("speedup", "Ускорение"), ("efficiency", "Эффективность")):
        fig, ax = plt.subplots(figsize=(8, 4))
        for N in sizes:
            rows = [r for r in all_rows if r["method"] == "parallel" and r["N"] == N]
            ax.plot([r["processes"] for r in rows], [r[field] for r in rows], "o-", label=f"N={N}")
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xlabel("Число процессов")
        ax.set_ylabel(label)
        ax.grid()
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output / f"sizes_{field}.png", dpi=150)
        plt.close(fig)
