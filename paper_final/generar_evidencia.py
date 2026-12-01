"""Recreate the paper's validation figure and print scores from saved results."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
RESULTS = ROOT / "resultados_final"


def validation_figure(output):
    settings = json.loads((RESULTS / "congelada_final.json").read_text(encoding="utf-8"))
    additive = pd.read_csv(RESULTS / "seleccion_lambda_final.csv")
    additive = additive.query('catalogo == "todo" and h == "fsa"')
    hbpr = pd.read_csv(RESULTS / "seleccion_beta_final.csv")
    curves = [
        (additive, "metodo", "lambda", "als", "ALS + additive", "#0072B2", "o", "-"),
        (additive, "metodo", "lambda", "bpr", "BPR + additive", "#D55E00", "s", "-"),
        (additive, "metodo", "lambda", "blend", "Blend + additive", "#009E73", "D", "-"),
        (additive, "metodo", "lambda", "hibrido", "Hybrid + additive", "#8A6700", "^", "-"),
        (hbpr, "modo", "beta", "seen", "H-BPR", "#AA3377", "v", "--"),
        (hbpr, "modo", "beta", "seen_w", "H-BPR-w", "#6045A0", "P", "--"),
        (hbpr, "modo", "beta", "unseen", "H-BPR-u", "#326565", "X", "--"),
    ]
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig, (overview, detail) = plt.subplots(1, 2, figsize=(6.75, 2.55))
        for source, group, weight, method, label, color, marker, line in curves:
            points = source[source[group] == method].sort_values(weight)
            selected = points[points[weight] == settings[weight][method]]
            for ax in (overview, detail):
                ax.plot(points["FSA@10"], points["nDCG@10"], label=label, color=color,
                        marker=marker, markersize=2.8, linewidth=1.25, linestyle=line)
                ax.plot(selected["FSA@10"], selected["nDCG@10"], linestyle="none",
                        marker=marker, markersize=6.5, markerfacecolor="white",
                        markeredgecolor=color, markeredgewidth=1.35, zorder=4)
        overview.set(xlim=(10.08, 3.9), title="Full validation grids")
        detail.set(xlim=(9.99, 8.74), ylim=(0.054, 0.0895),
                   title="Detail around the selected weights")
        overview.add_patch(Rectangle((8.74, 0.054), 1.25, 0.0355, fill=False,
                                     edgecolor="#707070", linewidth=0.8, linestyle=":"))
        overview.set_ylabel("nDCG@10")
        for ax in (overview, detail):
            ax.set_xlabel("FSA@10")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="#dfdfdf", linewidth=0.55)
            ax.set_axisbelow(True)
        handles, labels = overview.get_legend_handles_labels()
        fig.legend(handles, labels, ncol=4, loc="lower center", frameon=False,
                   columnspacing=1.35, fontsize=7.5)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.32, wspace=0.24)
        output.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            fig.savefig(output / f"frontera_validacion.{extension}", dpi=300)
        plt.close(fig)


def report_scores():
    seed_results = pd.read_csv(RESULTS / "comparacion_test_final_semillas.csv")
    primary = seed_results.query("semilla == 42").set_index("metodo")
    inference = pd.read_csv(RESULTS / "inferencia_test_final.csv")
    print("Seed 42 WHO differences against each strategy's base:")
    for row in inference.query('metrica == "nDCG@10"').itertuples(index=False):
        effect = primary.loc[row.variante, "WHO@10"] - primary.loc[row.base, "WHO@10"]
        print(f"{row.variante}: {effect:+.2f}")

    recipes = pd.read_csv(ROOT / "datos" / "recetas_analisis.csv").set_index("course_idx")
    recipes = recipes.sort_index()
    complete = recipes["nutricion_completa_8"].to_numpy(dtype=bool)
    methods = ("mas_saludable", "bpr", "bpr_aditivo", "blend", "blend_aditivo",
               "als_multiplicativo", "bpr_multiplicativo")
    print("\nSeed 42 complete positions, eligible users, FSA and WHO:")
    with np.load(RESULTS / "listas_test_semilla42.npz") as rankings:
        for method in methods:
            ranked = rankings[method]
            usable = complete[ranked]
            has_complete = usable.any(axis=1)
            counts = usable[has_complete].sum(axis=1)
            means = []
            for metric in ("fsa", "who"):
                scores = recipes[metric].to_numpy()[ranked[has_complete]]
                averages = (scores * usable[has_complete]).sum(axis=1) / counts
                means.append(averages.mean())
            print(f"{method}: {usable.sum()}/{usable.size}, {has_complete.sum()} users, "
                  f"FSA={means[0]:.2f}, WHO={means[1]:.2f}")

    restricted = pd.read_csv(RESULTS / "metricas_por_usuario_catalogo_completo.csv")
    n_users = restricted["user_idx"].nunique()
    bootstrap = np.random.default_rng(42).integers(0, n_users, size=(2000, n_users))
    print("\nExploratory H-BPR-u vs. BPR + additive in the restricted catalogue:")
    for metric in ("nDCG@10", "FSA@10"):
        paired = restricted.pivot(index="user_idx", columns="metodo", values=metric)
        difference = (paired["hbpr_u"] - paired["bpr_aditivo"]).to_numpy()
        low, high = np.quantile(difference[bootstrap].mean(axis=1), [0.025, 0.975])
        print(f"{metric}: {difference.mean():+.5f}, 95% CI [{low:+.5f}, {high:+.5f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, default=PAPER / "figuras")
    args = parser.parse_args()
    validation_figure(args.figure_dir)
    report_scores()


if __name__ == "__main__":
    main()
