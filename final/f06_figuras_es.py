"""F06-ES: versiones en espanol de las figuras para el poster (generado desde f06_figuras.py)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import RES, FIG

# Paleta categorica validada (orden fijo, nunca ciclada) + marcadores como codificacion secundaria.
COL = {"als": "#2a78d6", "bpr": "#eb6834", "blend": "#1baf7a", "hibrido": "#eda100",
       "hbpr_seen": "#e87ba4", "hbpr_seen_w": "#6250d6", "hbpr_unseen": "#008300"}
MK = {"als": "o", "bpr": "s", "blend": "D", "hibrido": "^", "hbpr_seen": "v", "hbpr_seen_w": "P", "hbpr_unseen": "X"}
NOM = {"als": "ALS + aditivo", "bpr": "BPR + aditivo", "blend": "Blend + aditivo", "hibrido": "Híbrido + aditivo",
       "hbpr_seen": "H-BPR", "hbpr_seen_w": "H-BPR-w", "hbpr_unseen": "H-BPR-u"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "font.family": "serif", "pdf.fonttype": 42})


def guardar(fig, nombre):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{nombre}_es.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


C = json.loads((RES / "congelada_final.json").read_text(encoding="utf-8"))

# 1) Frontera relevancia-salud en validacion: curvas lambda + puntos beta.
lam = pd.read_csv(RES / "seleccion_lambda_final.csv")
lam = lam[(lam.h == "fsa") & (lam.catalogo == "todo")]
beta = pd.read_csv(RES / "seleccion_beta_final.csv")
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for b in ("als", "bpr", "blend", "hibrido"):
    c = lam[(lam.metodo == b) & (lam["lambda"] <= 0.4)].sort_values("lambda")
    ax.plot(c["FSA@10"], c["nDCG@10"], color=COL[b], lw=1.6, marker=MK[b], ms=3.5, label=NOM[b])
    s = c[c["lambda"] == C["lambda"][b]]
    ax.plot(s["FSA@10"], s["nDCG@10"], marker=MK[b], ms=8, mfc="white", mec=COL[b], mew=1.6, ls="none")
for m in ("seen", "seen_w", "unseen"):
    c = beta[(beta.modo == m) & (beta.beta <= 0.25)].sort_values("beta")
    k = f"hbpr_{m}"
    ax.plot(c["FSA@10"], c["nDCG@10"], color=COL[k], lw=1.0, ls="--", marker=MK[k], ms=4, label=NOM[k])
ax.set_xlabel("FSA@10 (menor = más sano)")
ax.set_ylabel("nDCG@10")
ax.invert_xaxis()
ax.legend(fontsize=6, ncol=2, loc="lower left")
ax.set_title("Validación (marcador hueco = elegido)", fontsize=8, color=INK)
guardar(fig, "frontera_validacion")

# 2) Test: delta nDCG con IC frente al margen y delta FSA.
inf = pd.read_csv(RES / "inferencia_test_final.csv")
nd = inf[inf.metrica == "nDCG@10"].reset_index(drop=True)
fs = inf[inf.metrica == "FSA@10"].set_index("variante")
etiquetas = {"als_aditivo": "ALS + adit.", "bpr_aditivo": "BPR + adit.", "bpr_aditivo_comb": "BPR + adit. (FSA+WHO)",
             "hbpr": "H-BPR", "hbpr_w": "H-BPR-w", "hbpr_u": "H-BPR-u", "blend_aditivo": "Blend + adit.",
             "hibrido_aditivo": "Híbrido + adit.", "als_multiplicativo": "ALS + mult.", "bpr_multiplicativo": "BPR + mult."}
colm = {"dentro": "#1baf7a", "inconcluso": "#eda100", "superior": "#e34948"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True, gridspec_kw={"width_ratios": [1.4, 1]})
y = np.arange(len(nd))[::-1]
XMIN = -0.0125
for yi, (_, r) in zip(y, nd.iterrows()):
    if r.ic_sup < XMIN:
        a1.annotate(f"{r.efecto:.3f} [{r.ic_inf:.3f}; {r.ic_sup:.3f}]", (XMIN, yi), xytext=(4, -2.5),
                    textcoords="offset points", fontsize=6, color=colm[r.margen])
        a1.plot(XMIN + 0.0002, yi, "<", color=colm[r.margen], ms=5)
    else:
        a1.plot([r.ic_inf, r.ic_sup], [yi, yi], color=colm[r.margen], lw=2.2, solid_capstyle="round")
        a1.plot(r.efecto, yi, "o", color=colm[r.margen], ms=5, mec="white", mew=1)
    a1.plot(-r.delta, yi, "|", color=INK, ms=9, mew=1.4)
    f = fs.loc[r.variante]
    a2.plot([f.ic_inf, f.ic_sup], [yi, yi], color="#2a78d6", lw=2.2)
    a2.plot(f.efecto, yi, "o", color="#2a78d6", ms=5, mec="white", mew=1)
a1.axvline(0, color=INK2, lw=0.8)
a1.set_xlim(XMIN, 0.004)
a1.set_xticks([-0.01, -0.005, 0])
a1.set_xticklabels(["-0.010", "-0.005", "0"])
a1.set_yticks(y, [etiquetas[v] for v in nd.variante])
a1.set_xlabel(r"$\Delta$nDCG@10 vs. base (IC 95%); | = $-\delta_M$")
a2.axvline(0, color=INK2, lw=0.8)
a2.set_xlabel(r"$\Delta$FSA@10 vs. base (IC 95%)")
from matplotlib.lines import Line2D
a1.legend(handles=[Line2D([], [], color=v, lw=2.2, label={"dentro": "dentro del margen", "inconcluso": "inconcluso",
                                                          "superior": "supera el margen"}[k]) for k, v in colm.items()],
          fontsize=6, loc="upper left")
guardar(fig, "efectos_test")

# 3) Diagnostico H-BPR: FSA@10 y nDCG@10 por componente del score.
diag = json.loads((RES / "diagnostico_hbpr.json").read_text(encoding="utf-8"))
dg = next(x for x in diag if x["modo"] == "seen")
du = next(x for x in diag if x["modo"] == "unseen")
comp = [("score completo", "completo"), ("solo sesgo $b_i$", "solo_sesgo"), ("solo factores $p_u^\\top q_i$", "sin_sesgo")]
fig, ax = plt.subplots(figsize=(3.4, 2.2))
x = np.arange(len(comp))
for k, (lab, key, col, mk) in enumerate([("BPR", "bpr", "#eb6834", "s"), ("H-BPR (β=0.01)", "hbpr", "#e87ba4", "v"),
                                         ("H-BPR-u (β=0.1)", "hbpr", "#008300", "X")]):
    src = du if "u" in lab.split("(")[0] else dg
    vals = [src[f"{key}_{c}_FSA"] for _, c in comp]
    ax.plot(x + (k - 1) * 0.18, vals, mk, color=col, ms=7, mec="white", mew=1, label=lab, ls="none")
ax.set_xticks(x, [c for c, _ in comp])
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("FSA@10 (validación)")
ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
guardar(fig, "diagnostico_hbpr")

# 4) Completitud: proporcion de posiciones completas vs FSA@10 (test, semilla 42).
res = pd.read_csv(RES / "comparacion_test_final_semillas.csv")
r42 = res[res.semilla == 42].set_index("metodo")
fig, ax = plt.subplots(figsize=(3.4, 2.4))
sel = ["most_popular", "mas_saludable", "als", "bpr", "tfidf", "blend", "hibrido", "bpr_aditivo", "hbpr", "hbpr_u",
       "als_multiplicativo", "bpr_multiplicativo"]
nomb = {"most_popular": "MostPop", "mas_saludable": "Más saludable", "als": "ALS", "bpr": "BPR", "tfidf": "TF-IDF",
        "blend": "Blend", "hibrido": "Híbrido", "bpr_aditivo": "BPR+adit", "hbpr": "H-BPR", "hbpr_u": "H-BPR-u",
        "als_multiplicativo": "ALS+mult", "bpr_multiplicativo": "BPR+mult"}
OFF = {"most_popular": (-30, 10), "hbpr_u": (-44, -12), "bpr": (6, 8), "blend": (6, -2), "als": (-8, 10),
       "hibrido": (-22, -10), "tfidf": (-34, -8), "bpr_aditivo": (6, -8), "hbpr": (-28, -10)}
for m in sel:
    if m in r42.index:
        ax.plot(r42.loc[m, "completas@10"] * 100, r42.loc[m, "FSA@10"], "o", color="#2a78d6", ms=5, mec="white")
        off = OFF.get(m, (3, 2))
        ax.annotate(nomb[m], (r42.loc[m, "completas@10"] * 100, r42.loc[m, "FSA@10"]), fontsize=5.5,
                    xytext=off, textcoords="offset points", color=INK2,
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.5) if off != (3, 2) else None)
ax.axvline(47.17, color=INK2, lw=0.8, ls=":")
ax.text(48, 7.2, "catálogo 47,2%", fontsize=5.5, color=INK2)
ax.set_xlabel("Posiciones con nutrientes completos (%)")
ax.set_ylabel("FSA@10 (prueba)")
guardar(fig, "completitud")
print("figuras listas")
