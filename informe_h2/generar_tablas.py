import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
SALIDA = Path(__file__).resolve().parent / "tablas"

ETIQUETAS = {
    "random": "Random",
    "most_popular": "Most Popular",
    "mas_saludable": "Más saludable",
    "als": "ALS",
    "bpr": "BPR",
    "als_aditivo": "ALS + aditivo",
    "bpr_aditivo": "BPR + aditivo",
    "hbpr": "H-BPR",
    "als_multiplicativo_fsa": "ALS + multiplicativo",
    "bpr_multiplicativo_fsa": "BPR + multiplicativo",
}
BASES = ["random", "most_popular", "mas_saludable", "als", "bpr"]
VARIANTES = ["als_aditivo", "bpr_aditivo", "hbpr", "als_multiplicativo_fsa", "bpr_multiplicativo_fsa"]
MARGEN = {
    "evidencia_perdida_dentro_del_margen": "dentro",
    "inconcluso_respecto_del_margen": "inconcluso",
    "evidencia_perdida_superior_al_margen": "superior",
}


def num(x, d=4):
    texto = f"{abs(x):.{d}f}".replace(".", ",")
    return f"$-${texto}" if x < 0 and round(abs(x), d) != 0 else texto


def pct(x, d=2):
    return f"{x * 100:.{d}f}".replace(".", ",") + "\\%"


def pval(p):
    if p < 1e-4:
        mantisa, exponente = f"{p:.1e}".split("e")
        return f"${mantisa.replace('.', '{,}')}\\cdot 10^{{{int(exponente)}}}$"
    return num(p, 4 if p < 0.01 else 3)


def miles(n):
    return f"{int(n):,}".replace(",", ".")


def escribir(nombre, filas):
    (SALIDA / f"{nombre}.tex").write_text("\n".join(filas) + "\n", encoding="utf-8")


def parametro(fila):
    if pd.isna(fila["parametro_valor"]):
        return "--"
    simbolo = "\\beta" if fila.name == "hbpr" else "\\lambda"
    return f"${simbolo}={num(fila['parametro_valor'], 2)}$"


def tabla_referencia(comp):
    filas = []
    mejores = {
        "P@10": comp.loc[BASES, "P@10"].max(),
        "R@10": comp.loc[BASES, "R@10"].max(),
        "nDCG@10": comp.loc[BASES, "nDCG@10"].max(),
        "FSA@10": comp.loc[BASES, "FSA@10"].min(),
        "WHO@10": comp.loc[BASES, "WHO@10"].max(),
    }
    for m in BASES:
        f = comp.loc[m]
        celdas = []
        for col in ["P@10", "R@10", "nDCG@10", "FSA@10", "WHO@10"]:
            t = num(f[col])
            celdas.append(f"\\textbf{{{t}}}" if np.isclose(f[col], mejores[col]) else t)
        celdas.append(pct(f["Cobertura@10"]))
        filas.append(f"{ETIQUETAS[m]} & " + " & ".join(celdas) + " \\\\")
    escribir("referencia", filas)


def tabla_estrategias(comp, boot):
    filas = []
    for v in VARIANTES:
        f = comp.loc[v]
        n = boot[(boot.variante == v) & (boot.metrica == "nDCG@10")].iloc[0]
        s = boot[(boot.variante == v) & (boot.metrica == "FSA@10")].iloc[0]
        filas.append(
            f"{ETIQUETAS[v]} & {parametro(f)} & {num(f['nDCG@10'])} & "
            f"{num(n.efecto_media_delta)} [{num(n.ic_inferior)}; {num(n.ic_superior)}] & "
            f"{num(n.umbral_menos_delta)} & {MARGEN[n.interpretacion_margen]} & {pval(n.p_holm)} & "
            f"{num(f['FSA@10'], 2)} & {num(s.efecto_media_delta, 2)} [{num(s.ic_inferior, 2)}; {num(s.ic_superior, 2)}] & "
            f"{num(f['WHO@10'], 2)} & {pct(f['Cobertura@10'])} \\\\"
        )
    escribir("estrategias", filas)


def tabla_nutricion(nut):
    filas = []
    for m in BASES + VARIANTES:
        f = nut.loc[m]
        filas.append(
            f"{ETIQUETAS[m]} & {miles(f.posiciones_completas)}"
            + f" ({pct(f.proporcion_posiciones_completas, 1)}) & {miles(f.usuarios_incluidos)}"
            + f" & {num(f['FSA@10'], 2)} & {num(f.fsa_media_posiciones_nutricion_completa, 2)}"
            + f" & {num(f['WHO@10'], 2)} & {num(f.who_media_posiciones_nutricion_completa, 2)} \\\\"
        )
    escribir("nutricion", filas)


def tabla_wilcoxon(boot):
    filas = []
    for v in VARIANTES:
        for met in ["nDCG@10", "FSA@10"]:
            r = boot[(boot.variante == v) & (boot.metrica == met)].iloc[0]
            filas.append(
                f"{ETIQUETAS[v]} & {met} & {miles(r.n_cero)} & {miles(r.n_efectivo_wilcoxon)} & "
                f"{pval(r.p_crudo)} & {pval(r.p_holm)} \\\\"
            )
    escribir("wilcoxon", filas)


def tabla_grillas():
    als = pd.read_csv(RES / "grilla_als_validacion.csv").sort_values("nDCG@10", ascending=False)
    bpr = pd.read_csv(RES / "grilla_bpr_validacion.csv").sort_values("nDCG@10", ascending=False)
    filas = []
    for i in range(len(als)):
        a = als.iloc[i]
        izq = [str(int(a.factores)), num(a.regularizacion, 2), str(int(a.alpha)), num(a["nDCG@10"])]
        if a.seleccionada:
            izq = [f"\\textbf{{{c}}}" for c in izq]
        der = ["", "", ""]
        if i < len(bpr):
            b = bpr.iloc[i]
            der = [num(b.lr, 3), num(b.regularizacion, 3), num(b["nDCG@10"])]
            if b.seleccionada:
                der = [f"\\textbf{{{c}}}" for c in der]
        filas.append(" & ".join(izq + der) + " \\\\")
    escribir("grillas", filas)


def tabla_lambda():
    lam = pd.read_csv(RES / "seleccion_lambda_validacion.csv")
    a = lam[lam.modelo == "als"].sort_values("lambda").reset_index(drop=True)
    b = lam[lam.modelo == "bpr"].sort_values("lambda").reset_index(drop=True)
    filas = []
    for i in range(len(a)):
        celdas = [num(a.loc[i, "lambda"], 2)]
        for d in (a, b):
            r = d.loc[i]
            bloque = [num(r["nDCG@10"]), num(r["FSA@10"], 2), num(r["WHO@10"], 2), "sí" if r.admisible else "no"]
            if r.seleccionada:
                bloque = [f"\\textbf{{{c}}}" for c in bloque]
            celdas += bloque
        filas.append(" & ".join(celdas) + " \\\\")
    escribir("lambda", filas)


def tabla_beta():
    beta = pd.read_csv(RES / "seleccion_beta_validacion.csv").sort_values("beta")
    lam = pd.read_csv(RES / "seleccion_lambda_validacion.csv")
    curva = lam[lam.modelo == "bpr"].sort_values("FSA@10")
    filas = []
    for _, r in beta.iterrows():
        bloque = [num(r.beta, 2), num(r["nDCG@10"]), num(r["FSA@10"], 2), num(r["WHO@10"], 2), "sí" if r.admisible else "no"]
        if r.beta == 0:
            bloque += ["--", "--"]
        else:
            interp = np.interp(r["FSA@10"], curva["FSA@10"], curva["nDCG@10"])
            bloque += [num(interp), pct((interp - r["nDCG@10"]) / r["nDCG@10"], 1)]
        if r.seleccionada:
            bloque = [f"\\textbf{{{c}}}" for c in bloque]
        filas.append(" & ".join(bloque) + " \\\\")
    escribir("beta", filas)


def cifras_texto(comp):
    met = pd.read_csv(RES / "metricas_por_usuario.csv")
    rec = pd.read_csv(RES / "recomendaciones.csv")
    p = met.pivot(index="user_idx", columns="metodo", values="nDCG@10")
    listas = rec.groupby(["metodo", "user_idx"])["course_idx"].apply(set)
    print("Cifras citadas en el texto")
    for a in ["bpr", "als"]:
        w = wilcoxon(p[a], p["most_popular"], zero_method="wilcox", alternative="two-sided",
                     correction=False, method="asymptotic")
        print(f"  {a} vs Most Popular: p={w.pvalue:.4g}")
    for a in ["bpr", "bpr_aditivo", "hbpr", "als"]:
        ov = np.mean([len(listas[(a, u)] & listas[("most_popular", u)]) / 10 for u in listas[a].index])
        print(f"  coincidencia top-10 {a} con Most Popular: {ov * 100:.2f}%")
    for v in VARIANTES:
        b = comp.loc[v, "referencia"]
        cambios = {k: (comp.loc[v, k] - comp.loc[b, k]) / comp.loc[b, k] * 100 for k in ["nDCG@10", "FSA@10", "WHO@10"]}
        print(f"  {v} vs {b}: " + ", ".join(f"{k} {x:+.1f}%" for k, x in cambios.items()))


def main():
    SALIDA.mkdir(exist_ok=True)
    comp = pd.read_csv(RES / "comparacion_test.csv").set_index("metodo")
    boot = pd.read_csv(RES / "intervalos_bootstrap.csv")
    nut = pd.read_csv(RES / "nutricion_completa_recomendaciones.csv").set_index("metodo")
    tabla_referencia(comp)
    tabla_estrategias(comp, boot)
    tabla_nutricion(nut)
    tabla_wilcoxon(boot)
    tabla_grillas()
    tabla_lambda()
    tabla_beta()
    if "--cifras" in sys.argv:
        cifras_texto(comp)


if __name__ == "__main__":
    main()
