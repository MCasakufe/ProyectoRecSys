"""F04: evaluacion unica en test con la configuracion congelada (3 semillas),
inferencia (bootstrap pareado + Wilcoxon/Holm + signo) y catalogo con nutricion completa."""
import gc
import json
import multiprocessing as mp

import numpy as np
import pandas as pd

from comun import (CFG, RES, Cronometro, aditivo, als_scores, blend, bootstrap_ic, bpr_scores,
                   cargar_todo, clasificar, entrenar_bpr_ext, entrenar_hibrido, evaluar, guardar_json,
                   holm, matriz_atributos, multiplicativo, restringir, scores_baselines, tfidf_items,
                   tfidf_scores, wilcoxon_info, constante_peso)

C = json.loads((RES / "congelada_final.json").read_text(encoding="utf-8"))
SEEDS = CFG["semillas_estabilidad"]
_D = None


def _init():
    global _D
    _D = cargar_todo()


def _train(task):
    kind, seed, beta = task
    ct = _D["ctx"]["test"]
    if kind == "als":
        U = als_scores(ct, **C["als"], semilla=seed)
        return task, U.astype(np.float32)
    if kind == "hibrido":
        hp = C["hibrido"]
        X = matriz_atributos(_D, hp["atributos"])
        m = entrenar_hibrido(ct, X, factores=hp["factores"], lr=hp["lr"], regularizacion=hp["regularizacion"],
                             semilla=seed, checkpoints=[hp["epocas"]])[hp["epocas"]]
        return task, m
    p = C["bpr"]
    modo = "ninguno" if kind == "bpr" else kind
    c = constante_peso(ct, _D["h_fsa"]) if modo == "seen_w" else 1.0
    m = entrenar_bpr_ext(ct, **p, semilla=seed, h=_D["h_fsa"], beta=beta, modo=modo, c_peso=c,
                         checkpoints=[p["epocas"]])[p["epocas"]]
    print("entrenado", task, flush=True)
    return task, m


def overlap(L, Lmp):
    return float(np.mean([len(set(a) & set(b)) / len(a) for a, b in zip(L, Lmp)]))


if __name__ == "__main__":
    d = cargar_todo()
    ct = d["ctx"]["test"]
    cr = restringir(ct, d["completa"])
    tareas = []
    for s in SEEDS:
        tareas += [("als", s, 0), ("bpr", s, 0), ("hibrido", s, 0)]
        betas = {(m, C["beta"][m]) for m in ("seen", "seen_w", "unseen")}
        betas |= {(m, C["beta_restringido"][m]) for m in ("seen", "unseen")}
        tareas += [(m, s, b) for m, b in sorted(betas) if b > 0]
    tareas.sort(key=lambda t: 0 if t[0] in ("seen", "seen_w", "unseen") else 1)
    with Cronometro("entrenamiento test"), mp.Pool(4, initializer=_init) as pool:
        modelos = dict(pool.imap_unordered(_train, tareas))

    s_tf = tfidf_scores(ct, tfidf_items(d, C["tfidf"]["variante"]))
    base_sc = scores_baselines(ct, d)
    filas, ind42, listas42, ind_all = [], [], {}, []
    filas_r, ind42_r = [], []
    for s in SEEDS:
        # Solo se guardan en memoria los cuatro scores base; las variantes se calculan,
        # evaluan y descartan una a una (cada matriz ocupa ~92 MB).
        B = {"als": modelos[("als", s, 0)].astype(np.float64), "bpr": bpr_scores(modelos[("bpr", s, 0)]),
             "hibrido": bpr_scores(modelos[("hibrido", s, 0)])}
        B["blend"] = blend(B[C["blend"]["cf"]], s_tf, ct, C["blend"]["w"])

        def hb(modo, beta):
            return B["bpr"] if beta == 0 else bpr_scores(modelos[(modo, s, beta)])

        S = {"random": lambda: base_sc["random"], "most_popular": lambda: base_sc["most_popular"],
             "mas_saludable": lambda: base_sc["mas_saludable"], "tfidf": lambda: s_tf}
        for b in ("als", "bpr", "hibrido", "blend"):
            S[b] = (lambda b=b: B[b])
        for nombre, m in (("hbpr", "seen"), ("hbpr_w", "seen_w"), ("hbpr_u", "unseen")):
            S[nombre] = (lambda m=m: hb(m, C["beta"][m]))
        for b in ("als", "bpr", "blend", "hibrido"):
            S[f"{b}_aditivo"] = (lambda b=b: aditivo(B[b], ct, C["lambda"][b], d["h_fsa"]))
            S[f"{b}_aditivo_comb"] = (lambda b=b: aditivo(B[b], ct, C["lambda_comb"][b], d["h_comb"]))
        for b in ("als", "bpr"):
            S[f"{b}_multiplicativo"] = (lambda b=b: multiplicativo(B[b], ct, d["fsa"]))
        L = {}
        for nombre, fn in S.items():
            a, ind, L[nombre] = evaluar(fn(), ct, d, nombre, {"semilla": s})
            gc.collect()
            filas.append(a)
            ind_all.append(ind.assign(semilla=s))
            if s == 42:
                ind42.append(ind)
        for nombre in L:
            filas[-len(L) + list(L).index(nombre)]["coincidencia_mostpop"] = overlap(L[nombre], L["most_popular"])
        if s == 42:
            listas42 = L
        # Catalogo restringido a nutricion completa
        R = {k: S[k] for k in ("most_popular", "mas_saludable", "als", "bpr", "blend")}
        R["bpr_aditivo"] = lambda: aditivo(B["bpr"], cr, C["lambda_restringido"]["bpr"], d["h_fsa"])
        R["blend_aditivo"] = lambda: aditivo(B["blend"], cr, C["lambda_restringido"]["blend"], d["h_fsa"])
        R["hbpr"] = lambda: hb("seen", C["beta_restringido"]["seen"])
        R["hbpr_u"] = lambda: hb("unseen", C["beta_restringido"]["unseen"])
        for nombre, fn in R.items():
            a, ind, _ = evaluar(fn(), cr, d, nombre, {"semilla": s, "catalogo": "completo"})
            gc.collect()
            filas_r.append(a)
            if s == 42:
                ind42_r.append(ind)
    res = pd.DataFrame(filas)
    res.to_csv(RES / "comparacion_test_final_semillas.csv", index=False)
    pd.DataFrame(filas_r).to_csv(RES / "catalogo_completo_test_semillas.csv", index=False)
    ind42 = pd.concat(ind42)
    ind42.to_csv(RES / "metricas_por_usuario_test_final.csv", index=False)
    ind42_r = pd.concat(ind42_r)
    ind42_r.to_csv(RES / "metricas_por_usuario_catalogo_completo.csv", index=False)
    np.savez_compressed(RES / "listas_test_semilla42.npz", **listas42)

    # Resumen por semillas (media y desviacion)
    met = ["P@10", "R@10", "nDCG@10", "FSA@10", "WHO@10", "H@10", "Cobertura@10", "completas@10", "coincidencia_mostpop"]
    resumen = res.groupby("metodo", sort=False)[met].agg(["mean", "std"])
    resumen.columns = [f"{a}_{b}" for a, b in resumen.columns]
    resumen.reset_index().to_csv(RES / "comparacion_test_final.csv", index=False)
    print(res[res.semilla == 42][["metodo", "nDCG@10", "FSA@10", "WHO@10", "Cobertura@10", "completas@10",
                                  "coincidencia_mostpop"]].to_string())

    # -------- Inferencia: familia prerregistrada (semilla 42) + estabilidad por semilla
    param = {"als_aditivo": C["lambda"]["als"], "bpr_aditivo": C["lambda"]["bpr"],
             "bpr_aditivo_comb": C["lambda_comb"]["bpr"], "hbpr": C["beta"]["seen"], "hbpr_w": C["beta"]["seen_w"],
             "hbpr_u": C["beta"]["unseen"], "blend_aditivo": C["lambda"]["blend"],
             "hibrido_aditivo": C["lambda"]["hibrido"], "als_multiplicativo": None, "bpr_multiplicativo": None}
    inf = []
    for var, base in CFG["test"]["familia_holm"]:
        for metrica in CFG["test"]["metricas_familia"]:
            a = ind42[ind42.metodo == var].sort_values("user_idx")[metrica].to_numpy()
            b = ind42[ind42.metodo == base].sort_values("user_idx")[metrica].to_numpy()
            dd = a - b
            m, lo, hi = bootstrap_ic(dd)
            delta = C["delta"][base]
            nd_test = float(b.mean()) if metrica == "nDCG@10" else None
            fila = {"variante": var, "base": base, "metrica": metrica, "parametro": param[var],
                    "efecto": m, "ic_inf": lo, "ic_sup": hi, **wilcoxon_info(dd),
                    "incluida_familia": param[var] != 0}
            if metrica == "nDCG@10":
                fila.update(delta=delta, margen=clasificar(lo, hi, delta),
                            delta_test=0.05 * nd_test, margen_sensibilidad=clasificar(lo, hi, 0.05 * nd_test),
                            delta_pct_test=delta / nd_test)
            inf.append(fila)
    inf = pd.DataFrame(inf)
    fam = inf.incluida_familia
    inf["p_holm"] = np.nan
    inf.loc[fam, "p_holm"] = holm(inf.loc[fam, "p_wilcoxon"].to_numpy())
    inf["n_familia"] = int(fam.sum())
    crit = []
    for var in inf.variante.unique():
        r_n = inf[(inf.variante == var) & (inf.metrica == "nDCG@10")].iloc[0]
        r_f = inf[(inf.variante == var) & (inf.metrica == "FSA@10")].iloc[0]
        ok = bool(r_n.incluida_familia and r_n.margen == "dentro" and r_f.efecto < 0 and r_f.p_holm < 0.05)
        crit.append({"variante": var, "cumple_criterio_conjunto": ok})
    inf = inf.merge(pd.DataFrame(crit), on="variante")
    inf.to_csv(RES / "inferencia_test_final.csv", index=False)
    print(inf[["variante", "metrica", "efecto", "ic_inf", "ic_sup", "margen", "p_holm", "cumple_criterio_conjunto"]].to_string())

    # Estabilidad: bootstrap y margen por semilla (bases y variantes reentrenadas con cada semilla)
    ind_all = pd.concat(ind_all)
    est = []
    for s in SEEDS:
        sub = ind_all[ind_all.semilla == s]
        for var, base in CFG["test"]["familia_holm"]:
            fila = {"semilla": s, "variante": var, "base": base}
            for metrica in ("nDCG@10", "FSA@10"):
                a = sub[sub.metodo == var].sort_values("user_idx")[metrica].to_numpy()
                b = sub[sub.metodo == base].sort_values("user_idx")[metrica].to_numpy()
                m, lo, hi = bootstrap_ic(a - b)
                fila.update({f"{metrica}_efecto": m, f"{metrica}_ic_inf": lo, f"{metrica}_ic_sup": hi})
            fila["margen"] = clasificar(fila["nDCG@10_ic_inf"], fila["nDCG@10_ic_sup"], C["delta"][base])
            est.append(fila)
    est = pd.DataFrame(est)
    est.to_csv(RES / "estabilidad_semillas.csv", index=False)
    print(est[["semilla", "variante", "nDCG@10_efecto", "nDCG@10_ic_inf", "nDCG@10_ic_sup", "margen", "FSA@10_efecto"]].to_string())

    # Catalogo restringido: diferencias descriptivas con IC (semilla 42)
    rest = []
    for var, base in (("bpr_aditivo", "bpr"), ("hbpr", "bpr"), ("hbpr_u", "bpr"), ("blend_aditivo", "blend"),
                      ("bpr", "most_popular")):
        for metrica in ("nDCG@10", "FSA@10"):
            a = ind42_r[ind42_r.metodo == var].sort_values("user_idx")[metrica].to_numpy()
            b = ind42_r[ind42_r.metodo == base].sort_values("user_idx")[metrica].to_numpy()
            m, lo, hi = bootstrap_ic(a - b)
            rest.append({"variante": var, "base": base, "metrica": metrica, "efecto": m, "ic_inf": lo, "ic_sup": hi,
                         "n_usuarios": len(a)})
    pd.DataFrame(rest).to_csv(RES / "inferencia_catalogo_completo.csv", index=False)
    print(pd.DataFrame(rest).to_string())
    print(pd.DataFrame(filas_r)[lambda x: x.semilla == 42].to_string())
