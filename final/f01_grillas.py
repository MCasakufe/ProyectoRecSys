"""F01: grillas ampliadas de ALS y BPR en validacion (paralelo)."""
import itertools
import multiprocessing as mp

import numpy as np
import pandas as pd

from comun import CFG, RES, Cronometro, als_scores, bpr_scores, cargar_todo, entrenar_bpr_ext, evaluar

_D = None


def _init():
    global _D
    _D = cargar_todo()


def _als(params):
    f, reg, a, it = params
    cv = _D["ctx"]["validacion"]
    s = als_scores(cv, factores=f, regularizacion=reg, alpha=a, iteraciones=it, semilla=42)
    agg, _, _ = evaluar(s, cv, _D, "als")
    return {"factores": f, "regularizacion": reg, "alpha": a, "iteraciones": it, **agg}


def _bpr(params):
    f, lr, reg = params
    cv = _D["ctx"]["validacion"]
    ep = CFG["bpr"]["grilla"]["epocas"]
    out = entrenar_bpr_ext(cv, factores=f, lr=lr, regularizacion=reg, epocas=max(ep), semilla=42, checkpoints=ep)
    filas = []
    for e in ep:
        agg, _, _ = evaluar(bpr_scores(out[e]), cv, _D, "bpr")
        filas.append({"factores": f, "lr": lr, "regularizacion": reg, "epocas": e, **agg})
    print("BPR listo", params, [round(x["nDCG@10"], 4) for x in filas], flush=True)
    return filas


if __name__ == "__main__":
    ga = CFG["als"]["grilla"]
    gb = CFG["bpr"]["grilla"]
    with mp.Pool(7, initializer=_init) as pool:
        with Cronometro("ALS grilla"):
            als = pd.DataFrame(pool.map(_als, list(itertools.product(
                ga["factores"], ga["regularizacion"], ga["alpha"], ga["iteraciones"]))))
        als = als.sort_values(["nDCG@10", "factores", "regularizacion", "alpha", "iteraciones"],
                              ascending=[False, True, False, True, True]).reset_index(drop=True)
        als["seleccionada"] = False
        als.loc[0, "seleccionada"] = True
        als.to_csv(RES / "grilla_als_final.csv", index=False)
        print(als.head(8).to_string())
        with Cronometro("BPR grilla"):
            # Corridas mas largas primero para equilibrar la carga.
            combos = sorted(itertools.product(gb["factores"], gb["lr"], gb["regularizacion"]), key=lambda x: -x[0])
            filas = [f for lote in pool.imap_unordered(_bpr, combos) for f in lote]
    bpr = pd.DataFrame(filas).sort_values(["nDCG@10", "factores", "regularizacion", "lr", "epocas"],
                                          ascending=[False, True, False, True, True]).reset_index(drop=True)
    bpr["seleccionada"] = False
    bpr.loc[0, "seleccionada"] = True
    bpr.to_csv(RES / "grilla_bpr_final.csv", index=False)
    print(bpr.head(10).to_string())
