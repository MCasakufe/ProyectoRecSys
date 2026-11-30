"""F02: TF-IDF (contenido) e hibrido estilo LightFM en validacion."""
import itertools
import multiprocessing as mp

import numpy as np
import pandas as pd

from comun import (CFG, RES, Cronometro, bpr_scores, cargar_todo, entrenar_hibrido, evaluar,
                   matriz_atributos, tfidf_items, tfidf_scores)

_D = None


def _init():
    global _D
    _D = cargar_todo()


def _hib(params):
    f, lr, at = params
    cv = _D["ctx"]["validacion"]
    g = CFG["contenido"]["hibrido_lightfm_style"]
    X = matriz_atributos(_D, at)
    out = entrenar_hibrido(cv, X, factores=f, lr=lr, regularizacion=g["regularizacion"], semilla=42,
                           checkpoints=g["grilla"]["epocas"])
    filas = []
    for e, m in out.items():
        agg, _, _ = evaluar(bpr_scores(m), cv, _D, "hibrido")
        filas.append({"factores": f, "lr": lr, "atributos": at, "epocas": e, "n_atributos": X.shape[1], **agg})
    print("hibrido", params, [round(x["nDCG@10"], 4) for x in filas], flush=True)
    return filas


if __name__ == "__main__":
    d = cargar_todo()
    cv = d["ctx"]["validacion"]
    filas = []
    for var in CFG["contenido"]["tfidf"]["variantes"]:
        X = tfidf_items(d, var)
        agg, _, _ = evaluar(tfidf_scores(cv, X), cv, d, "tfidf", {"variante": var, "n_terminos": X.shape[1]})
        filas.append(agg)
    tf = pd.DataFrame(filas).sort_values("nDCG@10", ascending=False).reset_index(drop=True)
    tf["seleccionada"] = [True] + [False] * (len(tf) - 1)
    tf.to_csv(RES / "grilla_tfidf_final.csv", index=False)
    print(tf.to_string())
    g = CFG["contenido"]["hibrido_lightfm_style"]["grilla"]
    with Cronometro("hibrido"), mp.Pool(min(4, len(g["factores"]) * len(g["lr"]) * len(g["atributos"])),
                                         initializer=_init) as pool:
        res = [f for lote in pool.imap_unordered(_hib, list(itertools.product(g["factores"], g["lr"], g["atributos"])))
               for f in lote]
    hb = pd.DataFrame(res).sort_values(["nDCG@10", "factores", "lr", "epocas"],
                                       ascending=[False, True, True, True]).reset_index(drop=True)
    hb["seleccionada"] = False
    hb.loc[0, "seleccionada"] = True
    hb.to_csv(RES / "grilla_hibrido_final.csv", index=False)
    print(hb.head(10).to_string())
