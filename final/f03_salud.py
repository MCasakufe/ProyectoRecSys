"""F03: seleccion en validacion de blending, lambda (h_FSA y h_comb), H-BPR (3 variantes),
diagnostico de H-BPR y reseleccion en el catalogo con nutricion completa.
Escribe resultados_final/congelada_final.json, que fija todo antes de test."""
import gc
import itertools
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from comun import (CFG, RES, Cronometro, aditivo, als_scores, blend, bpr_scores, cargar_todo,
                   constante_peso, elegir_salud_comb, elegir_salud_fsa, entrenar_bpr_ext,
                   entrenar_hibrido, evaluar, guardar_json, matriz_atributos, multiplicativo,
                   restringir, scores_baselines, tfidf_items, tfidf_scores)

_D = None
LAMS = CFG["reordenamiento"]["grilla_lambda"]
BETAS = CFG["hbpr"]["grilla_beta"]


def _init():
    global _D
    _D = cargar_todo()


def sel(path):
    g = pd.read_csv(RES / path)
    return g.loc[g.seleccionada].iloc[0].to_dict()


def bpr_params():
    b = sel("grilla_bpr_final.csv")
    return {"factores": int(b["factores"]), "lr": float(b["lr"]), "regularizacion": float(b["regularizacion"]),
            "epocas": int(b["epocas"])}


def _hbpr(args):
    modo, beta = args
    cv = _D["ctx"]["validacion"]
    cr = restringir(cv, _D["completa"])
    p = bpr_params()
    c = constante_peso(cv, _D["h_fsa"]) if modo == "seen_w" else 1.0
    m = entrenar_bpr_ext(cv, **p, semilla=42, h=_D["h_fsa"], beta=beta, modo=modo, c_peso=c,
                         checkpoints=[p["epocas"]])[p["epocas"]]
    s = bpr_scores(m)
    a, _, _ = evaluar(s, cv, _D, f"hbpr_{modo}", {"modo": modo, "beta": beta, "c_peso": c})
    ar, _, _ = evaluar(s, cr, _D, f"hbpr_{modo}", {"modo": modo, "beta": beta, "catalogo": "completo"})
    print("H-BPR", modo, beta, round(a["nDCG@10"], 4), round(a["FSA@10"], 3), flush=True)
    return a, ar, (modo, beta, m)


def curva_lambda(s, ctx, d, nombre, h, hname):
    filas = []
    for lam in LAMS:
        a, _, _ = evaluar(aditivo(s, ctx, lam, h) if lam > 0 else s, ctx, d, nombre,
                          {"lambda": lam, "h": hname})
        filas.append(a)
    return filas


def interp_iso(curva, fsa_obj):
    """nDCG del aditivo a igual FSA@10, por interpolacion lineal de la curva de validacion."""
    c = sorted(curva, key=lambda f: f["FSA@10"])
    x = [f["FSA@10"] for f in c]
    y = [f["nDCG@10"] for f in c]
    return float(np.interp(fsa_obj, x, y))


if __name__ == "__main__":
    d = cargar_todo()
    cv = d["ctx"]["validacion"]
    cr = restringir(cv, d["completa"])
    congelada = {"semilla": 42}

    # ---------- Modelos base en validacion
    a = sel("grilla_als_final.csv")
    als_p = {k: (int(a[k]) if k in ("factores", "alpha", "iteraciones") else float(a[k]))
             for k in ("factores", "regularizacion", "alpha", "iteraciones")}
    bp = bpr_params()
    congelada["als"], congelada["bpr"] = als_p, bp
    with Cronometro("bases val"):
        s_als = als_scores(cv, **als_p, semilla=42)
        m_bpr = entrenar_bpr_ext(cv, **bp, semilla=42, checkpoints=[bp["epocas"]])[bp["epocas"]]
        s_bpr = bpr_scores(m_bpr)
        np.savez_compressed(RES / "bpr_val_final.npz", P=m_bpr[0], Q=m_bpr[1], bias=m_bpr[2])
    tf = sel("grilla_tfidf_final.csv")
    congelada["tfidf"] = {"variante": tf["variante"]}
    s_tf = tfidf_scores(cv, tfidf_items(d, tf["variante"]))
    hb = sel("grilla_hibrido_final.csv")
    hib_p = {"factores": int(hb["factores"]), "lr": float(hb["lr"]), "atributos": hb["atributos"],
             "epocas": int(hb["epocas"])}
    congelada["hibrido"] = {**hib_p, "regularizacion": CFG["contenido"]["hibrido_lightfm_style"]["regularizacion"]}
    with Cronometro("hibrido val"):
        X = matriz_atributos(d, hib_p["atributos"])
        mh = entrenar_hibrido(cv, X, factores=hib_p["factores"], lr=hib_p["lr"],
                              regularizacion=congelada["hibrido"]["regularizacion"], semilla=42,
                              checkpoints=[hib_p["epocas"]])[hib_p["epocas"]]
        s_hib = bpr_scores(mh)

    base_rows = {}
    for nombre, s in (("als", s_als), ("bpr", s_bpr), ("tfidf", s_tf), ("hibrido", s_hib)):
        base_rows[nombre] = evaluar(s, cv, d, nombre)[0]
    for nombre, s in scores_baselines(cv, d).items():
        base_rows[nombre] = evaluar(s, cv, d, nombre)[0]

    # ---------- Blending
    cf = "als" if base_rows["als"]["nDCG@10"] > base_rows["bpr"]["nDCG@10"] else "bpr"
    s_cf = s_als if cf == "als" else s_bpr
    filas_w = []
    for w in CFG["contenido"]["blending"]["grilla_w"]:
        filas_w.append(evaluar(blend(s_cf, s_tf, cv, w), cv, d, "blend", {"w": w, "cf": cf})[0])
    w_sel = max(filas_w, key=lambda f: (f["nDCG@10"], -f["w"]))
    congelada["blend"] = {"cf": cf, "w": w_sel["w"]}
    pd.DataFrame(filas_w).to_csv(RES / "seleccion_w_blend.csv", index=False)
    s_blend = blend(s_cf, s_tf, cv, w_sel["w"])
    base_rows["blend"] = evaluar(s_blend, cv, d, "blend")[0]
    pd.DataFrame(base_rows.values()).to_csv(RES / "bases_validacion_final.csv", index=False)
    print(pd.DataFrame(base_rows.values())[["metodo", "nDCG@10", "FSA@10", "WHO@10", "Cobertura@10"]])

    # ---------- Lambda (h_FSA y h_comb) para cada base, catalogo completo y restringido
    curvas, congelada["lambda"], congelada["lambda_comb"], congelada["lambda_restringido"] = [], {}, {}, {}
    scores_base = {"als": s_als, "bpr": s_bpr, "blend": s_blend, "hibrido": s_hib}
    del s_tf
    gc.collect()
    for nombre, s in scores_base.items():
        gc.collect()
        base = base_rows[nombre]
        cf_ = curva_lambda(s, cv, d, nombre, d["h_fsa"], "fsa")
        cc_ = curva_lambda(s, cv, d, nombre, d["h_comb"], "comb")
        curvas += cf_ + cc_
        congelada["lambda"][nombre] = elegir_salud_fsa(cf_, base["nDCG@10"], base["FSA@10"], "lambda")["lambda"]
        congelada["lambda_comb"][nombre] = elegir_salud_comb(cc_, base["nDCG@10"], base["H@10"], "lambda")["lambda"]
        if nombre in ("bpr", "blend"):
            cr_ = curva_lambda(s, cr, d, nombre, d["h_fsa"], "fsa")
            for f in cr_:
                f["catalogo"] = "completo"
            curvas += cr_
            b0 = cr_[0]
            congelada["lambda_restringido"][nombre] = elegir_salud_fsa(cr_, b0["nDCG@10"], b0["FSA@10"], "lambda")["lambda"]
    curvas_df = pd.DataFrame(curvas)
    curvas_df["catalogo"] = curvas_df.get("catalogo", pd.Series(dtype=str)).fillna("todo")
    curvas_df.to_csv(RES / "seleccion_lambda_final.csv", index=False)
    print("lambda", congelada["lambda"], "comb", congelada["lambda_comb"], "restr", congelada["lambda_restringido"])
    congelada["delta"] = {n: CFG["margen_relativo_delta"] * base_rows[n]["nDCG@10"] for n in scores_base}

    # ---------- H-BPR: tres variantes x grilla beta (en paralelo)
    tareas = [(m, b) for m in ("seen", "seen_w", "unseen") for b in BETAS if b > 0]
    with Cronometro("H-BPR variantes"), mp.Pool(4, initializer=_init) as pool:
        res = pool.map(_hbpr, tareas)
    filas_h, filas_hr, modelos = [], [], {}
    b0 = {**base_rows["bpr"]}
    b0r = evaluar(s_bpr, cr, d, "bpr", {"catalogo": "completo"})[0]
    curva_bpr = [f for f in curvas if f["metodo"] == "bpr" and f["h"] == "fsa" and f.get("catalogo", "todo") == "todo"]
    for modo in ("seen", "seen_w", "unseen"):
        filas_h.append({**b0, "metodo": f"hbpr_{modo}", "modo": modo, "beta": 0.0})
        filas_hr.append({**b0r, "metodo": f"hbpr_{modo}", "modo": modo, "beta": 0.0})
    for a_, ar_, (modo, beta, m) in res:
        a_["ndcg_aditivo_iso_fsa"] = interp_iso(curva_bpr, a_["FSA@10"])
        filas_h.append(a_)
        filas_hr.append(ar_)
        modelos[(modo, beta)] = m
    hdf = pd.DataFrame(filas_h)
    hdf["ventaja_aditivo_pct"] = 100 * (hdf["ndcg_aditivo_iso_fsa"] / hdf["nDCG@10"] - 1)
    hdf.to_csv(RES / "seleccion_beta_final.csv", index=False)
    pd.DataFrame(filas_hr).to_csv(RES / "seleccion_beta_restringido_final.csv", index=False)
    congelada["beta"], congelada["beta_restringido"] = {}, {}
    for modo in ("seen", "seen_w", "unseen"):
        fm = [f for f in filas_h if f["modo"] == modo]
        congelada["beta"][modo] = elegir_salud_fsa(fm, b0["nDCG@10"], b0["FSA@10"], "beta")["beta"]
        fr = [f for f in filas_hr if f["modo"] == modo]
        congelada["beta_restringido"][modo] = elegir_salud_fsa(fr, b0r["nDCG@10"], b0r["FSA@10"], "beta")["beta"]
    print("beta", congelada["beta"], "restr", congelada["beta_restringido"])
    print(hdf[["modo", "beta", "nDCG@10", "FSA@10", "WHO@10", "ndcg_aditivo_iso_fsa", "ventaja_aditivo_pct"]].to_string())

    # ---------- Diagnostico de H-BPR (variante H2 con beta elegido; si beta=0, usar el menor beta>0)
    diag = []
    hsel = congelada["beta"]["seen"] or min(b for b in BETAS if b > 0)
    for modo in ("seen", "seen_w", "unseen"):
        bsel = congelada["beta"][modo] or hsel
        P, Q, bb = modelos[(modo, bsel)]
        Pb, Qb, bbb = m_bpr
        fila = {"modo": modo, "beta": bsel,
                "spearman_bias_h_bpr": float(spearmanr(bbb, d["h_fsa"]).statistic),
                "spearman_bias_h_hbpr": float(spearmanr(bb, d["h_fsa"]).statistic)}
        variantes = {
            "bpr_completo": Pb @ Qb.T + bbb, "hbpr_completo": P @ Q.T + bb,
            "bpr_solo_sesgo": np.broadcast_to(bbb, s_bpr.shape), "hbpr_solo_sesgo": np.broadcast_to(bb, s_bpr.shape),
            "bpr_sin_sesgo": Pb @ Qb.T, "hbpr_sin_sesgo": P @ Q.T,
            "hbpr_factores_con_sesgo_bpr": P @ Q.T + bbb, "bpr_factores_con_sesgo_hbpr": Pb @ Qb.T + bb,
        }
        for k_, s in variantes.items():
            ag = evaluar(s, cv, d, k_)[0]
            fila[f"{k_}_nDCG"] = ag["nDCG@10"]
            fila[f"{k_}_FSA"] = ag["FSA@10"]
        # Correlacion media por usuario entre p_u^T q_i y h en candidatas.
        diag.append(fila)
    guardar_json(RES / "diagnostico_hbpr.json", diag)
    for f in diag:
        print(f)

    # ---------- Multiplicativo (sin parametros) solo registro en validacion
    mult = [evaluar(multiplicativo(scores_base[n], cv, d["fsa"]), cv, d, f"{n}_multiplicativo")[0] for n in ("als", "bpr")]
    pd.DataFrame(mult).to_csv(RES / "multiplicativo_validacion_final.csv", index=False)

    guardar_json(RES / "congelada_final.json", congelada)
    print(congelada)
