"""Utilidades compartidas de la etapa final.

Reutiliza la carga verificada de datos, la particion persistida y las funciones
numericas del avance H2 (funciones_recetas.py). Toda la etapa final escribe en
resultados_final/ y no modifica las salidas del H2.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit
from scipy.stats import wilcoxon, binomtest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from funciones_recetas import (  # noqa: E402
    actualizar_bpr, cargar_config, cargar_datos, contexto_fase, entrenar_als,
    matriz_als_binaria, muestrear_negativos_bpr, reconstruir_fase, verificar_entradas,
)

FINAL = BASE / "final"
RES = BASE / "resultados_final"
FIG = RES / "figuras"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
CFG = json.loads((FINAL / "config_final.json").read_text(encoding="utf-8"))
K = CFG["k"]
METRICAS = ["P@10", "R@10", "nDCG@10", "FSA@10", "WHO@10", "H@10"]


# ----------------------------------------------------------------------------
# Datos y contextos
# ----------------------------------------------------------------------------
def cargar_todo():
    config = cargar_config(BASE)
    verificar_entradas(BASE, config)
    _, recetas, usuarios, catalogo = cargar_datos(BASE, config)
    part = pd.read_csv(BASE / config["rutas"]["particiones"])
    part["user_idx"] = part["user_idx"].astype("int64")
    part["course_idx"] = part["course_idx"].astype("int64")
    n_u, n_i = len(usuarios), len(catalogo)
    ctx = {}
    for fase in ("validacion", "test"):
        tr, ob = reconstruir_fase(part, fase=fase)
        ctx[fase] = contexto_fase(tr, ob, fase=fase, n_usuarios=n_u, n_recetas=n_i)
    fsa = recetas["fsa"].to_numpy(np.float64)
    who = recetas["who"].to_numpy(np.float64)
    datos = {
        "recetas": recetas, "usuarios": usuarios, "catalogo": catalogo, "part": part,
        "ctx": ctx, "fsa": fsa, "who": who,
        "h_fsa": (12 - fsa) / 8, "h_comb": 0.5 * (12 - fsa) / 8 + 0.5 * who / 7,
        "completa": recetas["nutricion_completa_8"].to_numpy(bool),
    }
    return datos


def restringir(ctx, mascara_items):
    """Contexto con candidatas y objetivos limitados a mascara_items; excluye usuarios sin objetivos."""
    rel = ctx["rel"] & mascara_items[None, :]
    usuarios = np.flatnonzero(rel.any(axis=1))
    return {"fase": ctx["fase"], "train": ctx["train"], "seen": ctx["seen"],
            "rel": rel, "n_rel": rel.sum(axis=1), "candidatas_items": mascara_items,
            "usuarios_eval": usuarios}


# ----------------------------------------------------------------------------
# Ranking y metricas (mismas formulas que funciones_recetas.por_usuario)
# ----------------------------------------------------------------------------
def candidatas(ctx):
    cand = ~ctx["seen"]
    if "candidatas_items" in ctx:
        cand = cand & ctx["candidatas_items"][None, :]
    return cand


def topk(scores, ctx, k=K):
    cand = candidatas(ctx)
    masked = np.where(cand, np.asarray(scores, dtype=np.float64), -np.inf)
    # Columnas en indice ascendente: argsort estable resuelve empates por course_idx.
    return np.argsort(-masked, axis=1, kind="stable")[:, :k]


def metricas_usuario(listas, ctx, datos, usuarios=None):
    rel = ctx["rel"]
    n_rel = ctx["n_rel"]
    if usuarios is None:
        usuarios = ctx.get("usuarios_eval", np.arange(rel.shape[0]))
    L = listas[usuarios]
    hits = np.take_along_axis(rel[usuarios], L, axis=1).astype(float)
    disc = 1 / np.log2(np.arange(2, K + 2))
    nr = n_rel[usuarios]
    ideal = np.cumsum(disc)[np.minimum(nr, K) - 1]
    return pd.DataFrame({
        "user_idx": usuarios, "n_objetivos": nr,
        "P@10": hits.sum(1) / K, "R@10": hits.sum(1) / nr,
        "nDCG@10": (hits * disc).sum(1) / ideal,
        "FSA@10": datos["fsa"][L].mean(1), "WHO@10": datos["who"][L].mean(1),
        "H@10": datos["h_comb"][L].mean(1),
        "completas@10": datos["completa"][L].mean(1),
    })


def evaluar(scores, ctx, datos, metodo, extra=None, listas=None):
    if listas is None:
        listas = topk(scores, ctx)
    ind = metricas_usuario(listas, ctx, datos)
    usuarios = ctx.get("usuarios_eval", np.arange(listas.shape[0]))
    elegibles = ctx.get("candidatas_items")
    n_elegibles = ctx["seen"].shape[1] if elegibles is None else np.count_nonzero(elegibles)
    agg = {"metodo": metodo, "fase": ctx["fase"], **ind[METRICAS + ["completas@10"]].mean().to_dict(),
           "Cobertura@10": len(np.unique(listas[usuarios])) / n_elegibles,
           "n_usuarios": int(len(usuarios))}
    if extra:
        agg.update(extra)
    ind.insert(0, "metodo", metodo)
    return agg, ind, listas


def normalizar(scores, cand):
    s = np.where(cand, np.asarray(scores, dtype=np.float64), np.nan)
    lo = np.nanmin(s, axis=1, keepdims=True)
    hi = np.nanmax(s, axis=1, keepdims=True)
    span = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(span > 0, (s - lo) / np.where(span > 0, span, 1), 0.0)
    return np.where(cand, r, 0.0)


def aditivo(scores, ctx, lam, h):
    cand = candidatas(ctx)
    r = normalizar(scores, cand)
    return np.where(cand, (1 - lam) * r + lam * h[None, :], 0.0)


def multiplicativo(scores, ctx, fsa):
    cand = candidatas(ctx)
    r = normalizar(scores, cand)
    return np.where(cand, r * (13 - fsa)[None, :], 0.0)


def blend(s_cf, s_cb, ctx, w):
    cand = candidatas(ctx)
    return np.where(cand, (1 - w) * normalizar(s_cf, cand) + w * normalizar(s_cb, cand), 0.0)


# ----------------------------------------------------------------------------
# Baselines y modelos
# ----------------------------------------------------------------------------
def scores_baselines(ctx, datos, semilla=42):
    n_u, n_i = ctx["seen"].shape
    pop = np.bincount(ctx["train"]["course_idx"], minlength=n_i).astype(float)
    idx = np.arange(n_i)
    orden = np.lexsort((idx, -datos["who"], datos["fsa"]))
    sano = np.empty(n_i)
    sano[orden] = -np.arange(n_i)
    return {"random": np.random.default_rng(semilla).random((n_u, n_i)),
            "most_popular": np.broadcast_to(pop, (n_u, n_i)),
            "mas_saludable": np.broadcast_to(sano, (n_u, n_i))}


def als_scores(ctx, *, factores, regularizacion, alpha, iteraciones, semilla):
    n_u, n_i = ctx["seen"].shape
    m = matriz_als_binaria(ctx["train"], n_usuarios=n_u, n_recetas=n_i)
    model, _ = entrenar_als(m, factores=factores, regularizacion=regularizacion, alpha=alpha,
                            iteraciones=iteraciones, semilla=semilla, hilos=1, hilos_blas=1)
    return np.asarray(model.user_factors) @ np.asarray(model.item_factors).T


def _indptr_items(tu, ti, n_users):
    indptr = np.concatenate([[0], np.cumsum(np.bincount(tu, minlength=n_users))])
    items_u = ti[np.argsort(tu, kind="stable")]
    return indptr, items_u


def constante_peso(ctx, h, semilla=0, n=400_000):
    """c = media de |h_a - h_b| entre pares de positivas del mismo usuario con h distinto."""
    tu = ctx["train"]["user_idx"].to_numpy()
    ti = ctx["train"]["course_idx"].to_numpy()
    indptr, items_u = _indptr_items(tu, ti, ctx["seen"].shape[0])
    r = np.random.default_rng(semilla)
    pos = r.integers(0, len(tu), n)
    u, i = tu[pos], ti[pos]
    n_pos = indptr[u + 1] - indptr[u]
    o = items_u[indptr[u] + (r.random(n) * n_pos).astype(int)]
    d = np.abs(h[i] - h[o])
    return float(d[d > 0].mean())


def entrenar_bpr_ext(ctx, *, factores, lr, regularizacion, epocas, semilla, batch=1024,
                     intentos_negativos=5, init_std=0.1, h=None, beta=0.0, modo="ninguno",
                     c_peso=1.0, checkpoints=None):
    """BPR / H-BPR / H-BPR-w / H-BPR-u.

    Con modo='ninguno' o 'seen' reproduce exactamente funciones_recetas.entrenar_bpr
    (mismo orden de sorteos). 'seen_w' pondera el gradiente nutricional por
    |h_a-h_b|/c. 'unseen' toma el par nutricional entre dos recetas no vistas.
    Devuelve un dict {epoca: (P, Q, bias)} para los checkpoints pedidos.
    """
    vistos = ctx["seen"]
    n_users, n_items = vistos.shape
    tu = ctx["train"]["user_idx"].to_numpy()
    ti = ctx["train"]["course_idx"].to_numpy()
    r = np.random.default_rng(semilla)
    P = r.normal(0, init_std, (n_users, factores))
    Q = r.normal(0, init_std, (n_items, factores))
    bias = np.zeros(n_items)
    activo = beta > 0 and modo != "ninguno"
    if activo:
        indptr, items_u = _indptr_items(tu, ti, n_users)
    checkpoints = set(checkpoints or [epocas])
    out = {}
    for epoch in range(1, max(checkpoints) + 1):
        perm = r.permutation(len(tu))
        for start in range(0, len(perm), batch):
            pos = perm[start:start + batch]
            u, i = tu[pos], ti[pos]
            j, _ = muestrear_negativos_bpr(r, u, vistos, intentos_negativos=intentos_negativos)
            actualizar_bpr(P, Q, bias, u, i, j, lr=lr, peso=1.0, regularizacion=regularizacion)
            if not activo:
                continue
            if modo in ("seen", "seen_w"):
                n_pos = indptr[u + 1] - indptr[u]
                other = items_u[indptr[u] + (r.random(len(u)) * n_pos).astype(int)]
                a0 = i
            else:  # unseen: dos recetas no vistas
                a0, _ = muestrear_negativos_bpr(r, u, vistos, intentos_negativos=intentos_negativos)
                other, _ = muestrear_negativos_bpr(r, u, vistos, intentos_negativos=intentos_negativos)
            sano = np.where(h[a0] >= h[other], a0, other)
            menos = np.where(h[a0] >= h[other], other, a0)
            dif = h[sano] > h[menos]
            if modo == "seen_w":
                peso = beta * (h[sano] - h[menos])[dif] / c_peso
            else:
                peso = beta
            actualizar_bpr(P, Q, bias, u[dif], sano[dif], menos[dif], lr=lr, peso=peso,
                           regularizacion=0.0)
        if not (np.isfinite(P).all() and np.isfinite(Q).all()):
            raise FloatingPointError("BPR no finito")
        if epoch in checkpoints:
            out[epoch] = (P.copy(), Q.copy(), bias.copy())
    return out


def bpr_scores(PQb):
    P, Q, b = PQb
    return P @ Q.T + b[None, :]


# ---------------------------- Hibrido estilo LightFM ---------------------------
def matriz_atributos(datos, conjunto, min_df=5):
    rec = datos["recetas"]
    n_i = len(rec)
    filas, cols, vocab = [], [], {}

    def add(i, tok):
        if tok not in vocab:
            vocab[tok] = len(vocab)
        filas.append(i)
        cols.append(vocab[tok])

    toks_por_item = []
    for i, row in enumerate(rec.itertuples(index=False)):
        toks = {f"cat:{row.category}"}
        if isinstance(row.tags, str):
            toks |= {f"tag:{t.strip()}" for t in row.tags.split(";") if t.strip()}
        if conjunto == "tags_cat_ing" and isinstance(row.ingredients, str):
            toks |= {f"ing:{t.strip().lower()}" for t in row.ingredients.split("^") if t.strip()}
        toks_por_item.append(toks)
    from collections import Counter
    df = Counter(t for s in toks_por_item for t in s)
    for i, toks in enumerate(toks_por_item):
        add(i, f"id:{i}")
        for t in sorted(toks):
            if df[t] >= min_df:
                add(i, t)
    X = sp.csr_matrix((np.ones(len(filas)), (filas, cols)), shape=(n_i, len(vocab)))
    X = sp.diags(1 / np.asarray(X.sum(1)).ravel()) @ X
    return X.tocsr()


def entrenar_hibrido(ctx, X, *, factores, lr, regularizacion, semilla, checkpoints,
                     batch=1024, intentos_negativos=5, init_std=0.1):
    vistos = ctx["seen"]
    n_users = vistos.shape[0]
    n_f = X.shape[1]
    tu = ctx["train"]["user_idx"].to_numpy()
    ti = ctx["train"]["course_idx"].to_numpy()
    r = np.random.default_rng(semilla)
    P = r.normal(0, init_std, (n_users, factores))
    E = r.normal(0, init_std, (n_f, factores))
    bE = np.zeros(n_f)
    XT = X.T.tocsr()
    out = {}
    for epoch in range(1, max(checkpoints) + 1):
        perm = r.permutation(len(tu))
        for start in range(0, len(perm), batch):
            pos = perm[start:start + batch]
            u, i = tu[pos], ti[pos]
            j, _ = muestrear_negativos_bpr(r, u, vistos, intentos_negativos=intentos_negativos)
            Xi, Xj = X[i], X[j]
            qi, qj = Xi @ E, Xj @ E
            bi, bj = Xi @ bE, Xj @ bE
            pu = P[u].copy()
            g = expit(-(np.sum(pu * (qi - qj), axis=1) + bi - bj))
            np.add.at(P, u, lr * (g[:, None] * (qi - qj) - regularizacion * pu))
            D = (Xi - Xj)
            gradE = D.T @ (g[:, None] * pu)
            gradb = D.T @ g
            touched = np.unique(D.indices)
            E += lr * gradE
            bE += lr * gradb
            E[touched] -= lr * regularizacion * E[touched]
            bE[touched] -= lr * regularizacion * bE[touched]
        if not np.isfinite(E).all():
            raise FloatingPointError("Hibrido no finito")
        if epoch in checkpoints:
            out[epoch] = (P.copy(), np.asarray(X @ E), np.asarray(X @ bE).ravel())
    return out


# ------------------------------------ TF-IDF -----------------------------------
def tfidf_items(datos, variante):
    from sklearn.feature_extraction.text import TfidfVectorizer
    rec = datos["recetas"]
    ing = rec["ingredients"].fillna("").str.replace("^", " ", regex=False)
    if variante == "ing":
        textos = ing
    else:
        tags = rec["tags"].fillna("").str.replace(";", " ", regex=False).str.replace("-", "_", regex=False)
        textos = ing + " " + tags + " cat_" + rec["category"].fillna("")
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True, norm="l2", token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z_]+\b")
    return vec.fit_transform(textos).tocsr()


def tfidf_scores(ctx, Xi):
    n_u, n_i = ctx["seen"].shape
    tr = ctx["train"]
    R = sp.csr_matrix((np.ones(len(tr)), (tr["user_idx"], tr["course_idx"])), shape=(n_u, n_i))
    prof = R @ Xi
    norms = np.sqrt(np.asarray(prof.multiply(prof).sum(1))).ravel()
    prof = sp.diags(1 / np.maximum(norms, 1e-12)) @ prof
    return np.asarray((prof @ Xi.T).todense())


# ----------------------------------------------------------------------------
# Seleccion
# ----------------------------------------------------------------------------
def elegir_salud_fsa(filas, ndcg_base, fsa_base, param, retencion=0.95):
    adm = [f for f in filas if f["nDCG@10"] >= retencion * ndcg_base]
    if not any(f["FSA@10"] < fsa_base for f in adm):
        return next(f for f in filas if f[param] == 0)
    return min(adm, key=lambda f: (f["FSA@10"], -f["WHO@10"], -f["nDCG@10"], f[param]))


def elegir_salud_comb(filas, ndcg_base, h_base, param, retencion=0.95):
    adm = [f for f in filas if f["nDCG@10"] >= retencion * ndcg_base]
    if not any(f["H@10"] > h_base for f in adm):
        return next(f for f in filas if f[param] == 0)
    return min(adm, key=lambda f: (-f["H@10"], -f["nDCG@10"], f[param]))


# ----------------------------------------------------------------------------
# Inferencia
# ----------------------------------------------------------------------------
def bootstrap_ic(d, replicas=2000, semilla=42, nivel=0.95):
    d = np.asarray(d, float)
    idx = np.random.default_rng(semilla).integers(0, len(d), size=(replicas, len(d)))
    m = d[idx].mean(1)
    a = (1 - nivel) / 2
    lo, hi = np.quantile(m, [a, 1 - a], method="linear")
    return float(d.mean()), float(lo), float(hi)


def wilcoxon_info(d):
    d = np.asarray(d, float)
    nz = d[d != 0]
    info = {"n_cero": int((d == 0).sum()), "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum()),
            "media_no_nulas": float(nz.mean()) if len(nz) else 0.0,
            "mediana_no_nulas": float(np.median(nz)) if len(nz) else 0.0}
    if len(nz) == 0:
        info.update(p_wilcoxon=1.0, p_signo=1.0)
        return info
    t = wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="asymptotic")
    info["p_wilcoxon"] = float(t.pvalue)
    info["p_signo"] = float(binomtest(info["n_pos"], info["n_pos"] + info["n_neg"], 0.5).pvalue)
    return info


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p, kind="stable")
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    out = np.empty_like(adj)
    out[o] = adj
    return out


def clasificar(lo, hi, delta):
    if lo >= -delta:
        return "dentro"
    if hi < -delta:
        return "superior"
    return "inconcluso"


def guardar_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


class Cronometro:
    def __init__(self, nombre):
        self.nombre = nombre

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        print(f"[{self.nombre}] {time.perf_counter() - self.t:.1f}s", flush=True)
