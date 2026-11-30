"""F05: analisis explicativos pedidos por la correccion del H2.

1) Most Popular con particion aleatoria 80/20 por usuario frente a la temporal.
2) Deriva de popularidad entre entrenamiento exterior y test.
3) Wilcoxon frente a IC de la media para BPR + aditivo (H2).
4) Margen efectivo de delta en test.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from comun import BASE, RES, cargar_todo, contexto_fase, evaluar, guardar_json, scores_baselines, wilcoxon_info

d = cargar_todo()
part = d["part"]
n_u, n_i = len(d["usuarios"]), len(d["catalogo"])
out = {}

# 1) Particion aleatoria por usuario con el mismo tamano de holdout.
r = np.random.default_rng(42)
part = part.sort_values(["user_idx", "fecha", "course_idx"], kind="stable").reset_index(drop=True)
es_test = np.zeros(len(part), bool)
for u, idx in part.groupby("user_idx").indices.items():
    n = len(idx)
    m = max(1, int(np.round(0.2 * n)))
    es_test[r.choice(idx, m, replace=False)] = True
ctx_rand = contexto_fase(part.loc[~es_test].reset_index(drop=True), part.loc[es_test].reset_index(drop=True),
                         fase="test", n_usuarios=n_u, n_recetas=n_i)
agg_r, _, _ = evaluar(scores_baselines(ctx_rand, d)["most_popular"], ctx_rand, d, "most_popular")
agg_t, _, _ = evaluar(scores_baselines(d["ctx"]["test"], d)["most_popular"], d["ctx"]["test"], d, "most_popular")
out["most_popular"] = {"ndcg_particion_aleatoria": agg_r["nDCG@10"], "ndcg_particion_temporal": agg_t["nDCG@10"],
                       "ndcg_propuesta_H1_aleatoria_75_25": 0.1243}

# 2) Deriva de popularidad.
ct = d["ctx"]["test"]
pop_tr = np.bincount(ct["train"]["course_idx"], minlength=n_i)
pop_te = ct["rel"].sum(0)
pop_rand_te = ctx_rand["rel"].sum(0)
top = np.argsort(-pop_tr, kind="stable")
for k in (10, 36, 100):
    out[f"fraccion_test_en_top{k}_train"] = float(pop_te[top[:k]].sum() / pop_te.sum())
    out[f"fraccion_test_aleatorio_en_top{k}_train"] = float(pop_rand_te[top[:k]].sum() / pop_rand_te.sum())
out["fraccion_train_en_top36"] = float(pop_tr[top[:36]].sum() / pop_tr.sum())
mask = (pop_tr + pop_te) > 0
out["spearman_pop_train_test"] = float(spearmanr(pop_tr[mask], pop_te[mask]).statistic)
# Recetas nuevas: objetivos de test sin interacciones en entrenamiento exterior.
out["fraccion_objetivos_test_sin_soporte"] = float(pop_te[pop_tr == 0].sum() / pop_te.sum())
# Fechas medianas.
fechas = pd.to_datetime(part["fecha"]).groupby(part["split"]).median()
out["fecha_mediana_por_conjunto"] = {k: str(v) for k, v in fechas.items()}

# 3) Wilcoxon vs IC para BPR + aditivo (resultados H2).
m = pd.read_csv(BASE / "resultados/metricas_por_usuario.csv")
a = m[m.metodo == "bpr_aditivo"].sort_values("user_idx")["nDCG@10"].to_numpy()
b = m[m.metodo == "bpr"].sort_values("user_idx")["nDCG@10"].to_numpy()
diff = a - b
out["bpr_aditivo_wilcoxon_vs_media"] = {"media": float(diff.mean()), **wilcoxon_info(diff),
                                         "suma_positivas": float(diff[diff > 0].sum()),
                                         "suma_negativas": float(diff[diff < 0].sum())}

# 4) Margen efectivo.
out["margen_efectivo_test"] = {"delta_bpr": 0.00398639873171282, "ndcg_bpr_test": 0.10001097175373645,
                               "porcentaje": 0.00398639873171282 / 0.10001097175373645}
guardar_json(RES / "explicativos.json", out)
print(pd.Series({k: v for k, v in out.items() if not isinstance(v, dict)}).to_string())
for k, v in out.items():
    if isinstance(v, dict):
        print(k, v)
