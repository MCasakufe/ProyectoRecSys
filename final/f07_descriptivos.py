"""F07: comparaciones descriptivas prerregistradas (fuera de la familia de Holm)."""
import pandas as pd
from comun import CFG, RES, bootstrap_ic, wilcoxon_info

ind = pd.read_csv(RES / "metricas_por_usuario_test_final.csv")
filas = []
for var, base in CFG["test"]["comparaciones_descriptivas_sin_familia"] + [["blend", "most_popular"], ["hbpr_w", "bpr_aditivo_comb"]]:
    for met in ("nDCG@10", "FSA@10"):
        a = ind[ind.metodo == var].sort_values("user_idx")[met].to_numpy()
        b = ind[ind.metodo == base].sort_values("user_idx")[met].to_numpy()
        m, lo, hi = bootstrap_ic(a - b)
        filas.append({"variante": var, "base": base, "metrica": met, "efecto": m, "ic_inf": lo, "ic_sup": hi,
                      **wilcoxon_info(a - b)})
df = pd.DataFrame(filas)
df.to_csv(RES / "comparaciones_descriptivas_test.csv", index=False)
print(df[["variante", "base", "metrica", "efecto", "ic_inf", "ic_sup", "n_pos", "n_neg", "p_wilcoxon"]].to_string())
inf = pd.read_csv(RES / "inferencia_test_final.csv")
print(inf[inf.metrica == "nDCG@10"][["variante", "delta", "delta_test", "delta_pct_test", "margen", "margen_sensibilidad", "n_cero", "n_pos", "n_neg", "p_wilcoxon", "p_signo", "p_holm"]].to_string())
