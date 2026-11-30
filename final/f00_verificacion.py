"""Comprueba que las utilidades finales reproducen exactamente las cifras H2."""
import numpy as np
from comun import *

d = cargar_todo()
ct, cv = d["ctx"]["test"], d["ctx"]["validacion"]
z = np.load(BASE / "resultados/bpr_entrenamiento_exterior.npz")
agg, _, _ = evaluar(z["P"] @ z["Q"].T + z["bias"][None], ct, d, "bpr")
print("BPR test nDCG", agg["nDCG@10"], "esperado 0.10001097175373645")
assert abs(agg["nDCG@10"] - 0.10001097175373645) < 1e-12
agg, _, _ = evaluar(aditivo(z["P"] @ z["Q"].T + z["bias"][None], ct, 0.1, d["h_fsa"]), ct, d, "bpr_ad")
print("BPR+ad test nDCG", agg["nDCG@10"], agg["FSA@10"])
assert abs(agg["nDCG@10"] - 0.09833264639763147) < 1e-12
b = scores_baselines(ct, d)
agg, _, _ = evaluar(b["most_popular"], ct, d, "mp"); print("MP", agg["nDCG@10"])
assert abs(agg["nDCG@10"] - 0.10042767134800876) < 1e-12
with Cronometro("bpr val 40 ep"):
    m = entrenar_bpr_ext(cv, factores=64, lr=0.005, regularizacion=0.001, epocas=40, semilla=42)
zv = np.load(BASE / "resultados/bpr_train_interno_validacion.npz")
print("max |dP|", np.abs(m[40][0] - zv["P"]).max())
assert np.allclose(m[40][0], zv["P"], atol=1e-10)
zh = np.load(BASE / "resultados/hbpr_train_interno_validacion.npz")
with Cronometro("hbpr val"):
    mh = entrenar_bpr_ext(cv, factores=64, lr=0.005, regularizacion=0.001, epocas=40, semilla=42,
                          h=d["h_fsa"], beta=0.01, modo="seen")
print("max |dP| hbpr", np.abs(mh[40][0] - zh["P"]).max())
assert np.allclose(mh[40][0], zh["P"], atol=1e-10)
print("OK: reproduce H2")
