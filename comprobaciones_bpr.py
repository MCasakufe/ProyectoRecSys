"""Comprobaciones pequeñas del núcleo BPR; no sustituyen la grilla de selección."""
import math

import numpy as np
import pandas as pd

from funciones_recetas import actualizar_bpr, entrenar_bpr, muestrear_negativos_bpr


def comprobar_bpr():
    checks = []
    P = np.array([[0.2, -0.1]])
    Q = np.array([[0.1, 0.3], [-0.2, 0.05]])
    bias = np.zeros(2)
    before = float(P[0] @ (Q[0] - Q[1]) + bias[0] - bias[1])
    actualizar_bpr(P, Q, bias, np.array([0]), np.array([0]), np.array([1]),
                   lr=0.001, peso=1.0, regularizacion=0.0)
    after = float(P[0] @ (Q[0] - Q[1]) + bias[0] - bias[1])
    assert after > before
    checks.append("Un paso sin regularización y lr=0.001 aumenta s(u,i)-s(u,j).")

    # Instantánea y suma escalar independiente: usuario/ítems repetidos,
    # ítems en ambos roles y el caso residual i=j. La regularización usa bi/bj previos.
    P0 = np.array([[0.2, -0.1], [0.3, 0.4]])
    Q0 = np.array([[0.1, 0.3], [-0.2, 0.05], [0.2, 0.1]])
    b0 = np.array([0.2, -0.3, 0.1])
    u, i, j = np.array([0, 0, 1, 0]), np.array([0, 1, 0, 2]), np.array([1, 0, 2, 2])
    lr, reg = 0.002, 0.01
    dP, dQ, db = np.zeros_like(P0), np.zeros_like(Q0), np.zeros_like(b0)
    for uu, ii, jj in zip(u, i, j):
        score = float(P0[uu] @ (Q0[ii] - Q0[jj]) + b0[ii] - b0[jj])
        g = 1 / (1 + math.exp(score))
        dP[uu] += lr * (g * (Q0[ii] - Q0[jj]) - reg * P0[uu])
        dQ[ii] += lr * (g * P0[uu] - reg * Q0[ii])
        dQ[jj] += lr * (-g * P0[uu] - reg * Q0[jj])
        db[ii] += lr * (g - reg * b0[ii])
        db[jj] += lr * (-g - reg * b0[jj])
    P, Q, b = P0.copy(), Q0.copy(), b0.copy()
    actualizar_bpr(P, Q, b, u, i, j, lr=lr, peso=1.0, regularizacion=reg)
    for actual, expected in ((P, P0 + dP), (Q, Q0 + dQ), (b, b0 + db)):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
    checks.append("Índices repetidos, roles cruzados e i=j acumulan la suma de gradientes desde parámetros previos, incluidos sesgos.")

    # Caso adverso: todos los candidatos son positivos. No se oculta el residual.
    sampled, stats = muestrear_negativos_bpr(
        np.random.default_rng(42), np.array([0, 0, 0]), np.ones((1, 4), dtype=bool),
        intentos_negativos=5,
    )
    assert len(sampled) == 3 and stats == {
        "pares": 3, "coincidencias_iniciales": 3,
        "extracciones_remuestreo": 15, "coincidencias_residuales": 3,
    }
    checks.append("Extracción inicial más cinco remuestreos: residuales conservados y contados.")

    train = pd.DataFrame({"user_idx": [0, 0, 1, 1], "course_idx": [0, 1, 1, 2], "feedback": 1})
    seen = np.zeros((2, 6), dtype=bool)
    seen[train.user_idx, train.course_idx] = True
    args = dict(factores=4, lr=0.005, regularizacion=0.01, epocas=3,
                batch=3, semilla=42, intentos_negativos=5, init_std=0.1)
    a = entrenar_bpr({"train": train, "seen": seen}, **args)
    b = entrenar_bpr({"train": train, "seen": seen, "rel": ~seen}, beta=0.0,
                     h=np.arange(6), **args)
    for key in ("P", "Q", "bias"):
        np.testing.assert_array_equal(a[key], b[key])
    assert a["incidencias"] == b["incidencias"]
    assert a["sha256_inicializacion"] == b["sha256_inicializacion"]
    checks.append("Semilla fija reproduce factores, sesgos e incidencias; beta=0 no usa h ni objetivos añadidos al contexto.")
    wrong = seen.copy()
    wrong[0, 5] = True
    try:
        entrenar_bpr({"train": train, "seen": wrong}, **args)
    except ValueError:
        pass
    else:
        raise AssertionError("BPR aceptó vistos ajenos al entrenamiento")
    checks.append("Se rechaza un historial que incluye pares ajenos a train.")

    P, Q, bias = np.array([[1000.0]]), np.array([[-1000.0], [1000.0]]), np.zeros(2)
    actualizar_bpr(P, Q, bias, np.array([0]), np.array([0]), np.array([1]),
                   lr=0.001, peso=1.0, regularizacion=0)
    assert all(np.isfinite(x).all() for x in (P, Q, bias))
    checks.append("Sigmoide estable ante diferencia de score de gran magnitud; sin clipping.")
    return {"estado": "verificado", "tipo": "ejemplos numéricos pequeños; no corrida experimental",
            "diferencia_antes": before, "diferencia_despues": after, "comprobaciones": checks}
