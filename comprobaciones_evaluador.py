"""Ejemplo aritmético de 03, calculable a mano; no es un experimento.

El notebook llama esta comprobación antes de evaluar los datos reales. No
entrena, no lee entradas ni guarda resultados de los casos pequeños.
"""
from math import log2

import numpy as np
import pandas as pd

from funciones_recetas import contexto_fase, top_k, por_usuario, evaluar_metodo, puntajes_baselines, METODOS


def comprobar_evaluador():
    checks = []
    train = pd.DataFrame({"user_idx": [0, 1, 2], "course_idx": [0, 1, 2]})
    targets = pd.DataFrame({"user_idx": [0, 0, 1, 1, 1, 2], "course_idx": [1, 3, 2, 10, 12, 11]})
    context = contexto_fase(train, targets, fase="validacion", n_usuarios=3, n_recetas=14)
    scores = np.zeros((3, 14))
    scores[context["seen"]] = 1000  # Las vistas deben excluirse pese a su score.
    expected_lists = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                               [0, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                               [0, 1, 3, 4, 5, 6, 7, 8, 9, 10]])
    np.testing.assert_array_equal(top_k(scores, context, k=10), expected_lists)
    checks += ["empate en puesto diez: menor índice", "exclusión de vistos con score alto", "diez índices distintos y válidos"]
    fsa = np.array([12, 4, 5, 6, 7, 8, 9, 10, 11, 12, 4, 5, 6, 7])
    who = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4])
    users = pd.DataFrame({"user_id": [300, 100, 200], "user_idx": [2, 0, 1]})
    indices = np.arange(14)[::-1]
    items = pd.DataFrame({"course_id": 1000 + indices, "course_idx": indices})
    aggregate, individual, recommendations = evaluar_metodo(
        "random", scores, context, usuarios=users, catalogo=items, fsa=fsa, who=who, k=10)
    # Aciertos en 1/3, en 2/10 y ninguno; ideales de 2, 3 y 1 objetivos.
    expected_ndcg = [(1 + 1 / log2(4)) / (1 + 1 / log2(3)),
                     (1 / log2(3) + 1 / log2(11)) / (1 + 1 / log2(3) + 1 / log2(4)), 0]
    expected = np.array([[0.2, 1, expected_ndcg[0], 7.6, 2.9],
                         [0.2, 2 / 3, expected_ndcg[1], 8.4, 2.9],
                         [0, 0, 0, 8.3, 2.8]])
    metrics = ["P@10", "R@10", "nDCG@10", "FSA@10", "WHO@10"]
    np.testing.assert_allclose(individual[metrics], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose([aggregate[key] for key in metrics], expected.mean(axis=0), rtol=1e-12)
    assert aggregate["Cobertura@10"] == 11 / 14
    assert aggregate["n_usuarios"] == 3 and aggregate["n_objetivos_total"] == 6
    assert aggregate["n_recomendaciones"] == 30 and aggregate["n_recetas_catalogo"] == 14
    assert individual.user_id.tolist() == [100, 200, 300]
    assert recommendations.course_id.eq(recommendations.course_idx + 1000).all()
    assert recommendations.user_id.eq(recommendations.user_idx.map({0: 100, 1: 200, 2: 300})).all()
    assert recommendations.groupby("user_idx").posicion.apply(list).tolist() == [list(range(1, 11))] * 3
    checks += ["P/R/nDCG manuales con aciertos en posiciones diferentes y cero aciertos",
               "IDCG con menos de diez objetivos", "FSA/WHO manuales por lista y media entre usuarios",
               "cobertura global 11/14, distinta de la individual 10/14",
               "población y denominadores explícitos", "IDs alineados con mapas barajados y posiciones 1–10"]
    many_targets = {**context, "rel": context["rel"].copy(), "n_rel": context["n_rel"].copy()}
    many_targets["rel"][2] = ~context["seen"][2]
    many_targets["n_rel"][2] = 13
    measured = por_usuario(expected_lists, many_targets, fsa=fsa, who=who, k=10)
    np.testing.assert_allclose(measured.loc[2, ["nDCG@10", "R@10"]].to_numpy(dtype=float),
                               [1, 10 / 13], rtol=1e-12, atol=1e-12)
    checks.append("IDCG limitado a diez cuando hay trece objetivos")

    def rejects(name, action, message):
        try:
            action()
        except ValueError as error:
            assert message in str(error), str(error)
            checks.append(name)
        else:
            raise AssertionError(f"Se aceptó un caso inválido: {name}")

    rejects("usuario sin objetivos en constructor", lambda: contexto_fase(
        train, targets[targets.user_idx != 2], fase="validacion", n_usuarios=3, n_recetas=14), "user_idx=[2]")
    no_targets = {**context, "n_rel": np.array([2, 3, 0])}
    rejects("usuario sin objetivos antes de dividir/indexar", lambda: por_usuario(
        expected_lists, no_targets, fsa=fsa, who=who, k=10), "user_idx=[2]")
    for value in (np.nan, np.inf, -np.inf):
        invalid = scores.copy()
        invalid[0, 11] = value
        rejects(f"score candidato no finito: {value}", lambda: top_k(invalid, context, k=10), "Scores no finitos")
    seen_nan = scores.copy()
    seen_nan[context["seen"]] = np.nan
    np.testing.assert_array_equal(top_k(seen_nan, context, k=10), expected_lists)
    checks.append("un score no finito en vistos excluidos no contamina candidatas")
    invalid = expected_lists.copy()
    invalid[0, -1] = invalid[0, 0]
    rejects("receta duplicada rechazada", lambda: por_usuario(invalid, context, fsa=fsa, who=who, k=10), "repetidos")
    invalid = expected_lists.copy()
    invalid[0, 0] = 0
    rejects("receta vista rechazada", lambda: por_usuario(invalid, context, fsa=fsa, who=who, k=10), "vistas")
    invalid = expected_lists.copy()
    invalid[0, 0] = 14
    rejects("índice inválido rechazado", lambda: por_usuario(invalid, context, fsa=fsa, who=who, k=10), "IDs de receta inválidos")
    rejects("lista corta rechazada", lambda: por_usuario(expected_lists[:, :9], context, fsa=fsa, who=who, k=10), "Tamaño de listas")
    few_candidates = {**context, "seen": context["seen"].copy()}
    few_candidates["seen"][0, :6] = True
    rejects("menos de diez candidatas rechazado", lambda: top_k(scores, few_candidates, k=10), "suficientes candidatas")

    # El constructor de scores ni siquiera recibe los objetivos en esta prueba.
    score_context = {"train": train, "seen": context["seen"]}
    first = puntajes_baselines(score_context, fsa=fsa, who=who, semilla=42)
    second = puntajes_baselines({**score_context, "train": train.iloc[::-1]}, fsa=fsa, who=who, semilla=42)
    assert set(first) == {"random", "most_popular", "mas_saludable"}
    for method in first:
        np.testing.assert_array_equal(first[method], second[method])
    np.testing.assert_array_equal(top_k(first["random"], context, k=10), top_k(second["random"], context, k=10))
    assert (first["most_popular"][:, :3] == 1).all() and (first["most_popular"][:, 3:] == 0).all()
    expected_healthy = np.array([sorted(np.flatnonzero(~seen), key=lambda idx: (fsa[idx], -who[idx], idx))[:10]
                                 for seen in context["seen"]])
    np.testing.assert_array_equal(top_k(first["mas_saludable"], context, k=10), expected_healthy)
    assert len(METODOS) == 10
    checks += ["scores sin acceso a objetivos", "Random repetible con semilla 42 y user_idx estable",
               "popularidad solo de entrenamiento; sin soporte recibe cero, no se elimina",
               "orden saludable exacto FSA/WHO/índice", "diez identificadores estables"]
    return {"estado": "verificado", "tipo": "ejemplo aritmético; no experimento ni resultado de modelos",
            "forma_ejemplo": [3, 14], "ndcg_esperado": expected_ndcg,
            "cobertura_esperada": 11 / 14, "comprobaciones": checks}
