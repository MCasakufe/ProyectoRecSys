"""Ejemplos numéricos de 06; no sustituyen las 24 evaluaciones completas."""
import numpy as np

from funciones_recetas import normalizar, aditivo, multiplicativo, top_k
from seleccion_lambda import elegir_lambda


def comprobar_reordenamientos():
    checks = []
    seen = np.zeros((2, 14), dtype=bool)
    seen[0, 0], seen[1, 2] = True, True
    candidates = ~seen
    scores = np.vstack((np.arange(14, dtype=float), np.full(14, 7.0)))
    scores[seen] = np.nan
    context = {'seen': seen}
    normalized = normalizar(scores, fase='validacion', candidatas=candidates)
    np.testing.assert_allclose(normalized[0, 1:], np.arange(13)/12, rtol=0, atol=1e-15)
    assert (normalized[1] == 0).all() and np.isfinite(normalized).all()
    changed = scores.copy(); changed[seen] = [-np.inf, 1e300]
    with np.errstate(all='raise'):
        np.testing.assert_array_equal(normalized, normalizar(changed, fase='validacion', candidatas=candidates))
    checks.append('Min–max manual sobre candidatas, rango cero a cero; vistos NaN/inf/extremos no intervienen.')
    fsa = np.array([12, 4, 4, 6, 8, 12, 10, 5, 9, 11, 7, 4, 8, 12], dtype=float)
    h = (12-fsa)/8
    zero = aditivo(scores, fase='validacion', candidatas=candidates, lam=0, h=h)
    np.testing.assert_array_equal(top_k(zero, context, k=10), top_k(scores, context, k=10))
    checks.append('Lambda cero reproduce exactamente base y score constante, incluidos empates en puesto diez.')
    one = aditivo(scores, fase='validacion', candidatas=candidates, lam=1, h=h)
    expected = []
    for row in candidates:
        indices = np.flatnonzero(row)
        expected.append(indices[np.lexsort((indices, fsa[indices]))[:10]])
    np.testing.assert_array_equal(top_k(one, context, k=10), np.array(expected))
    altered = scores.copy(); altered[candidates] *= -100
    np.testing.assert_array_equal(one, aditivo(altered, fase='validacion', candidatas=candidates, lam=1, h=h))
    who = np.arange(14)
    indices = np.flatnonzero(candidates[0])
    healthy_order = indices[np.lexsort((indices, -who[indices], fsa[indices]))[:10]]
    assert not np.array_equal(healthy_order, expected[0])
    checks.append('Lambda uno usa solo h/índice, es independiente del score base y puede diferir de Más saludable por WHO.')
    small_scores = np.array([[np.nan, 10., 20., 30.]])
    small_candidates = np.array([[False, True, True, True]])
    mult = multiplicativo(small_scores, fase='validacion', candidatas=small_candidates,
                         fsa=np.array([4, 4, 8, 12]))
    np.testing.assert_array_equal(mult, [[0, 0, 2.5, 1]])
    assert (multiplicativo(scores[1:], fase='validacion', candidatas=candidates[1:], fsa=fsa) == 0).all()
    checks.append('Multiplicativo FSA calculado a mano; sin parámetro extra ni WHO; rango cero produce ceros.')
    rows = [
        {'lambda': 0., 'nDCG@10': .1, 'FSA@10': 9., 'WHO@10': 1.},
        {'lambda': .1, 'nDCG@10': .096, 'FSA@10': 8., 'WHO@10': 3.},
        {'lambda': .2, 'nDCG@10': .095, 'FSA@10': 8., 'WHO@10': 4.},
        {'lambda': .3, 'nDCG@10': .097, 'FSA@10': 8., 'WHO@10': 4.},
        {'lambda': .4, 'nDCG@10': .097, 'FSA@10': 8., 'WHO@10': 4.},
        {'lambda': .5, 'nDCG@10': .094, 'FSA@10': 4., 'WHO@10': 7.},
    ]
    winner, _ = elegir_lambda(rows, ndcg_base=.1, fsa_base=9., retencion=.95)
    assert winner['lambda'] == .3
    same = [dict(r, **{'FSA@10': 9.}) for r in rows]
    winner, reason = elegir_lambda(same, ndcg_base=.1, fsa_base=9., retencion=.95)
    assert winner['lambda'] == 0 and reason == 'sin_mejora_fsa_estricta_admisible'
    checks.append('Regla de retención y desempates FSA/WHO/nDCG/lambda; igualdad de FSA devuelve lambda cero.')
    bad = scores.copy(); bad[0, 1] = np.inf
    try:
        normalizar(bad, fase='validacion', candidatas=candidates)
    except ValueError:
        pass
    else:
        raise AssertionError('Se aceptó score candidato no finito')
    checks.append('Un score candidato no finito se rechaza explícitamente.')
    return {'estado': 'verificado', 'tipo': 'ejemplos numéricos pequeños; no experimento', 'comprobaciones': checks}
