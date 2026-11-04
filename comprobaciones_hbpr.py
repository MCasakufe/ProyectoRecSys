"""Casos pequeños de H-BPR; no sustituyen los seis ajustes completos beta>0."""
import hashlib
from unittest.mock import patch

import numpy as np
import pandas as pd

from funciones_recetas import actualizar_bpr, entrenar_bpr, muestrear_pares_nutricionales
from comprobaciones_bpr import comprobar_bpr


def comprobar_hbpr(base):
    # Fixture numérico de 07, anterior a la extensión. No requiere resultados previos.
    reference = {
        'train': {'user_idx':[0,0,1,1], 'course_idx':[0,1,1,2], 'feedback':[1,1,1,1]},
        'dimensiones':[2,6],
        'parametros': {'factores':4,'lr':.005,'regularizacion':.01,'epocas':3,'batch':3,
                       'semilla':42,'intentos_negativos':5,'init_std':.1},
        'sha256_parametros_finales': {
            'P':'8124b1f2544ddd910a52f83b069235e8593ff00a8f48bdf6a52fe8433620bca2',
            'Q':'c5acf80d572c4f17c7112ca4fb25f96e8e2c0ffd31f4ae158368cd7ead845b84',
            'bias':'0127ee2905b0144b2b1fdd75022ce6b35ceb5d22739d665dcbd4b70cbeda5819'}}
    train = pd.DataFrame(reference['train'])
    seen = np.zeros(reference['dimensiones'], dtype=bool)
    seen[train.user_idx, train.course_idx] = True
    factory = np.random.default_rng

    class CountingRNG:
        def __init__(self):
            self.rng = factory(42)
            self.nutrition_calls = 0

        def random(self, size):
            self.nutrition_calls += 1
            return self.rng.random(size)

        def __getattr__(self, key):
            return getattr(self.rng, key)

    proxy = CountingRNG()
    with patch('funciones_recetas.np.random.default_rng', return_value=proxy):
        zero = entrenar_bpr({'train': train, 'seen': seen}, beta=0, h=np.arange(6),
                           **reference['parametros'])
    assert proxy.nutrition_calls == 0
    for key in ('P', 'Q', 'bias'):
        assert hashlib.sha256(zero[key].tobytes()).hexdigest() == reference['sha256_parametros_finales'][key]
    assert zero['incidencias']['pares_nutricionales_propuestos'] == 0
    checks = ['Beta cero reproduce exactamente P/Q/bias del BPR pequeño previo a la extensión, sin sorteos nutricionales.']

    class FixedRNG:
        def __init__(self): self.calls = 0
        def random(self, size):
            self.calls += 1
            assert size == 6
            return np.array([.9, .1, .9, .1, .1, .1])

    u = np.array([0, 0, 1, 1, 0, 1])
    i = np.array([0, 1, 2, 3, 0, 2])
    indptr = np.array([0, 2, 4]); items = np.array([0, 1, 2, 3])
    h = np.array([1., .5, .75, .75])
    rng = FixedRNG()
    a, b, valid, stats = muestrear_pares_nutricionales(rng, u, i, h=h, indptr=indptr, items_u=items)
    history = np.array([[True, True, False, False], [False, False, True, True]])
    assert (history[u, a] & history[u, b]).all()
    assert (h[a[valid]] > h[b[valid]]).all()
    assert rng.calls == 1 and stats == {
        'pares_nutricionales_propuestos': 6, 'pares_nutricionales_actualizados': 2,
        'pares_nutricionales_descartados': 4, 'pares_nutricionales_misma_receta': 2,
        'pares_nutricionales_empate_distintos': 2,
    }
    checks.append('Un solo sorteo por ancla; ambos ítems pertenecen al historial del mismo usuario; orden favorece menor FSA.')
    checks.append('Misma receta y empates FSA distintos se descartan sin un segundo sorteo.')
    P = np.array([[.2, -.1], [.3, .1]])
    Q = np.array([[.1, .3], [-.2, .05], [.2, -.1], [.4, .3]])
    bias = np.zeros(4)
    before = float(P[0]@(Q[0]-Q[1])+bias[0]-bias[1])
    P0, Q0, b0 = P.copy(), Q.copy(), bias.copy()
    actualizar_bpr(P, Q, bias, np.array([0]), np.array([0]), np.array([1]),
                   lr=.001, peso=.1, regularizacion=0)
    after = float(P[0]@(Q[0]-Q[1])+bias[0]-bias[1])
    assert after > before
    checks.append('Paso nutricional aislado, beta=0.1 y lr=0.001 aumenta score de menor FSA frente al otro, incluido sesgo.')
    P2, Q2, b2 = P0.copy(), Q0.copy(), b0.copy()
    actualizar_bpr(P2, Q2, b2, np.array([0]), np.array([0]), np.array([1]),
                   lr=.001, peso=.2, regularizacion=0)
    for updated, double, initial in ((P, P2, P0), (Q, Q2, Q0), (bias, b2, b0)):
        np.testing.assert_allclose(double-initial, 2*(updated-initial), rtol=0, atol=1e-15)
    checks.append('El gradiente nutricional escala solo con beta; no hay regularización adicional ni peso por diferencia de FSA.')
    tied = ~valid
    Pt, Qt, bt = P0.copy(), Q0.copy(), b0.copy()
    # La máscara del entrenador no envía los pares empatados al actualizador.
    empty = valid[tied]
    actualizar_bpr(Pt, Qt, bt, u[tied][empty], a[tied][empty], b[tied][empty],
                   lr=.001, peso=.1, regularizacion=0)
    for actual, initial in ((Pt, P0), (Qt, Q0), (bt, b0)):
        np.testing.assert_array_equal(actual, initial)
    checks.append('Pares empatados no modifican P, Q ni sesgos.')
    bpr_checks = comprobar_bpr()
    assert bpr_checks['estado'] == 'verificado'
    from seleccion_beta import elegir_beta
    rows = [{'beta': 0, 'nDCG@10': .1, 'FSA@10': 9., 'WHO@10': 1.},
            {'beta': .01, 'nDCG@10': .096, 'FSA@10': 8., 'WHO@10': 4.},
            {'beta': .02, 'nDCG@10': .097, 'FSA@10': 8., 'WHO@10': 4.},
            {'beta': .05, 'nDCG@10': .097, 'FSA@10': 8., 'WHO@10': 4.},
            {'beta': .10, 'nDCG@10': .094, 'FSA@10': 4., 'WHO@10': 7.}]
    assert elegir_beta(rows, ndcg_bpr=.1, fsa_bpr=9., retencion=.95)[0]['beta'] == .02
    equal = [dict(row, **{'FSA@10':9.}) for row in rows]
    assert elegir_beta(equal, ndcg_bpr=.1, fsa_bpr=9., retencion=.95)[0]['beta'] == 0
    checks.append('Selección usa BPR fijo, retención y desempates completos; igualdad de FSA devuelve beta cero.')
    return {'estado': 'verificado', 'tipo': 'casos numéricos pequeños; no corrida experimental',
            'diferencia_nutricional_antes': before, 'diferencia_nutricional_despues': after,
            'sorteos_nutricionales_beta0': proxy.nutrition_calls, 'comprobaciones': checks,
            'comprobaciones_bpr_compartido': bpr_checks}
