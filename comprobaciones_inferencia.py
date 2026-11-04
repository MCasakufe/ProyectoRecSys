"""Comprobaciones manuales de 09; no entrenan ni sustituyen la inferencia H2."""
import math
from unittest.mock import patch

import numpy as np
import pandas as pd

from inferencia_test import (alinear_comparacion, indices_bootstrap, bootstrap_medias,
                             clasificar_margen, wilcoxon_diferencias, ajustar_holm, cumple_mejora)


def comprobar_inferencia():
    users=pd.DataFrame({'user_id':[101,102,103],'user_idx':[0,1,2]})
    data=pd.DataFrame({'metodo':['base']*3+['variante']*3,
                       'user_id':[101,102,103]*2,'user_idx':[0,1,2]*2,
                       'nDCG@10':[.1,.5,.3,.2,.4,.3],'FSA@10':[8.,9.,10.,7.,9.,11.]})
    paired=alinear_comparacion(data.iloc[[5,1,3,0,4,2]],'variante','base',users)
    np.testing.assert_array_equal(paired.user_id,[101,102,103])
    delta=paired['nDCG@10_variante'].to_numpy()-paired['nDCG@10_base'].to_numpy()
    np.testing.assert_allclose(delta,[.1,-.1,0],rtol=0,atol=1e-15)
    np.testing.assert_array_equal(paired['FSA@10_variante']-paired['FSA@10_base'],[-1,0,1])
    checks=['Unión por user_id/user_idx tras permutar filas y signo variante-base comprobados a mano.']
    for invalid in (data.iloc[:-1],pd.concat([data,data.iloc[[0]]],ignore_index=True)):
        try: alinear_comparacion(invalid,'variante','base',users)
        except (ValueError,pd.errors.MergeError): pass
        else: raise AssertionError('Se aceptó población parcial/duplicada')
    checks.append('Poblaciones parciales y observaciones duplicadas se rechazan.')
    np.testing.assert_allclose(ajustar_holm([.04,.01,.03,.20]),[.09,.04,.09,.20],rtol=0,atol=1e-15)
    np.testing.assert_allclose(ajustar_holm([.01,.01,.04]),[.03,.03,.04],rtol=0,atol=1e-15)
    checks.append('Holm manual de una familia conjunta, incluidos empates, restaura el orden original.')
    opts={'zero_method':'wilcox','alternative':'two-sided','correction':False,'method':'asymptotic','nan_policy':'raise'}
    with patch('inferencia_test.wilcoxon',side_effect=AssertionError('No llamar para diferencias cero')):
        zero=wilcoxon_diferencias(np.zeros(5),opts)
    assert zero['p_crudo']==1 and zero['estadistico']==0 and not zero['rutina_ejecutada']
    assert zero['n_cero']==5 and zero['n_efectivo_wilcoxon']==0
    np.testing.assert_allclose(ajustar_holm([zero['p_crudo'],.01]),[1.,.02],rtol=0,atol=1e-15)
    checks.append('Vector todo cero: W=0/p=1 y rutina no invocada; no se elimina por ese resultado de una familia planificada.')
    sample=wilcoxon_diferencias(np.array([1.,-1.,2.,0.]),opts)
    expected_p=math.erfc((1.5/math.sqrt(3.375))/math.sqrt(2))
    np.testing.assert_allclose(sample['estadistico'],1.5,rtol=0,atol=1e-15)
    np.testing.assert_allclose(sample['p_crudo'],expected_p,rtol=0,atol=1e-14)
    assert sample['n_cero']==1 and sample['n_positivas']==2 and sample['n_negativas']==1
    assert sample['n_grupos_empate_abs_sin_ceros']==1 and sample['n_observaciones_en_empates_abs']==2
    checks.append('Wilcoxon asintótico manual: rangos con empate absoluto, cero excluido y sin continuidad.')
    assert clasificar_margen(-.019,.005,.02)=='evidencia_perdida_dentro_del_margen'
    assert clasificar_margen(-.04,-.021,.02)=='evidencia_perdida_superior_al_margen'
    assert clasificar_margen(-.03,-.01,.02)=='inconcluso_respecto_del_margen'
    assert clasificar_margen(-.02,0,.02)=='evidencia_perdida_dentro_del_margen'
    assert clasificar_margen(-.03,-.02,.02)=='inconcluso_respecto_del_margen'
    checks.append('IC dentro/fuera/cruzando -delta y desigualdades exactas en ambos límites comprobados.')
    d=np.array([-1.,0.,2.]); manual=np.array([[0,0,0],[2,2,2],[0,1,2]])
    means,lower,upper=bootstrap_medias(d,manual,percentiles=[.025,.975],metodo_cuantil='linear')
    np.testing.assert_allclose(means,[-1,2,1/3],rtol=0,atol=1e-15)
    np.testing.assert_allclose([lower,upper],[-1+(4/3)*.05,1/3+(5/3)*.95],rtol=0,atol=1e-15)
    a=indices_bootstrap(3,replicas=2000,semilla=42); b=indices_bootstrap(3,replicas=2000,semilla=42)
    np.testing.assert_array_equal(a,b)
    first=bootstrap_medias(d,a,percentiles=[.025,.975],metodo_cuantil='linear')
    second=bootstrap_medias(d,b,percentiles=[.025,.975],metodo_cuantil='linear')
    np.testing.assert_array_equal(first[0],second[0]); assert first[1:]==second[1:]
    checks.append('Medias/percentiles bootstrap manuales y 2000 réplicas reproducibles con semilla 42.')
    common=dict(efecto_fsa=-1.,p_holm_fsa=.001,incluida=True,parametro_cero=False)
    assert cumple_mejora(margen_ndcg='evidencia_perdida_dentro_del_margen',**common)
    assert not cumple_mejora(margen_ndcg='inconcluso_respecto_del_margen',**common)
    assert not cumple_mejora(margen_ndcg='evidencia_perdida_dentro_del_margen',**dict(common,parametro_cero=True))
    assert not cumple_mejora(margen_ndcg='evidencia_perdida_dentro_del_margen',**dict(common,efecto_fsa=0.))
    checks.append('Etiqueta conjunta requiere IC, reducción media FSA y Holm; parámetro cero/igualdad FSA no son mejora.')
    return {'estado':'verificado','tipo':'casos numéricos pequeños; no experimento','comprobaciones':checks}
