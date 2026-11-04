"""Ejemplos calculables de medias condicionales; no análisis experimental."""
import numpy as np
import pandas as pd

from funciones_recetas import booleano_estricto
from nutricion_listas import resumir_listas_completas,FSA_COMPLETA,WHO_COMPLETA


def comprobar_nutricion_completa():
    recipes=pd.DataFrame({'course_idx':range(5),'course_id':range(100,105),
                          'nutricion_completa_8':[True,True,True,False,False],
                          'fsa':[4.,10.,12.,8.,6.],'who':[7.,2.,0.,3.,4.]})
    rows=[]
    for method,lists in (('ejemplo',[[3,4],[0,3],[1,2]]),('sin_completas',[[3,4]]*3)):
        for u,items in enumerate(lists):
            for pos,item in enumerate(items,1):
                rows.append({'fase':'ejemplo_numerico','metodo':method,'user_id':101+u,'user_idx':u,
                             'posicion':pos,'course_idx':item,'course_id':100+item})
    recs=pd.DataFrame(rows)
    summary,detail=resumir_listas_completas(recs,recipes,k=2)
    missing=detail.loc[detail.metodo.eq('ejemplo')&detail.user_idx.eq(0)].iloc[0]
    assert missing.posiciones_completas==0 and pd.isna(missing[FSA_COMPLETA]) and pd.isna(missing[WHO_COMPLETA])
    assert missing['FSA@10']==7 and missing['WHO@10']==3.5
    checks=['Usuario sin posiciones completas conserva NaN condicional y medias totales; no se elimina de la población total.']
    row=summary.loc[summary.metodo.eq('ejemplo')].iloc[0]
    assert row.usuarios_totales==3 and row.usuarios_incluidos==2 and row.usuarios_sin_observaciones==1
    assert row.posiciones_emitidas==6 and row.posiciones_completas==3
    assert row[FSA_COMPLETA]==7.5 and row[WHO_COMPLETA]==4.
    assert row[FSA_COMPLETA]!=(4+10+12)/3 and row[WHO_COMPLETA]!=(7+2+0)/3
    checks.append('Media por usuario: FSA=(4+11)/2=7.5 y WHO=(7+1)/2=4; difieren de agrupar las tres posiciones completas.')
    empty=summary.loc[summary.metodo.eq('sin_completas')].iloc[0]
    assert empty.usuarios_incluidos==0 and empty.usuarios_sin_observaciones==3
    assert pd.isna(empty[FSA_COMPLETA]) and pd.isna(empty[WHO_COMPLETA])
    assert empty.proporcion_posiciones_completas==0
    checks.append('Método entero sin observaciones completas conserva NaN, denominador condicional cero y exposición cero.')
    assert row.proporcion_catalogo_completo_8==.6 and row.proporcion_posiciones_completas==.5
    checks.append('Completitud del catálogo 3/5 se distingue de exposición de posiciones 3/6.')
    parsed=booleano_estricto(pd.Series(['True','False']),nombre='ejemplo')
    assert parsed.tolist()==[True,False] and parsed.dtype==bool
    checks.append('Cadena False se lee como bool falso, sin truthiness.')
    shuffled_summary,shuffled_detail=resumir_listas_completas(recs.iloc[::-1],recipes.iloc[[3,0,4,2,1]],k=2)
    pd.testing.assert_frame_equal(summary.sort_values(['fase','metodo']).reset_index(drop=True),shuffled_summary.sort_values(['fase','metodo']).reset_index(drop=True))
    pd.testing.assert_frame_equal(detail.sort_values(['fase','metodo','user_idx']).reset_index(drop=True),shuffled_detail.sort_values(['fase','metodo','user_idx']).reset_index(drop=True))
    checks.append('Permutar metadatos y recomendaciones conserva resultados gracias a la unión explícita por ID/índice.')
    bad=recs.copy(); bad.loc[0,'course_id']=999
    for bad_recs,bad_recipes in ((bad,recipes),(recs,pd.concat([recipes,recipes.iloc[[0]]],ignore_index=True))):
        try: resumir_listas_completas(bad_recs,bad_recipes,k=2)
        except ValueError: pass
        else: raise AssertionError('Se aceptó ID/índice discordante o metadatos duplicados')
    checks.append('ID/índice discordante y metadatos duplicados se rechazan sin expandir ni descartar filas.')
    return {'estado':'verificado','tipo':'casos pequeños calculables; no corrida experimental','comprobaciones':checks}
