"""Etapa 09: diferencias por usuario e inferencia con opciones congeladas en 08."""
import hashlib
import importlib.metadata
import json
import time
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from funciones_recetas import ruta_local, sha256, registrar_ejecucion


OUTPUTS = {'intervalos':'resultados/intervalos_bootstrap.csv',
           'wilcoxon':'resultados/wilcoxon_holm.csv', 'registro':'registros/inferencia_etapa09.json'}
KEYS = ['user_id','user_idx']
METRICS = ['nDCG@10','FSA@10']


def alinear_comparacion(metricas, variante, base, usuarios):
    """Unión uno-a-uno por ambos identificadores; no admite población parcial."""
    columns = KEYS + METRICS
    a = metricas.loc[metricas.metodo.eq(variante),columns]
    b = metricas.loc[metricas.metodo.eq(base),columns]
    if a.duplicated(KEYS).any() or b.duplicated(KEYS).any():
        raise ValueError('Más de una observación por usuario/método')
    paired = a.merge(b,on=KEYS,how='outer',suffixes=('_variante','_base'),validate='one_to_one',indicator=True)
    if len(paired)!=len(usuarios) or not paired['_merge'].eq('both').all():
        raise ValueError('La comparación no tiene población común completa')
    paired = paired.sort_values(['user_idx','user_id'],kind='stable').reset_index(drop=True)
    canonical = usuarios[KEYS].sort_values(['user_idx','user_id'],kind='stable').reset_index(drop=True)
    if not paired[KEYS].equals(canonical):
        raise ValueError('Identidades distintas de la población canónica')
    values = paired[[m+s for m in METRICS for s in ('_variante','_base')]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Valores pareados no finitos')
    return paired.drop(columns='_merge')


def indices_bootstrap(n, *, replicas, semilla):
    if n<1 or replicas<1: raise ValueError('Bootstrap requiere población y réplicas positivas')
    return np.random.default_rng(semilla).integers(0,n,size=(replicas,n))


def bootstrap_medias(diferencias, indices, *, percentiles, metodo_cuantil):
    d = np.asarray(diferencias,dtype=np.float64)
    if d.ndim!=1 or len(d)==0 or not np.isfinite(d).all():
        raise ValueError('Diferencias inválidas para bootstrap')
    if indices.ndim!=2 or indices.shape[1]!=len(d) or indices.min()<0 or indices.max()>=len(d):
        raise ValueError('Índices bootstrap no alineados con usuarios')
    means = d[indices].mean(axis=1)
    bounds = np.quantile(means,percentiles,method=metodo_cuantil)
    return means, float(bounds[0]), float(bounds[1])


def clasificar_margen(lower, upper, delta):
    if not np.isfinite([lower,upper,delta]).all() or lower>upper or delta<0:
        raise ValueError('Intervalo/margen inválido')
    if lower>=-delta: return 'evidencia_perdida_dentro_del_margen'
    if upper<-delta: return 'evidencia_perdida_superior_al_margen'
    return 'inconcluso_respecto_del_margen'


def wilcoxon_diferencias(diferencias, opciones):
    d = np.asarray(diferencias,dtype=np.float64)
    if d.ndim!=1 or len(d)==0 or not np.isfinite(d).all():
        raise ValueError('Diferencias inválidas para Wilcoxon')
    nonzero = d[d!=0]
    _, counts = np.unique(np.abs(nonzero),return_counts=True)
    tied = counts[counts>1]
    result = {'n_cero':int((d==0).sum()),'n_positivas':int((d>0).sum()),'n_negativas':int((d<0).sum()),
              'n_efectivo_wilcoxon':len(nonzero),'n_grupos_empate_abs_sin_ceros':int(len(tied)),
              'n_observaciones_en_empates_abs':int(tied.sum()),
              'n_pares_empate_abs':int(np.sum(tied*(tied-1)//2)),
              'zero_method':opciones['zero_method'],'alternative':opciones['alternative'],
              'correction':opciones['correction'],'method_solicitado':opciones['method'],
              'scipy_version':importlib.metadata.version('scipy')}
    if len(nonzero)==0:
        result.update(estadistico=0.0,p_crudo=1.0,z_estadistico=None,
                      metodo_efectivo='convencion_sin_diferencias_fijada_08',
                      estado_contraste='todas_diferencias_cero',rutina_ejecutada=False,advertencias='')
        return result
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        test = wilcoxon(d,zero_method=opciones['zero_method'],correction=opciones['correction'],
                        alternative=opciones['alternative'],method=opciones['method'],nan_policy=opciones['nan_policy'])
    if not np.isfinite([test.statistic,test.pvalue]).all():
        raise FloatingPointError('Wilcoxon produjo estadístico/p no finitos')
    result.update(estadistico=float(test.statistic),p_crudo=float(test.pvalue),
                  z_estadistico=float(test.zstatistic) if hasattr(test,'zstatistic') else None,
                  metodo_efectivo=opciones['method'],estado_contraste='calculado',rutina_ejecutada=True,
                  advertencias=' | '.join(str(w.message) for w in caught))
    return result


def ajustar_holm(pvalues):
    """Una familia completa; restaurar exactamente el orden original."""
    p = np.asarray(pvalues,dtype=np.float64)
    if p.ndim!=1 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('P-valores inválidos para Holm')
    if len(p)==0: return p.copy()
    order = np.argsort(p,kind='stable')
    adjusted = np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    original = np.empty_like(adjusted); original[order]=adjusted
    return original


def cumple_mejora(*, margen_ndcg, efecto_fsa, p_holm_fsa, incluida, parametro_cero):
    return bool(incluida and not parametro_cero and margen_ndcg=='evidencia_perdida_dentro_del_margen'
                and efecto_fsa<0 and p_holm_fsa is not None and np.isfinite(p_holm_fsa) and p_holm_fsa<.05)


def _fuentes(base, congelada):
    frozen_path = ruta_local(base,congelada['rutas']['config_congelada'])
    if json.loads(frozen_path.read_text(encoding='utf-8')) != congelada:
        raise ValueError('Se debe usar la copia congelada, sin opciones sobreescritas')
    pre = json.loads(ruta_local(base,congelada['rutas']['registro_congelamiento']).read_text(encoding='utf-8'))
    run = json.loads(ruta_local(base,congelada['rutas']['registro_test']).read_text(encoding='utf-8'))
    if (sha256(frozen_path)!=pre['sha256_config_congelada'] or run['sha256_config_congelada']!=pre['sha256_config_congelada']
            or run['estado']!='completa' or run['fallos']):
        raise ValueError('Falta cierre test compatible con la copia congelada')
    for group in ('sha256_entradas','sha256_particiones'):
        for p,h in pre[group].items():
            if sha256(ruta_local(base,p))!=h: raise ValueError('Fuente incompatible: '+p)
    for p,h in run['sha256_artefactos'].items():
        if sha256(ruta_local(base,p))!=h: raise ValueError('Salida test incompatible: '+p)
    stats = congelada['estadistica']; boot=stats['bootstrap']; wil=stats['wilcoxon']
    if (boot['replicas']!=2000 or boot['semilla']!=42 or boot['nivel_confianza']!=.95
            or boot['percentiles']!=[.025,.975] or boot['metodo_cuantil']!='linear'
            or wil['alternative']!='two-sided' or wil['zero_method']!='wilcox'
            or wil['method']!='asymptotic' or wil['correction'] is not False or wil['alfa']!=.05
            or wil['correccion']!='Holm' or wil['nan_policy']!='raise'):
        raise ValueError('Opciones distintas de las fijadas en 08')
    if importlib.metadata.version('scipy')!=stats['convenciones_operativas_08']['scipy_version']:
        raise RuntimeError('Versión SciPy distinta de la congelada para Wilcoxon')
    family = stats['familia_prevista_etapa08']
    if [(x['variante'],x['base']) for x in family] != [(x['variante'],x['base']) for x in run['familia_inferencial']]:
        raise ValueError('Familia de 08 incompatible')
    return pre, run


def ejecutar_inferencia_test(base, congelada):
    from comprobaciones_inferencia import comprobar_inferencia

    base=Path(base).resolve()
    queue=json.loads((base/'registros/estado_cola_05_12.json').read_text(encoding='utf-8'))
    if (queue['bloqueada'] or queue['etapas']['09']['estado']!='en_curso'
            or any(queue['etapas'][f'{n:02}']['estado']!='completado' for n in range(1,9))):
        raise RuntimeError('Control de cola no autoriza 09')
    paths={k:ruta_local(base,p) for k,p in OUTPUTS.items()}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError('Existen salidas de inferencia; verificar y reutilizar, sin sobrescribir')
    pre, test_run = _fuentes(base,congelada)
    checks=comprobar_inferencia()
    started=time.perf_counter()
    stats=congelada['estadistica']; boot=stats['bootstrap']; wil=stats['wilcoxon']
    family=stats['familia_prevista_etapa08']
    source=ruta_local(base,congelada['rutas']['metricas_test'])
    data=pd.read_csv(source,float_precision='round_trip')
    users=pd.read_csv(ruta_local(base,congelada['rutas']['usuarios']),sep='\t',header=None,names=KEYS,dtype='int64')
    users=users.sort_values(['user_idx','user_id'],kind='stable').reset_index(drop=True)
    if len(users)!=1575 or not users.user_id.is_unique or not users.user_idx.is_unique:
        raise ValueError('Mapa/población de usuarios inválida')
    if (len(data)!=15750 or set(data.metodo)!=set(congelada['metodos']) or not data.fase.eq('test').all()
            or data.duplicated(['metodo','user_id']).any() or data.duplicated(['metodo','user_idx']).any()):
        raise ValueError('Debe existir exactamente una observación por usuario y método test')
    if not np.isfinite(data[['P@10','R@10','nDCG@10','FSA@10','WHO@10']].to_numpy()).all():
        raise ValueError('Métricas test no finitas')
    for method in congelada['metodos']:
        block=data.loc[data.metodo.eq(method)].sort_values(['user_idx','user_id']).reset_index(drop=True)
        if not block[KEYS].equals(users[KEYS]) or not (block.n_objetivos>0).all():
            raise ValueError('Población incompleta o identidades inconsistentes: '+method)
    indices=indices_bootstrap(len(users),replicas=boot['replicas'],semilla=boot['semilla'])
    rows=[]
    for comparison in family:
        variant, reference=comparison['variante'],comparison['base']
        paired=alinear_comparacion(data,variant,reference,users)
        excluded=comparison['exclusion_exige_identidad_con_base']
        if excluded:
            if comparison['valor']!=0 or comparison['incluir_inferencia']:
                raise ValueError('Exclusión por cero incoherente con familia congelada')
            recs=pd.read_csv(ruta_local(base,congelada['rutas']['recomendaciones_test']))
            a=recs.loc[recs.metodo.eq(variant)].sort_values(['user_idx','posicion'])
            b=recs.loc[recs.metodo.eq(reference)].sort_values(['user_idx','posicion'])
            np.testing.assert_array_equal(a[KEYS+['posicion','course_id','course_idx']].to_numpy(),b[KEYS+['posicion','course_id','course_idx']].to_numpy())
            for metric in METRICS:
                np.testing.assert_array_equal(paired[metric+'_variante'],paired[metric+'_base'])
        delta=congelada['seleccion_pendiente']['delta_'+reference]
        for metric in comparison['metricas']:
            if metric not in METRICS: raise ValueError('Métrica fuera de la familia H2')
            d=paired[metric+'_variante'].to_numpy()-paired[metric+'_base'].to_numpy()
            means,lower,upper=bootstrap_medias(d,indices,percentiles=boot['percentiles'],metodo_cuantil=boot['metodo_cuantil'])
            result=wilcoxon_diferencias(d,wil)
            row={'orden_contraste':len(rows),'fase':'test','variante':variant,'base':reference,'metrica':metric,
                 'parametro':comparison['parametro'],'valor_parametro':comparison['valor'],'n':len(d),
                 'efecto_media_delta':float(d.mean()),'ic_inferior':lower,'ic_superior':upper,
                 'nivel_confianza':boot['nivel_confianza'],'replicas':boot['replicas'],'semilla':boot['semilla'],
                 'bootstrap_metodo':boot['metodo'],'cuantil_metodo':boot['metodo_cuantil'],'intervalo_tipo':'individual_no_simultaneo',
                 'delta_ndcg_referencia':delta,'margen_relevante':delta if metric=='nDCG@10' else None,
                 'umbral_menos_delta':-delta if metric=='nDCG@10' else None,
                 'interpretacion_margen':clasificar_margen(lower,upper,delta) if metric=='nDCG@10' else 'no_aplica_FSA',
                 'incluida_familia':comparison['incluir_inferencia'],
                 'motivo_inclusion':'parametro_cero_identico_excluido' if excluded else 'familia_fijada_en_08',
                 'p_holm':None, **result}
            rows.append(row)
    included=[i for i,r in enumerate(rows) if r['incluida_familia']]
    if len(included)!=stats['contrastes_previstos'] or len(included)>10:
        raise ValueError('Se alteró el tamaño de la familia congelada')
    adjusted=ajustar_holm([rows[i]['p_crudo'] for i in included])
    for i,p in zip(included,adjusted): rows[i]['p_holm']=float(p)
    summaries=[]
    for comparison in family:
        pair=[r for r in rows if r['variante']==comparison['variante']]
        ndcg=next(r for r in pair if r['metrica']=='nDCG@10'); fsa=next(r for r in pair if r['metrica']=='FSA@10')
        improve=cumple_mejora(margen_ndcg=ndcg['interpretacion_margen'],efecto_fsa=fsa['efecto_media_delta'],
                              p_holm_fsa=fsa['p_holm'],incluida=fsa['incluida_familia'],
                              parametro_cero=comparison['parametro'] is not None and comparison['valor']==0)
        label=('mejora nutricional con relevancia dentro del margen' if improve
               else 'sin evidencia conjunta de mejora nutricional con relevancia dentro del margen')
        reasons=[]
        if not fsa['incluida_familia']: reasons.append('parametro_cero_identico_excluido')
        if ndcg['interpretacion_margen']!='evidencia_perdida_dentro_del_margen': reasons.append(ndcg['interpretacion_margen'])
        if fsa['efecto_media_delta']>=0: reasons.append('sin_reduccion_media_FSA')
        if fsa['p_holm'] is None or fsa['p_holm']>=wil['alfa']: reasons.append('sin_evidencia_FSA_Wilcoxon_Holm')
        for r in pair:
            r.update(n_familia_real=len(included),correccion_multiple='Holm_global',alfa=wil['alfa'],
                     cumple_criterio_conjunto=improve,etiqueta_comparacion=label,motivo_etiqueta='; '.join(reasons) if reasons else 'IC_ndcg_y_reduccion_FSA_con_Holm',
                     efecto_delta_FSA=fsa['efecto_media_delta'],ic_delta_FSA_inferior=fsa['ic_inferior'],ic_delta_FSA_superior=fsa['ic_superior'])
        summaries.append({'variante':comparison['variante'],'base':comparison['base'],
                          'efecto_delta_ndcg':ndcg['efecto_media_delta'],'ic_delta_ndcg':[ndcg['ic_inferior'],ndcg['ic_superior']],
                          'delta_referencia':ndcg['delta_ndcg_referencia'],'interpretacion_margen':ndcg['interpretacion_margen'],
                          'efecto_delta_FSA':fsa['efecto_media_delta'],'ic_delta_FSA':[fsa['ic_inferior'],fsa['ic_superior']],
                          'p_holm_FSA':fsa['p_holm'],'cumple_criterio_conjunto':improve,'etiqueta':label})
    table=pd.DataFrame(rows)
    for p in paths.values(): p.parent.mkdir(parents=True,exist_ok=True)
    # Proyecciones del mismo cálculo, sin cambiar el orden de los contrastes.
    bootstrap_columns=[name for name in table if name not in
                       ('estadistico','z_estadistico','zero_method','alternative','correction',
                        'method_solicitado','scipy_version','metodo_efectivo','rutina_ejecutada','advertencias')]
    wilcoxon_columns=[name for name in table if name not in
                      ('replicas','semilla','bootstrap_metodo','cuantil_metodo')]
    table[bootstrap_columns].to_csv(paths['intervalos'],index=False,lineterminator='\n')
    table[wilcoxon_columns].to_csv(paths['wilcoxon'],index=False,lineterminator='\n')
    info={'etapa':'09_inferencia_test','estado':'completa','fase':'test',
          'fecha':datetime.now(ZoneInfo('America/Santiago')).isoformat(),
          'sha256_config_congelada':pre['sha256_config_congelada'],'sha256_metricas_test':sha256(source),
          'sha256_registro_test':sha256(ruta_local(base,congelada['rutas']['registro_test'])),
          'sha256_usuarios':sha256(ruta_local(base,congelada['rutas']['usuarios'])),
          'sha256_codigo':{p:sha256(base/p) for p in ('inferencia_test.py','comprobaciones_inferencia.py','midterm_recetas_response_2.ipynb')},
          'sha256_artefactos':{OUTPUTS[k]:sha256(paths[k]) for k in ('intervalos','wilcoxon')},
          'versiones':{n:importlib.metadata.version(n) for n in ('numpy','pandas','scipy')},
          'opciones_congeladas':stats,'familia':family,'n_familia_real':len(included),'n_filas':len(rows),
          'poblacion_comun':len(users),'unidad_bootstrap':'usuario','remuestreo_compartido_todos_contrastes':True,
          'sha256_indices_bootstrap':hashlib.sha256(indices.tobytes()).hexdigest(),'forma_indices':list(indices.shape),
          'dtype_indices':str(indices.dtype),'orden_usuarios':'user_idx ascendente, user_id ascendente; unión por ambas claves',
          'pruebas_pequenas':checks,'resumen_comparaciones':summaries,'segundos_total':time.perf_counter()-started,
          'entrenamientos_ejecutados':False,'selecciones_modificadas':False,'intervalos_simultaneos':False,'fallos':[]}
    paths['registro'].write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    registrar_ejecucion(base,congelada,etapa='09_inferencia_test',fase='test',hashes=pre['sha256_entradas'],
                       decisiones=['Solo familia y opciones congeladas de 08; unión por user_id/user_idx, diferencias variante-base sin redondeo.',
                                   '2000 remuestreos de usuarios pareados, semilla 42, matriz de índices común; IC percentil individuales.',
                                   'Wilcoxon bilateral asintótico/wilcox sin continuidad; p=1 sin rutina si todo es cero; Holm global en orden original.',
                                   'Criterio conjunto usa IC frente a -delta y reducción FSA con Holm; p nDCG no se interpreta como equivalencia.'],
                       comprobaciones=info)
    return table, info


def verificar_cierre_inferencia(base, congelada):
    base=Path(base).resolve(); qp=base/'registros/estado_cola_05_12.json'
    queue=json.loads(qp.read_text(encoding='utf-8'))
    if queue['bloqueada']:
        raise RuntimeError('Cola bloqueada; requiere reparación y reanudación explícitas')
    now=datetime.now(ZoneInfo('America/Santiago')).isoformat()
    try:
        pre,_=_fuentes(base,congelada)
        info=json.loads(ruta_local(base,OUTPUTS['registro']).read_text(encoding='utf-8'))
        if info['estado']!='completa' or info['fallos'] or info['entrenamientos_ejecutados'] or info['selecciones_modificadas']:
            raise ValueError('Inferencia sin cierre completo')
        if info['sha256_config_congelada']!=pre['sha256_config_congelada']:
            raise ValueError('Inferencia vinculada a otra configuración')
        if sha256(ruta_local(base,congelada['rutas']['metricas_test']))!=info['sha256_metricas_test']:
            raise ValueError('Métricas fuente distintas')
        for p,h in info['sha256_artefactos'].items():
            if sha256(ruta_local(base,p))!=h: raise ValueError('Salida distinta: '+p)
        intervals=pd.read_csv(ruta_local(base,OUTPUTS['intervalos']),float_precision='round_trip')
        tests=pd.read_csv(ruta_local(base,OUTPUTS['wilcoxon']),float_precision='round_trip')
        expected=[(f['variante'],f['base'],m) for f in congelada['estadistica']['familia_prevista_etapa08'] for m in f['metricas']]
        for frame in (intervals,tests):
            if (list(zip(frame.variante,frame.base,frame.metrica))!=expected
                    or not np.array_equal(frame.orden_contraste,np.arange(len(expected)))
                    or frame.duplicated(['variante','base','metrica']).any() or not frame.n.eq(1575).all()):
                raise ValueError('Contrastes/población/orden incompletos')
            if (not np.isfinite(frame[['efecto_media_delta','ic_inferior','ic_superior','p_crudo']].to_numpy()).all()
                    or (frame.ic_inferior>frame.ic_superior).any()):
                raise ValueError('Efectos/IC/p-valores inválidos')
        common=[name for name in intervals.columns if name in tests.columns]
        pd.testing.assert_frame_equal(intervals[common],tests[common],check_dtype=False)
        mask=tests.incluida_familia.to_numpy(dtype=bool); size=int(mask.sum())
        if size!=congelada['estadistica']['contrastes_previstos'] or size!=info['n_familia_real'] or size>10:
            raise ValueError('Familia Holm alterada')
        np.testing.assert_array_equal(tests.loc[mask,'p_holm'].to_numpy(),ajustar_holm(tests.loc[mask,'p_crudo'].to_numpy()))
        if not tests.loc[~mask,'p_holm'].isna().all():
            raise ValueError('P ajustado en contraste excluido')
        if not (tests.n_cero+tests.n_positivas+tests.n_negativas).eq(tests.n).all():
            raise ValueError('Conteos de diferencias incoherentes')
        for f in congelada['estadistica']['familia_prevista_etapa08']:
            rows=tests.loc[tests.variante.eq(f['variante'])]
            if not rows.incluida_familia.eq(f['incluir_inferencia']).all():
                raise ValueError('Pertenencia a familia distinta de 08')
            ndcg=rows.loc[rows.metrica.eq('nDCG@10')].iloc[0]; fsa=rows.loc[rows.metrica.eq('FSA@10')].iloc[0]
            delta=congelada['seleccion_pendiente']['delta_'+f['base']]
            margin=clasificar_margen(ndcg.ic_inferior,ndcg.ic_superior,delta)
            if ndcg.margen_relevante!=delta or ndcg.interpretacion_margen!=margin:
                raise ValueError('Interpretación de margen incorrecta')
            improvement=cumple_mejora(margen_ndcg=margin,efecto_fsa=fsa.efecto_media_delta,
                                      p_holm_fsa=fsa.p_holm,incluida=bool(fsa.incluida_familia),
                                      parametro_cero=f['parametro'] is not None and f['valor']==0)
            if not rows.cumple_criterio_conjunto.eq(improvement).all():
                raise ValueError('Etiqueta conjunta incorrecta')
            if f['valor'] is None:
                if not rows.valor_parametro.isna().all(): raise ValueError('Parámetro extra en multiplicativo')
            elif not rows.valor_parametro.eq(f['valor']).all(): raise ValueError('Parámetro distinto del congelado')
        if (not intervals.replicas.eq(2000).all() or not intervals.semilla.eq(42).all()
                or not intervals.intervalo_tipo.eq('individual_no_simultaneo').all()):
            raise ValueError('Bootstrap distinto del congelado')
        zero=tests.n_cero.eq(tests.n)
        if not (tests.loc[zero,'p_crudo'].eq(1).all() and tests.loc[zero,'estadistico'].eq(0).all()
                and tests.loc[zero,'rutina_ejecutada'].eq(False).all()):
            raise ValueError('Caso sin diferencias incorrecto')
        nonzero=~zero
        if not tests.loc[nonzero,'metodo_efectivo'].eq('asymptotic').all():
            raise ValueError('Método Wilcoxon no congelado')
        if info['pruebas_pequenas']['estado']!='verificado':
            raise ValueError('Faltan verificaciones numéricas pequeñas')
        checks=['Cinco comparaciones/diez filas planificadas en orden original; n=1575 por contraste.',
                'Bootstrap pareado de 2000 réplicas y opciones de Wilcoxon congeladas; efectos e IC finitos.',
                'Holm global, pertenencia fija, ceros/empates y casos degenerados registrados.',
                'Márgenes de validación y criterio conjunto comprobados; sin equivalencia por p no significativo.',
                'Fuentes/salidas con hashes vigentes; sin entrenamientos ni nuevas selecciones.']
        if queue['etapas']['09']['estado']!='completado':
            queue['etapas']['09']={'estado':'completado','motivo':'Criterios de cierre de inferencia H2 verificados.',
                                   'fecha':now,'verificaciones':checks,
                                   'evidencia':[OUTPUTS[k] for k in ('intervalos','wilcoxon','registro')]
                                   +['resultados/config_congelada.json','registros/ejecuciones.jsonl','README.md']}
        qp.write_text(json.dumps(queue,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return {'estado':'verificado','comprobaciones':checks}
    except Exception as exc:
        reason=f'Cierre 09 incompleto: {type(exc).__name__}: {exc}'
        queue['bloqueada']=True
        if queue['primer_bloqueo'] is None: queue['primer_bloqueo']={'etapa':'09','motivo':reason,'fecha':now}
        queue['etapas']['09']={'estado':'incompleto','motivo':reason,'fecha':now,'evidencia':[OUTPUTS['registro']]}
        qp.write_text(json.dumps(queue,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        raise
