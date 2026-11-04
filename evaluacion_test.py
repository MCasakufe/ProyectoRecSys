"""Etapa 08: congelamiento previo y una evaluación de diez métodos en test."""
import copy
import importlib.metadata
import json
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from funciones_recetas import (METODOS, aditivo, multiplicativo, matriz_als_binaria,
                               entrenar_als, entrenar_bpr, puntajes_bpr, puntajes_baselines,
                               evaluar_metodo, ruta_local, sha256, verificar_entradas,
                               registrar_ejecucion)
from seleccion_lambda import elegir_lambda
from seleccion_beta import elegir_beta


CODE_PATHS = ('funciones_recetas.py', 'evaluacion_test.py', 'seleccion_lambda.py',
              'seleccion_beta.py', 'midterm_recetas_response_2.ipynb')
BASES = ('random', 'most_popular', 'mas_saludable', 'als', 'bpr')


def familia_prevista(config):
    selected = config['seleccion_pendiente']
    pairs = [('als_aditivo', 'als', 'lambda', selected['lambda_als']),
             ('bpr_aditivo', 'bpr', 'lambda', selected['lambda_bpr']),
             ('hbpr', 'bpr', 'beta', selected['beta_hbpr']),
             ('als_multiplicativo_fsa', 'als', None, None),
             ('bpr_multiplicativo_fsa', 'bpr', None, None)]
    return [{'variante': variant, 'base': base, 'parametro': name, 'valor': value,
             'incluir_inferencia': name is None or value != 0,
             'exclusion_exige_identidad_con_base': name is not None and value == 0,
             'metricas': ['nDCG@10', 'FSA@10']}
            for variant, base, name, value in pairs]


def _hashes_validos(base, mapping):
    for relative, digest in mapping.items():
        if sha256(ruta_local(base, relative)) != digest:
            raise ValueError('Hash incompatible: '+relative)


def _selecciones_verificadas(base, config):
    """Lectura ligera de grillas completas y sus decisiones de validación."""
    routes = config['rutas']; selected = config['seleccion_pendiente']
    required = ('als', 'bpr', 'lambda_als', 'lambda_bpr', 'beta_hbpr',
                'ndcg_base_validacion_als', 'ndcg_base_validacion_bpr', 'delta_als', 'delta_bpr')
    if any(selected[k] is None for k in required):
        raise ValueError('Selecciones o márgenes incompletos')
    evidence = {}
    for model, count in (('als',12), ('bpr',6)):
        path = ruta_local(base, routes[f'grilla_{model}_validacion'])
        table = pd.read_csv(path, float_precision='round_trip')
        if len(table) != count or not table.estado.eq('ejecutada').all() or not table.fase.eq('validacion').all():
            raise ValueError('Grilla base incompleta: '+model)
        key = ((lambda r: (-r['nDCG@10'], r['factores'], -r['regularizacion'], r['alpha']))
               if model == 'als' else (lambda r: (-r['nDCG@10'], -r['regularizacion'], r['lr'])))
        winner = min(table.to_dict('records'), key=key)
        fields = (('factores','regularizacion','alpha','iteraciones','semilla') if model == 'als'
                  else ('lr','regularizacion','factores','batch','epocas','semilla','init_media',
                        'init_std','sesgo_inicial','intentos_negativos'))
        if any(selected[model][k] != winner[k] for k in fields):
            raise ValueError('La selección base no corresponde a validación: '+model)
        if selected[f'ndcg_base_validacion_{model}'] != winner['nDCG@10']:
            raise ValueError('Referencia nDCG inconsistente')
        report = json.loads(ruta_local(base, routes[f'registro_{model}_validacion']).read_text(encoding='utf-8'))
        if report['estado'] != 'completa' or report['test_ejecutado']:
            raise ValueError('Origen no es validación completa')
        _hashes_validos(base, report['sha256_artefactos'])
        evidence[routes[f'grilla_{model}_validacion']] = sha256(path)
    lambda_path = ruta_local(base, routes['seleccion_lambda_validacion'])
    lambdas = pd.read_csv(lambda_path, float_precision='round_trip')
    lr = json.loads(ruta_local(base, routes['registro_lambda_validacion']).read_text(encoding='utf-8'))
    if len(lambdas) != 24 or lr['estado'] != 'completa' or lr['test_ejecutado']:
        raise ValueError('Selección lambda incompleta')
    _hashes_validos(base, lr['sha256_artefactos'])
    for model in ('als','bpr'):
        ref = lr['referencias']['bases'][model]
        subset = lambdas.loc[lambdas.modelo.eq(model)]
        winner, _ = elegir_lambda(subset.to_dict('records'), ndcg_base=ref['nDCG@10'],
                                  fsa_base=ref['FSA@10'], retencion=.95)
        if (len(subset) != 12 or selected[f'lambda_{model}'] != winner['lambda']
                or selected[f'delta_{model}'] != ref['delta']
                or ref['delta'] != .05*ref['nDCG@10']):
            raise ValueError('Lambda/margen distinto de validación: '+model)
    beta_path = ruta_local(base, routes['seleccion_beta_validacion'])
    betas = pd.read_csv(beta_path, float_precision='round_trip')
    br = json.loads(ruta_local(base, routes['registro_beta_validacion']).read_text(encoding='utf-8'))
    if len(betas) != 7 or br['estado'] != 'completa' or br['test_ejecutado'] or br['fallos']:
        raise ValueError('Selección beta incompleta')
    _hashes_validos(base, br['sha256_artefactos'])
    ref = br['referencia_bpr']['metricas_base']
    winner, _ = elegir_beta(betas.to_dict('records'), ndcg_bpr=ref['nDCG@10'], fsa_bpr=ref['FSA@10'], retencion=.95)
    if selected['beta_hbpr'] != winner['beta'] or selected['delta_bpr'] != br['referencia_bpr']['delta_bpr_etapa06']:
        raise ValueError('Beta o margen distintos de validación')
    evidence[routes['seleccion_lambda_validacion']] = sha256(lambda_path)
    evidence[routes['seleccion_beta_validacion']] = sha256(beta_path)
    for key in ('registro_als_validacion','registro_bpr_validacion','registro_lambda_validacion','registro_beta_validacion'):
        evidence[routes[key]] = sha256(ruta_local(base, routes[key]))
    return evidence


def congelar_para_test(base, config):
    """Escribe copia exacta y registro antes de ajustar o evaluar sobre test."""
    base = Path(base).resolve()
    queue = json.loads((base/'registros/estado_cola_05_12.json').read_text(encoding='utf-8'))
    if (queue['bloqueada'] or any(queue['etapas'][f'{i:02}']['estado'] != 'completado' for i in range(1,8))
            or queue['etapas']['08']['estado'] != 'en_curso'):
        raise RuntimeError('Control de cola no autoriza 08')
    if config['seleccion_pendiente']['configuracion_congelada']:
        raise ValueError('La configuración ya está congelada; verificar, sin sobrescribir')
    routes = config['rutas']
    for key in ('config_congelada','registro_congelamiento','registro_test','recomendaciones_test',
                'metricas_test','baselines_midterm','comparacion_test','factores_als_test',
                'factores_bpr_test','factores_hbpr_test'):
        if ruta_local(base, routes[key]).exists():
            raise FileExistsError('Artefacto 08 previo: '+routes[key])
    evidence = _selecciones_verificadas(base, config)
    hashes = verificar_entradas(base, config)
    split = json.loads(ruta_local(base, routes['validacion_datos_particiones']).read_text(encoding='utf-8'))['sha256_particiones']
    _hashes_validos(base, split)
    config = copy.deepcopy(config)
    family = familia_prevista(config)
    stats = config['estadistica']
    stats['estado'] = 'convenciones_fijadas_08_inferencia_pendiente_09'
    stats['bootstrap'].update(metodo='percentil_de_medias_pareadas', replicas=2000, semilla=42,
                              nivel_confianza=.95, bilateral=True, reemplazo=True,
                              percentiles=[.025,.975], metodo_cuantil='linear',
                              indices='Misma matriz de índices de usuarios para todas las comparaciones y métricas; conservar emparejamiento.')
    stats['wilcoxon'].update(alternative='two-sided', zero_method='wilcox', method='asymptotic',
                             correction=False, nan_policy='raise', alfa=.05,
                             correccion='Holm', alcance_holm='Familia completa: ambas métricas de todas las comparaciones incluidas.',
                             sin_diferencias='Caso degenerado: W=0 y p=1 por convención; documentar y conservar en familia.')
    stats['familia_prevista_etapa08'] = family
    stats['contrastes_previstos'] = sum(len(x['metricas']) for x in family if x['incluir_inferencia'])
    stats['convenciones_operativas_08'] = {
        'origen': 'Decisiones de implementación fijadas antes de test; no son citas literales del plan.',
        'bootstrap': 'Percentiles bilaterales de medias variante-base pareadas; 2000 réplicas, semilla 42, IC 95%.',
        'wilcoxon': 'Bilateral; excluir diferencias cero (wilcox); aproximación asintótica instalada; sin corrección de continuidad; alfa .05 y Holm global.',
        'scipy_version': importlib.metadata.version('scipy'),
        'diferencias': 'Valores sin redondear; no elegir contrastes según resultados; IC individuales, no simultáneos.'}
    config['seleccion_pendiente']['configuracion_congelada'] = True
    config['seleccion_pendiente']['estado'] = 'congelada_antes_de_test'
    config['test'].update(estado='configuracion_congelada_ejecucion_explicita_08',
                          resultado='Consultar registros/evaluacion_test.json y el estado de cola; este archivo permanece inmutable.',
                          test_preliminar_ya_inspeccionado=True)
    config['proyecto'].update(etapa_actual='08_test', estado='configuracion_congelada_antes_de_evaluar_test')
    config_path = base/'config.json'
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    frozen = ruta_local(base, routes['config_congelada']); frozen.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, frozen)
    if config_path.read_bytes() != frozen.read_bytes() or frozen.is_symlink():
        raise RuntimeError('El congelamiento no es una copia física exacta')
    versions = {name: importlib.metadata.version(name) for name in
                ('numpy','pandas','scipy','matplotlib','implicit','threadpoolctl','nbformat','nbclient')}
    record = {'etapa':'08_congelamiento_pre_test','fase':'pre_test',
              'fecha':datetime.now(ZoneInfo('America/Santiago')).isoformat(),
              'metricas_test_calculadas':False, 'sha256_config_congelada':sha256(frozen),
              'sha256_entradas':hashes,'sha256_particiones':split,'sha256_selecciones_validacion':evidence,
              'sha256_codigo':{p:sha256(base/p) for p in CODE_PATHS},
              'versiones':versions,'python':platform.python_version(),'plataforma':platform.platform(),
              'semilla':config['semilla'], 'cpu':True, 'hilos_als':config['operacion']['hilos_als'],
              'hilos_blas':config['operacion']['hilos_blas'],
              'politicas':{'ranking':config['ranking'],'als_sin_soporte':config['als']['politica_items_sin_soporte'],
                           'bpr_sin_soporte':config['bpr']['politica_items_sin_soporte'],
                           'normalizacion':config['reordenamientos']['normalizacion_implementacion'],
                           'muestreo_negativo':config['bpr']['limitacion_muestreo'],'rng_hbpr':config['hbpr']['politica_rng']},
              'familia_prevista':family,'convenciones_estadisticas':stats,
              'limitacion_test':config['test']['limitacion']}
    path = ruta_local(base, routes['registro_congelamiento']); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    registrar_ejecucion(base, config, etapa='08_congelamiento_pre_test', fase='pre_test', hashes=hashes,
                       decisiones=['Copia física exacta de config antes de test; selecciones y márgenes proceden solo de validación.',
                                   'Familia y convenciones operativas para 09 fijadas antes de ver métricas test.',
                                   'Test preliminar ya inspeccionado: el congelamiento no lo vuelve inédito.'],
                       comprobaciones=record)
    return config, record


def verificar_congelamiento(base, config, *, durante_ejecucion=True):
    base = Path(base).resolve(); routes = config['rutas']
    record = json.loads(ruta_local(base, routes['registro_congelamiento']).read_text(encoding='utf-8'))
    frozen_path = ruta_local(base,routes['config_congelada'])
    if sha256(frozen_path) != record['sha256_config_congelada']:
        raise ValueError('La copia congelada fue alterada')
    if durante_ejecucion and sha256(base/'config.json') != record['sha256_config_congelada']:
        raise ValueError('Configuración activa alterada durante la evaluación')
    for group in ('sha256_entradas','sha256_particiones'):
        _hashes_validos(base, record[group])
    if durante_ejecucion:
        _hashes_validos(base,record['sha256_codigo'])
    frozen_config = json.loads(frozen_path.read_text(encoding='utf-8'))
    for key in ('als','bpr','lambda_als','lambda_bpr','beta_hbpr','delta_als','delta_bpr',
                'ndcg_base_validacion_als','ndcg_base_validacion_bpr'):
        if config['seleccion_pendiente'][key] != frozen_config['seleccion_pendiente'][key]:
            raise ValueError('Selección experimental distinta de la congelada: '+key)
    if not config['seleccion_pendiente']['configuracion_congelada']:
        raise ValueError('Configuración no congelada')
    return record


def _descripcion(metodo, config):
    selected = config['seleccion_pendiente']
    def base_params(name):
        return {k:v for k,v in selected[name].items() if k not in ('fase','regla','beta')}
    if metodo in BASES:
        return {'estrategia':'base', 'parametro_nombre':None, 'parametro_valor':None,
                'referencia':metodo, 'delta_referencia':None,
                'parametros':json.dumps(base_params(metodo) if metodo in ('als','bpr') else config['baselines'][metodo], ensure_ascii=False, sort_keys=True)}
    model = 'als' if metodo.startswith('als_') else 'bpr'
    if metodo == 'hbpr':
        strategy, name, value = 'entrenamiento_nutricional', 'beta', selected['beta_hbpr']
    elif metodo.endswith('_aditivo'):
        strategy, name, value = 'reordenamiento_aditivo', 'lambda', selected['lambda_'+model]
    else:
        strategy, name, value = 'reordenamiento_multiplicativo_fsa', None, None
    return {'estrategia':strategy,'parametro_nombre':name,'parametro_valor':value,
            'referencia':model,'delta_referencia':selected['delta_'+model],
            'parametros':json.dumps({'base':base_params(model), name or 'formula':value if name else 'r*(13-FSA)'}, ensure_ascii=False, sort_keys=True)}


def evaluar_test_congelado(base, config, contexto, *, usuarios, catalogo, fsa, who):
    """Tres ajustes exteriores como máximo; diez métodos, solo parámetros fijados."""
    base = Path(base).resolve()
    queue = json.loads((base/'registros/estado_cola_05_12.json').read_text(encoding='utf-8'))
    if queue['bloqueada'] or queue['etapas']['08']['estado'] != 'en_curso':
        raise RuntimeError('Cola no autoriza una nueva evaluación test')
    frozen = verificar_congelamiento(base, config)
    if contexto['fase'] != 'test':
        raise ValueError('08 exige contexto explícito test')
    routes = config['rutas']; selected = config['seleccion_pendiente']
    output_keys = ('recomendaciones_test','metricas_test','baselines_midterm','comparacion_test',
                   'factores_als_test','factores_bpr_test','factores_hbpr_test','registro_test')
    paths = {k:ruta_local(base,routes[k]) for k in output_keys}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError('Existen salidas test; no se sobrescriben ni reevalúan automáticamente')
    n_users, n_items = contexto['seen'].shape
    train = contexto['train']; candidates = ~contexto['seen']
    if (n_users != 1575 or n_items != 7280 or len(train) != 120913
            or int(contexto['seen'].sum()) != 120913 or int(contexto['n_rel'].sum()) != 30235):
        raise ValueError('Dimensiones/población exterior-test inesperadas')
    cold = ~contexto['seen'].any(axis=0)
    train_context = {'train':train,'seen':contexto['seen']}
    started_all = time.perf_counter()
    aggregates, individuals, recommendations, lists_by_method, timings = {}, {}, {}, {}, {}
    model_audits = {}
    for p in paths.values(): p.parent.mkdir(parents=True,exist_ok=True)

    def measure(method, scores):
        started = time.perf_counter()
        aggregate, individual, recs = evaluar_metodo(method, scores, contexto,
                                                     usuarios=usuarios,catalogo=catalogo,fsa=fsa,who=who,k=10)
        aggregates[method] = {**aggregate, **_descripcion(method,config)}
        individuals[method], recommendations[method] = individual, recs
        lists_by_method[method] = recs.course_idx.to_numpy().reshape(n_users,10)
        timings[method] = time.perf_counter()-started
        print(f"TEST {method}: nDCG@10={aggregate['nDCG@10']:.12g}, FSA@10={aggregate['FSA@10']:.12g}",flush=True)

    baseline_scores = puntajes_baselines(train_context,fsa=fsa,who=who,semilla=config['semilla'])
    for method in ('random','most_popular','mas_saludable'):
        measure(method,baseline_scores[method])
    del baseline_scores

    # ALS: orientación usuarios×recetas y alpha una sola vez, dentro de implicit.
    als = selected['als']
    matrix = matriz_als_binaria(train,n_usuarios=n_users,n_recetas=n_items)
    started = time.perf_counter()
    with threadpool_limits(limits=config['operacion']['hilos_blas'],user_api='blas'):
        model, threads = entrenar_als(matrix,factores=als['factores'],regularizacion=als['regularizacion'],
                                     alpha=als['alpha'],iteraciones=als['iteraciones'],semilla=als['semilla'],
                                     hilos=config['operacion']['hilos_als'],hilos_blas=config['operacion']['hilos_blas'])
        scores = model.user_factors @ model.item_factors.T
    np.savez_compressed(paths['factores_als_test'],user_factors=model.user_factors,item_factors=model.item_factors,
                        **{k:als[k] for k in ('factores','regularizacion','alpha','iteraciones','semilla')})
    model_audits['als'] = {'origen':'ajustado_desde_cero_entrenamiento_exterior',
                           'segundos_ajuste_puntuacion_guardado':time.perf_counter()-started,
                           'parametros':als,'matriz_forma':list(matrix.shape),'nnz':int(matrix.nnz),
                           'alpha_aplicaciones':1,'hilos_efectivos':threads,
                           'items_sin_soporte':int(cold.sum()),
                           'factores_sin_soporte_cero':int(np.all(model.item_factors[cold]==0,axis=1).sum()),
                           'items_sin_soporte_scores_cero':int(np.all(scores[:,cold]==0,axis=0).sum())}
    if scores.shape != (n_users,n_items) or not np.isfinite(scores).all():
        raise ValueError('Scores ALS test inválidos')
    measure('als',scores)
    h = (12-np.asarray(fsa))/8
    measure('als_aditivo',aditivo(scores,fase='test',candidatas=candidates,lam=selected['lambda_als'],h=h))
    measure('als_multiplicativo_fsa',multiplicativo(scores,fase='test',candidatas=candidates,fsa=fsa))
    del model, scores, matrix

    bpr = selected['bpr']
    fixed = {k:bpr[k] for k in ('factores','lr','regularizacion','epocas','batch','semilla','intentos_negativos','init_std')}
    started = time.perf_counter()
    model = entrenar_bpr(train_context,beta=0.0,progreso=True,**fixed)
    fit_seconds = time.perf_counter()-started
    scores = puntajes_bpr(model,hilos_blas=config['operacion']['hilos_blas'])
    np.savez_compressed(paths['factores_bpr_test'],P=model['P'],Q=model['Q'],bias=model['bias'],beta=0,**fixed)
    model_audits['bpr'] = {k:model[k] for k in ('incidencias','muestreo_por_epoca','sha256_inicializacion','sha256_secuencia')}
    model_audits['bpr'].update(origen='ajustado_desde_cero_entrenamiento_exterior',parametros=fixed,
                               segundos_entrenamiento=fit_seconds,beta=0)
    measure('bpr',scores)
    measure('bpr_aditivo',aditivo(scores,fase='test',candidatas=candidates,lam=selected['lambda_bpr'],h=h))
    measure('bpr_multiplicativo_fsa',multiplicativo(scores,fase='test',candidatas=candidates,fsa=fsa))
    if selected['beta_hbpr'] == 0:
        measure('hbpr',scores)
        shutil.copyfile(paths['factores_bpr_test'],paths['factores_hbpr_test'])
        model_audits['hbpr'] = {'origen':'bpr_reutilizado_exactamente_beta0','beta':0,'segundos_entrenamiento':0.0}
    del model, scores
    if selected['beta_hbpr'] > 0:
        started = time.perf_counter()
        model = entrenar_bpr(train_context,h=h,beta=selected['beta_hbpr'],progreso=True,**fixed)
        fit_seconds = time.perf_counter()-started
        scores = puntajes_bpr(model,hilos_blas=config['operacion']['hilos_blas'])
        np.savez_compressed(paths['factores_hbpr_test'],P=model['P'],Q=model['Q'],bias=model['bias'],
                            beta=selected['beta_hbpr'],**fixed)
        model_audits['hbpr'] = {k:model[k] for k in ('incidencias','muestreo_por_epoca','sha256_inicializacion','sha256_secuencia')}
        model_audits['hbpr'].update(origen='ajustado_desde_cero_entrenamiento_exterior',parametros=fixed,
                                    segundos_entrenamiento=fit_seconds,beta=selected['beta_hbpr'])
        measure('hbpr',scores)
        del model, scores
    if set(aggregates) != set(METODOS):
        raise ValueError('Faltan métodos test')
    family = copy.deepcopy(frozen['familia_prevista'])
    for comparison in family:
        if comparison['exclusion_exige_identidad_con_base']:
            variant, reference = comparison['variante'], comparison['base']
            np.testing.assert_array_equal(lists_by_method[variant],lists_by_method[reference])
            for metric in ('P@10','R@10','nDCG@10','FSA@10','WHO@10'):
                np.testing.assert_array_equal(individuals[variant][metric],individuals[reference][metric])
            comparison['identidad_verificada'] = True
        else:
            comparison['identidad_verificada'] = None
    comparison_table = pd.DataFrame([aggregates[m] for m in METODOS])
    baseline_table = comparison_table.loc[comparison_table.metodo.isin(BASES)].copy()
    all_individual = pd.concat([individuals[m] for m in METODOS],ignore_index=True)
    all_recommendations = pd.concat([recommendations[m] for m in METODOS],ignore_index=True)
    if len(all_individual) != 15750 or len(all_recommendations) != 157500:
        raise ValueError('Salidas test incompletas')
    verificar_congelamiento(base,config)
    comparison_table.to_csv(paths['comparacion_test'],index=False,lineterminator='\n')
    baseline_table.to_csv(paths['baselines_midterm'],index=False,lineterminator='\n')
    all_individual.to_csv(paths['metricas_test'],index=False,lineterminator='\n')
    all_recommendations.to_csv(paths['recomendaciones_test'],index=False,lineterminator='\n')
    artifacts = {routes[k]:sha256(paths[k]) for k in output_keys if k != 'registro_test'}
    info = {'etapa':'08_evaluacion_test','estado':'completa','fase':'test',
            'fecha':datetime.now(ZoneInfo('America/Santiago')).isoformat(),
            'sha256_config_congelada':frozen['sha256_config_congelada'],
            'sha256_registro_congelamiento':sha256(ruta_local(base,routes['registro_congelamiento'])),
            'sha256_artefactos':artifacts, 'sha256_codigo':frozen['sha256_codigo'],
            'poblacion':{'usuarios':n_users,'catalogo':n_items,'entrenamiento_exterior':len(train),
                         'objetivos_test':int(contexto['n_rel'].sum()),'items_sin_soporte':int(cold.sum()),
                         'objetivos_sin_soporte':int(contexto['rel'][:,cold].sum()),
                         'min_candidatas':int(candidates.sum(axis=1).min())},
            'metodos':list(METODOS),'modelos':model_audits,'segundos_evaluacion_por_metodo':timings,
            'segundos_total':time.perf_counter()-started_all,'familia_inferencial':family,
            'filas':{'recomendaciones':len(all_recommendations),'metricas_por_usuario':len(all_individual),
                     'baselines_midterm':len(baseline_table),'comparacion_test':len(comparison_table)},
            'inferencia_ejecutada':False,'inferencia_pendiente':'09','seleccion_por_test':False,
            'limitacion_test':config['test']['limitacion'],'fallos':[]}
    paths['registro_test'].write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    registrar_ejecucion(base,config,etapa='08_evaluacion_test',fase='test',hashes=frozen['sha256_entradas'],
                       decisiones=['ALS/BPR y H-BPR seleccionado reentrenados desde cero con exterior; baselines recalculados en esa fase.',
                                   'Diez métodos; solo parámetros congelados; delta de validación intacto; catálogo completo menos vistos.',
                                   'Sin barridos sobre test ni inferencia estadística; bootstrap/Holm pendientes de 09.'],
                       comprobaciones=info)
    return comparison_table, info


def verificar_cierre_test(base, config):
    """Verifica las cuatro tablas completas y cierra 08; no vuelve a entrenar."""
    base = Path(base).resolve(); routes = config['rutas']
    qp = base/'registros/estado_cola_05_12.json'
    queue = json.loads(qp.read_text(encoding='utf-8'))
    if queue['bloqueada']:
        raise RuntimeError('Cola bloqueada; requiere reparación y reanudación explícitas')
    now = datetime.now(ZoneInfo('America/Santiago')).isoformat()
    try:
        frozen = verificar_congelamiento(base,config,durante_ejecucion=queue['etapas']['08']['estado']!='completado')
        info = json.loads(ruta_local(base,routes['registro_test']).read_text(encoding='utf-8'))
        if (info['estado'] != 'completa' or info['fase'] != 'test' or info['fallos']
                or info['inferencia_ejecutada'] or info['seleccion_por_test']):
            raise ValueError('Registro test sin cierre válido')
        if info['sha256_config_congelada'] != frozen['sha256_config_congelada']:
            raise ValueError('Registro test asociado a otra configuración')
        _hashes_validos(base,info['sha256_artefactos'])
        recs = pd.read_csv(ruta_local(base,routes['recomendaciones_test']))
        individual = pd.read_csv(ruta_local(base,routes['metricas_test']),float_precision='round_trip')
        table = pd.read_csv(ruta_local(base,routes['comparacion_test']),float_precision='round_trip')
        baseline = pd.read_csv(ruta_local(base,routes['baselines_midterm']),float_precision='round_trip')
        if (len(recs)!=157500 or len(individual)!=15750 or len(table)!=10 or len(baseline)!=5
                or set(table.metodo)!=set(METODOS) or set(baseline.metodo)!=set(BASES)):
            raise ValueError('Tablas test incompletas')
        for frame in (recs,individual,table,baseline):
            if not frame.fase.eq('test').all(): raise ValueError('Fases mezcladas')
        if (recs.duplicated(['metodo','user_idx','posicion']).any()
                or recs.duplicated(['metodo','user_idx','course_idx']).any()
                or individual.duplicated(['metodo','user_idx']).any()):
            raise ValueError('Claves/recetas duplicadas')
        counts = recs.groupby(['metodo','user_idx']).posicion.agg(['count','nunique','min','max'])
        if (len(counts)!=15750 or not counts['count'].eq(10).all() or not counts['nunique'].eq(10).all()
                or not counts['min'].eq(1).all() or not counts['max'].eq(10).all()):
            raise ValueError('Listas no tienen diez posiciones distintas 1..10')
        users = pd.read_csv(ruta_local(base,routes['usuarios']),sep='\t',header=None,names=['user_id','user_idx']).set_index('user_idx')
        items = pd.read_csv(ruta_local(base,routes['catalogo']),sep='\t',header=None,names=['course_id','course_idx']).set_index('course_idx')
        for column, size in (('user_idx',1575),('course_idx',7280)):
            if not pd.api.types.is_integer_dtype(recs[column]) or not recs[column].between(0,size-1).all():
                raise ValueError('Índice de salida inválido: '+column)
        np.testing.assert_array_equal(recs.user_id.to_numpy(),users.loc[recs.user_idx,'user_id'].to_numpy())
        np.testing.assert_array_equal(recs.course_id.to_numpy(),items.loc[recs.course_idx,'course_id'].to_numpy())
        parts = pd.read_csv(ruta_local(base,routes['particiones']))
        train = parts.loc[parts.split.isin(['train_interno','validacion'])]
        target = parts.loc[parts.split.eq('test')]
        seen = np.zeros((1575,7280),dtype=bool); seen[train.user_idx,train.course_idx]=True
        if seen[recs.user_idx.to_numpy(),recs.course_idx.to_numpy()].any():
            raise ValueError('Recomendaciones contienen vistos exteriores')
        n_rel = np.bincount(target.user_idx,minlength=1575)
        if not (n_rel>0).all() or not individual.n_objetivos.eq(n_rel[individual.user_idx.to_numpy()]).all():
            raise ValueError('Objetivos/denominadores por usuario incorrectos')
        metrics = ['P@10','R@10','nDCG@10','FSA@10','WHO@10']
        if not np.isfinite(individual[metrics].to_numpy()).all() or not np.isfinite(table[metrics+['Cobertura@10']].to_numpy()).all():
            raise ValueError('Métricas no finitas')
        for method in METODOS:
            rows = individual.loc[individual.metodo.eq(method)]
            r = recs.loc[recs.metodo.eq(method)]
            aggregate = table.loc[table.metodo.eq(method)]
            if (len(rows)!=1575 or set(rows.user_idx)!=set(range(1575)) or len(aggregate)!=1
                    or len(r)!=15750):
                raise ValueError('Población incompleta: '+method)
            agg = aggregate.iloc[0]
            for metric in metrics:
                np.testing.assert_allclose(agg[metric],rows[metric].mean(),rtol=0,atol=1e-14)
            if (agg['Cobertura@10'] != r.course_idx.nunique()/7280 or agg['n_recetas_catalogo'] != 7280
                    or agg['n_usuarios'] != 1575 or agg['n_objetivos_total'] != 30235):
                raise ValueError('Cobertura/denominadores agregados incorrectos')
        pd.testing.assert_frame_equal(baseline.reset_index(drop=True),table.loc[table.metodo.isin(BASES)].reset_index(drop=True),check_dtype=False)
        for comparison in info['familia_inferencial']:
            if comparison['exclusion_exige_identidad_con_base']:
                a = recs.loc[recs.metodo.eq(comparison['variante'])].sort_values(['user_idx','posicion']).course_idx.to_numpy()
                b = recs.loc[recs.metodo.eq(comparison['base'])].sort_values(['user_idx','posicion']).course_idx.to_numpy()
                np.testing.assert_array_equal(a,b)
                if comparison['incluir_inferencia'] or not comparison['identidad_verificada']:
                    raise ValueError('Exclusión por cero sin identidad comprobada')
        checks = ['Diez métodos completos; 157500 recomendaciones y 15750 filas individuales.',
                  'Claves, IDs, diez posiciones, no vistos exteriores y no duplicados verificados.',
                  'Promedios entre usuarios y cobertura global cotejados; cinco bases coinciden con tabla general.',
                  'Configuración congelada, entradas/split/salidas compatibles y parámetros de validación conservados.',
                  'Familia prevista e identidades condicionadas a parámetro cero registradas; inferencia pendiente de 09.']
        if queue['etapas']['08']['estado']!='completado':
            queue['etapas']['08']={'estado':'completado','motivo':'Criterios de cierre de evaluación test verificados.',
                                    'fecha':now,'verificaciones':checks,
                                    'evidencia':[routes[k] for k in ('config_congelada','registro_congelamiento','registro_test',
                                                                     'recomendaciones_test','metricas_test','baselines_midterm','comparacion_test')]
                                    +['registros/ejecuciones.jsonl','README.md']}
        qp.write_text(json.dumps(queue,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return {'estado':'verificado','comprobaciones':checks}
    except Exception as exc:
        reason=f'Cierre 08 incompleto: {type(exc).__name__}: {exc}'
        queue['bloqueada']=True
        if queue['primer_bloqueo'] is None: queue['primer_bloqueo']={'etapa':'08','motivo':reason,'fecha':now}
        queue['etapas']['08']={'estado':'incompleto','motivo':reason,'fecha':now,'evidencia':[routes['registro_test']]}
        qp.write_text(json.dumps(queue,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        raise
