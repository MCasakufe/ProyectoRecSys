"""Etapa 07: H-BPR comparte el entrenador NumPy y usa BPR como referencia fija."""
import json
import platform
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from funciones_recetas import (entrenar_bpr, puntajes_bpr, evaluar_metodo,
                               registrar_ejecucion, verificar_entradas, ruta_local, sha256)


def elegir_beta(rows, *, ndcg_bpr, fsa_bpr, retencion):
    admissible = [r for r in rows if r['nDCG@10'] >= retencion * ndcg_bpr]
    if not any(r['FSA@10'] < fsa_bpr for r in admissible):
        return next(r for r in rows if r['beta'] == 0), 'sin_mejora_fsa_estricta_admisible'
    return min(admissible, key=lambda r: (r['FSA@10'], -r['WHO@10'],
                                         -r['nDCG@10'], r['beta'])), 'mejor_fsa_admisible_desempates_who_ndcg_beta'


def seleccionar_beta_validacion(base, config, contexto, *, usuarios, catalogo, fsa, who):
    base = Path(base).resolve()
    q = json.loads((base/'registros/estado_cola_05_12.json').read_text(encoding='utf-8'))
    if (q['bloqueada'] or any(q['etapas'][f'{n:02}']['estado'] != 'completado' for n in range(1, 7))
            or q['etapas']['07']['estado'] != 'en_curso'):
        raise RuntimeError('Control de cola no autoriza ejecutar 07')
    if contexto['fase'] != 'validacion':
        raise ValueError('La selección beta solo admite validación')
    if config['seleccion_pendiente']['beta_hbpr'] is not None:
        raise ValueError('Beta ya fue seleccionado; verificar y reutilizar')
    grid = config['hbpr']['grilla_beta']
    if grid != [0, .01, .02, .05, .10, .25, .50] or config['hbpr']['ponderar_por_diferencia_nutricional']:
        raise ValueError('Grilla/protocolo H-BPR distinto del plan')
    routes = config['rutas']
    output_keys = ('seleccion_beta_validacion', 'factores_hbpr_validacion', 'registro_beta_validacion',
                   'metricas_hbpr_validacion', 'recomendaciones_hbpr_validacion')
    paths = {k: ruta_local(base, routes[k]) for k in output_keys}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError('Existen salidas H-BPR; no sobrescribir sin revisar trazabilidad')
    review_path = base/'registros/revision_hbpr_etapa07.json'
    review = json.loads(review_path.read_text(encoding='utf-8'))
    checks = review['comprobaciones_previas']
    if checks['estado'] != 'verificado' or checks['sorteos_nutricionales_beta0'] != 0:
        raise ValueError('Faltan comprobaciones H-BPR previas')
    hash_inputs = verificar_entradas(base, config)
    config_before = sha256(base/'config.json')
    report = json.loads(ruta_local(base, routes['registro_bpr_validacion']).read_text(encoding='utf-8'))
    lambda_report = json.loads(ruta_local(base, routes['registro_lambda_validacion']).read_text(encoding='utf-8'))
    if report['estado'] != 'completa' or lambda_report['estado'] != 'completa':
        raise ValueError('BPR o márgenes sin cierre')
    for mapping in (report['sha256_artefactos'], report['sha256_entradas'], report['sha256_particiones'],
                    lambda_report['referencias']['sha256_modelos']):
        for relative, digest in mapping.items():
            if sha256(ruta_local(base, relative)) != digest:
                raise ValueError('Referencia incompatible: '+relative)
    selected = config['seleccion_pendiente']['bpr']
    fixed = {k: selected[k] for k in ('factores', 'lr', 'regularizacion', 'epocas', 'batch',
                                     'semilla', 'intentos_negativos', 'init_std')}
    expected = {'factores': 64, 'epocas': 40, 'batch': 1024, 'semilla': 42,
                'intentos_negativos': 5, 'init_std': .1}
    if any(fixed[k] != v for k, v in expected.items()) or selected['sesgo_inicial'] != 0 or selected['init_media'] != 0:
        raise ValueError('Hiperparámetros base incompatibles')
    old_grid = pd.read_csv(ruta_local(base, routes['grilla_bpr_validacion']), float_precision='round_trip')
    old_row = old_grid.loc[old_grid.seleccionada].iloc[0]
    if old_row.lr != fixed['lr'] or old_row.regularizacion != fixed['regularizacion']:
        raise ValueError('Hiperparámetros distintos del BPR elegido en 05')
    base_audit = next(r for r in report['corridas'] if r['lr'] == fixed['lr'] and r['regularizacion'] == fixed['regularizacion'])
    base_metrics = lambda_report['referencias']['bases']['bpr']
    metric_names = config['metricas']['principales']
    for metric in metric_names:
        np.testing.assert_allclose(old_row[metric], base_metrics[metric], rtol=0, atol=1e-14)
    delta_before = config['seleccion_pendiente']['delta_bpr']
    threshold = base_metrics['umbral']
    if (base_metrics['nDCG@10'] <= 0 or delta_before != base_metrics['delta']
            or delta_before != review['margen_bpr_previo']
            or threshold != .95 * base_metrics['nDCG@10']):
        raise ValueError('Margen BPR de 06 ausente o incompatible')
    n_users, n_items = contexto['seen'].shape
    training_context = {'train': contexto['train'], 'seen': contexto['seen']}
    h = (12 - np.asarray(fsa)) / 8
    nutritional_keys = ('pares_nutricionales_propuestos', 'pares_nutricionales_actualizados',
                        'pares_nutricionales_descartados', 'pares_nutricionales_misma_receta',
                        'pares_nutricionales_empate_distintos')
    population_keys = ('n_usuarios', 'n_usuarios_sin_objetivos', 'k', 'n_objetivos_total',
                       'min_objetivos_usuario', 'max_objetivos_usuario', 'n_recomendaciones',
                       'n_recetas_recomendadas', 'n_recetas_catalogo')
    # La fila cero usa la corrida trazada, sin ajuste ni evaluación repetidos.
    reuse_started = time.perf_counter()
    with np.load(ruta_local(base, routes['factores_bpr_validacion']), allow_pickle=False) as z:
        best_model = {k: z[k] for k in ('P', 'Q', 'bias')}
    best_ind = pd.read_csv(ruta_local(base, routes['metricas_bpr_validacion']), float_precision='round_trip')
    best_recs = pd.read_csv(ruta_local(base, routes['recomendaciones_bpr_validacion']))
    zero = {'fase': 'validacion', 'metodo': 'hbpr', 'beta': 0, **fixed,
            **{k: old_row[k] for k in (*metric_names, *population_keys)},
            **base_audit['incidencias'], **{k: 0 for k in nutritional_keys},
            'origen': 'bpr_etapa05_reutilizado', 'estado': 'reutilizada', 'error': None,
            'segundos_entrenamiento_etapa07': 0.0, 'segundos_puntuacion_etapa07': 0.0,
            'segundos_evaluacion_etapa07': 0.0,
            'segundos_entrenamiento_origen': float(old_row.segundos_entrenamiento),
            'segundos_total_etapa07': time.perf_counter()-reuse_started}
    rows = [zero]
    audits = [{'beta': 0, 'origen': 'etapa05', 'sha256_inicializacion': base_audit['sha256_inicializacion'],
               'sha256_secuencia': None, 'incidencias': {**base_audit['incidencias'], **{k: 0 for k in nutritional_keys}},
               'muestreo_por_epoca': [{**e, **{k: 0 for k in nutritional_keys}} for e in base_audit['muestreo_por_epoca']]}]
    best_key = (base_metrics['FSA@10'], -base_metrics['WHO@10'], -base_metrics['nDCG@10'], 0)
    for beta in grid[1:]:
        row = {'fase': 'validacion', 'metodo': 'hbpr', 'beta': beta, **fixed,
               'origen': 'entrenada_desde_cero_etapa07', 'estado': 'fallida', 'error': None,
               'segundos_entrenamiento_etapa07': None, 'segundos_puntuacion_etapa07': None,
               'segundos_evaluacion_etapa07': None, 'segundos_entrenamiento_origen': None}
        started = time.perf_counter()
        model = scores = individual = recs = None
        try:
            fit_started = time.perf_counter()
            model = entrenar_bpr(training_context, h=h, beta=beta, progreso=True, **fixed)
            row['segundos_entrenamiento_etapa07'] = time.perf_counter()-fit_started
            if model['sha256_inicializacion'] != base_audit['sha256_inicializacion']:
                raise ValueError('Inicialización distinta de BPR base')
            score_started = time.perf_counter()
            scores = puntajes_bpr(model, hilos_blas=config['operacion']['hilos_blas'])
            if scores.shape != (n_users, n_items):
                raise ValueError('Scores H-BPR mal alineados')
            row['segundos_puntuacion_etapa07'] = time.perf_counter()-score_started
            eval_started = time.perf_counter()
            aggregate, individual, recs = evaluar_metodo('hbpr', scores, contexto,
                                                        usuarios=usuarios, catalogo=catalogo, fsa=fsa, who=who, k=10)
            row['segundos_evaluacion_etapa07'] = time.perf_counter()-eval_started
            row.update({k: aggregate[k] for k in (*metric_names, *population_keys)})
            row.update(model['incidencias']); row['estado'] = 'ejecutada'
            audits.append({'beta': beta, 'origen': 'etapa07', 'sha256_inicializacion': model['sha256_inicializacion'],
                           'sha256_secuencia': model['sha256_secuencia'], 'incidencias': model['incidencias'],
                           'muestreo_por_epoca': model['muestreo_por_epoca']})
            key = (row['FSA@10'], -row['WHO@10'], -row['nDCG@10'], beta)
            if (row['nDCG@10'] >= threshold and row['FSA@10'] < base_metrics['FSA@10']
                    and key < best_key):
                best_key, best_model, best_ind, best_recs = key, model, individual, recs
            print(f"H-BPR beta={beta}: nDCG={row['nDCG@10']:.12g}, FSA={row['FSA@10']:.12g}; "
                  f"descartados={row['pares_nutricionales_descartados']}, residuales={row['coincidencias_residuales']}", flush=True)
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
            print(f"H-BPR beta={beta} FALLÓ: {row['error']}", flush=True)
        finally:
            row['segundos_total_etapa07'] = time.perf_counter()-started
            rows.append(row)
            model = scores = individual = recs = None
    for row in rows:
        row.update(referencia='bpr', ndcg_bpr=base_metrics['nDCG@10'], fsa_bpr=base_metrics['FSA@10'],
                   who_bpr=base_metrics['WHO@10'], umbral_ndcg=threshold, delta_bpr=delta_before,
                   admisible=row.get('nDCG@10', -np.inf) >= threshold,
                   mejora_fsa_estricta=row.get('FSA@10', np.inf) < base_metrics['FSA@10'],
                   seleccionada=False, motivo='pendiente_seleccion' if row['estado'] != 'fallida' else 'fallo_de_ejecucion')
    for path in paths.values(): path.parent.mkdir(parents=True, exist_ok=True)
    if any(row['estado'] == 'fallida' for row in rows):
        pd.DataFrame(rows).to_csv(paths['seleccion_beta_validacion'], index=False, lineterminator='\n')
        raise RuntimeError('Grilla H-BPR incompleta: '+str([r for r in rows if r['estado'] == 'fallida']))
    winner, reason = elegir_beta(rows, ndcg_bpr=base_metrics['nDCG@10'], fsa_bpr=base_metrics['FSA@10'], retencion=.95)
    if winner['beta'] != best_key[3]:
        raise RuntimeError('El modelo guardado no corresponde a la selección beta')
    for row in rows:
        row['seleccionada'] = row['beta'] == winner['beta']
        row['motivo'] = (reason if row['seleccionada'] else 'no_admisible_retencion' if not row['admisible']
                         else 'admisible_sin_mejora_fsa_estricta' if not row['mejora_fsa_estricta']
                         else 'admisible_no_seleccionada_por_regla')
    table = pd.DataFrame(rows)
    table.to_csv(paths['seleccion_beta_validacion'], index=False, lineterminator='\n')
    np.savez_compressed(paths['factores_hbpr_validacion'], P=best_model['P'], Q=best_model['Q'],
                        bias=best_model['bias'], beta=winner['beta'], **fixed)
    best_ind, best_recs = best_ind.copy(), best_recs.copy()
    for frame in (best_ind, best_recs): frame['metodo'] = 'hbpr'; frame['beta'] = winner['beta']
    best_ind.to_csv(paths['metricas_hbpr_validacion'], index=False, lineterminator='\n')
    best_recs.to_csv(paths['recomendaciones_hbpr_validacion'], index=False, lineterminator='\n')
    reference = {'modelo': 'bpr', 'parametros': selected, 'metricas_base': base_metrics,
                 'delta_bpr_etapa06': delta_before, 'umbral_ndcg': threshold,
                 'sha256_entradas': hash_inputs, 'sha256_particiones': report['sha256_particiones'],
                 'sha256_modelo_bpr': {routes['factores_bpr_validacion']: sha256(ruta_local(base, routes['factores_bpr_validacion']))},
                 'sha256_grilla_bpr': sha256(ruta_local(base, routes['grilla_bpr_validacion'])),
                 'sha256_registro_margen06': sha256(ruta_local(base, routes['registro_lambda_validacion']))}
    config['seleccion_pendiente']['beta_hbpr'] = winner['beta']
    config['seleccion_pendiente']['estado'] = 'parametros_elegidos_pendiente_congelacion_test'
    config['hbpr']['referencia_bpr_etapa07'] = reference
    config['hbpr']['seleccion'] = {'fase': 'validacion', 'beta': winner['beta'], 'motivo': reason,
                                  'regla': 'retención nDCG BPR >=0.95; mejora FSA estricta; FSA asc, WHO desc, nDCG desc, beta asc; fallback beta=0'}
    config['proyecto'].update(etapa_actual='07_seleccion_beta_validacion', estado='beta_elegido_solo_validacion_test_pendiente')
    if config['seleccion_pendiente']['delta_bpr'] != delta_before:
        raise RuntimeError('El margen BPR no debe cambiar')
    (base/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    positive_audits = [r for r in audits if r['beta'] > 0]
    same_negatives = len({r['sha256_secuencia']['negativos'] for r in positive_audits}) == 1
    same_positives = len({r['sha256_secuencia']['positivos'] for r in positive_audits}) == 1
    artifacts = {routes[k]: sha256(paths[k]) for k in output_keys if k != 'registro_beta_validacion'}
    code_paths = ('funciones_recetas.py', 'seleccion_beta.py', 'comprobaciones_hbpr.py', 'midterm_recetas_response_2.ipynb')
    info = {'etapa': '07_seleccion_beta_validacion', 'estado': 'completa', 'fase': 'validacion',
            'fecha': datetime.now(ZoneInfo('America/Santiago')).isoformat(), 'python': platform.python_version(),
            'filas': 7, 'ajustes_nuevos_beta_positiva': 6, 'beta_cero_reutiliza_05': True,
            'referencia_bpr': reference, 'beta_elegido': winner['beta'], 'motivo': reason,
            'comprobaciones_previas': checks, 'corridas': audits,
            'politica_rng': review['rng'], 'negativos_beta_positivas_identicos_verificados': same_negatives,
            'permutaciones_beta_positivas_identicas_verificadas': same_positives,
            'negativos_identicos_frente_bpr0': 'no afirmado; 05 no guardó traza completa; beta>0 añade sorteos',
            'delta_bpr_conservado': config['seleccion_pendiente']['delta_bpr'] == delta_before,
            'tiempo_segundos_etapa07': float(table.segundos_total_etapa07.sum()),
            'test_ejecutado': False, 'who_en_entrenamiento': False, 'ponderacion_diferencia_fsa': False,
            'fallos': [], 'sha256_artefactos': artifacts,
            'sha256_config_antes': config_before, 'sha256_config_cierre': sha256(base/'config.json'),
            'sha256_codigo': {p: sha256(base/p) for p in code_paths},
            'sha256_revision_previa': sha256(review_path)}
    paths['registro_beta_validacion'].write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    registrar_ejecucion(base, config, etapa='07_seleccion_beta_validacion', fase='validacion', hashes=hash_inputs,
                       decisiones=[review['revision'], review['rng'], 'Beta cero reutiliza corrida 05; seis positivas ajustadas desde cero.',
                                   'Referencia única BPR de validación y delta de 06 conservado; sin test, WHO en entrenamiento ni ponderación FSA.'],
                       comprobaciones=info)
    return table, info


def verificar_cierre_beta(base, config):
    """Verificación de cierre de 07 sin repetir los seis ajustes H-BPR."""
    base = Path(base).resolve()
    qp = base/'registros/estado_cola_05_12.json'
    q = json.loads(qp.read_text(encoding='utf-8'))
    if q['bloqueada']:
        raise RuntimeError('Cola bloqueada; requiere reparación y reanudación explícitas')
    routes = config['rutas']; now = datetime.now(ZoneInfo('America/Santiago')).isoformat()
    try:
        info = json.loads(ruta_local(base, routes['registro_beta_validacion']).read_text(encoding='utf-8'))
        if (info['estado'] != 'completa' or info['filas'] != 7 or info['ajustes_nuevos_beta_positiva'] != 6
                or not info['beta_cero_reutiliza_05'] or info['fallos'] or info['test_ejecutado']):
            raise ValueError('Registro beta sin cierre de siete filas completas')
        if (info['comprobaciones_previas']['estado'] != 'verificado'
                or info['comprobaciones_previas']['sorteos_nutricionales_beta0'] != 0):
            raise ValueError('Faltan comprobaciones pequeñas o beta cero consume RNG nutricional')
        for group in ('sha256_entradas', 'sha256_particiones', 'sha256_modelo_bpr'):
            for p, h in info['referencia_bpr'][group].items():
                if sha256(ruta_local(base, p)) != h:
                    raise ValueError('Referencia incompatible: '+p)
        for p, h in info['sha256_artefactos'].items():
            if sha256(ruta_local(base, p)) != h:
                raise ValueError('Salida incompatible: '+p)
        table = pd.read_csv(ruta_local(base, routes['seleccion_beta_validacion']), float_precision='round_trip')
        if (len(table) != 7 or set(table.beta) != {0, .01, .02, .05, .1, .25, .5}
                or not table.estado.isin(['reutilizada', 'ejecutada']).all()
                or table.seleccionada.sum() != 1 or not table.fase.eq('validacion').all()):
            raise ValueError('Grilla beta incompleta')
        if not np.isfinite(table[config['metricas']['principales']].to_numpy()).all():
            raise ValueError('Métricas H-BPR no finitas')
        if not (table.n_usuarios.eq(1575).all() and table.n_objetivos_total.eq(24179).all()
                and table.n_recomendaciones.eq(15750).all() and table.n_recetas_catalogo.eq(7280).all()):
            raise ValueError('Población o denominadores incorrectos')
        ref = info['referencia_bpr']; metrics = ref['metricas_base']
        if (config['seleccion_pendiente']['delta_bpr'] != ref['delta_bpr_etapa06']
                or not table.delta_bpr.eq(ref['delta_bpr_etapa06']).all()
                or not table.umbral_ndcg.eq(ref['umbral_ndcg']).all()
                or not table.ndcg_bpr.eq(metrics['nDCG@10']).all()):
            raise ValueError('Se alteró la referencia BPR o su margen de 06')
        if (not np.array_equal(table.admisible, table['nDCG@10'] >= ref['umbral_ndcg'])
                or not np.array_equal(table.mejora_fsa_estricta, table['FSA@10'] < metrics['FSA@10'])):
            raise ValueError('Admisibilidad/mejora incorrectas')
        winner, _ = elegir_beta(table.to_dict('records'), ndcg_bpr=metrics['nDCG@10'],
                               fsa_bpr=metrics['FSA@10'], retencion=.95)
        if (table.loc[table.seleccionada, 'beta'].iloc[0] != winner['beta']
                or config['seleccion_pendiente']['beta_hbpr'] != winner['beta']):
            raise ValueError('Beta elegida no cumple la regla')
        for run in info['corridas']:
            if len(run['muestreo_por_epoca']) != 40 or run['incidencias']['pares'] != 96734*40:
                raise ValueError('Recorrido por época incompleto')
            if run['beta'] > 0:
                for e in run['muestreo_por_epoca']:
                    if (e['pares_nutricionales_propuestos'] != 96734
                            or e['pares_nutricionales_actualizados'] + e['pares_nutricionales_descartados'] != 96734
                            or e['pares_nutricionales_misma_receta'] + e['pares_nutricionales_empate_distintos'] != e['pares_nutricionales_descartados']):
                        raise ValueError('Conteos nutricionales incoherentes')
        with np.load(ruta_local(base, routes['factores_hbpr_validacion']), allow_pickle=False) as z:
            for key, shape in (('P', (1575,64)), ('Q', (7280,64)), ('bias', (7280,))):
                if z[key].shape != shape or not np.isfinite(z[key]).all():
                    raise ValueError('Modelo H-BPR guardado inválido: '+key)
            if float(z['beta']) != winner['beta']:
                raise ValueError('Modelo guardado no coincide con beta')
            if winner['beta'] == 0:
                with np.load(ruta_local(base, routes['factores_bpr_validacion']), allow_pickle=False) as old:
                    for key in ('P','Q','bias'): np.testing.assert_array_equal(z[key], old[key])
        for key, count in (('metricas_hbpr_validacion',1575), ('recomendaciones_hbpr_validacion',15750)):
            frame = pd.read_csv(ruta_local(base, routes[key]))
            if len(frame) != count or not frame.metodo.eq('hbpr').all() or not frame.beta.eq(winner['beta']).all():
                raise ValueError('Salida individual H-BPR incompleta')
        checks = ['Siete filas completas: beta cero reutilizada y seis ajustes positivos desde cero.',
                  'Seis métricas finitas, población íntegra y elección por BPR fijo, retención y mejora FSA estricta.',
                  'Delta BPR de 06 conservado; hashes de datos/split/modelo y salidas vigentes.',
                  'Cuarenta épocas completas por corrida; propuestas, descartes nutricionales y residuales trazados.',
                  'Casos pequeños de beta cero, RNG, paso nutricional, empates e historial aprobados; sin test.']
        if q['etapas']['07']['estado'] != 'completado':
            q['etapas']['07'] = {'estado':'completado', 'motivo':'Criterios de cierre H-BPR verificados.',
                                  'fecha':now, 'verificaciones':checks,
                                  'evidencia':[routes[k] for k in ('seleccion_beta_validacion','registro_beta_validacion','factores_hbpr_validacion','metricas_hbpr_validacion','recomendaciones_hbpr_validacion')]
                                  + ['registros/revision_hbpr_etapa07.json','registros/ejecuciones.jsonl','config.json','README.md']}
        qp.write_text(json.dumps(q,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return {'estado':'verificado','comprobaciones':checks}
    except Exception as exc:
        reason=f'Cierre 07 incompleto: {type(exc).__name__}: {exc}'
        q['bloqueada']=True
        if q['primer_bloqueo'] is None: q['primer_bloqueo']={'etapa':'07','motivo':reason,'fecha':now}
        q['etapas']['07']={'estado':'incompleto','motivo':reason,'fecha':now,'evidencia':[routes['registro_beta_validacion']]}
        qp.write_text(json.dumps(q,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        raise
