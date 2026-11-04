"""Etapa 06 del notebook: reordenamientos sobre factores locales ya elegidos."""
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from funciones_recetas import (aditivo, multiplicativo, evaluar_metodo, top_k,
                               puntajes_bpr, sha256, ruta_local, verificar_entradas,
                               registrar_ejecucion)


def elegir_lambda(rows, *, ndcg_base, fsa_base, retencion):
    """Compara valores completos; ausencia de mejora estricta devuelve cero."""
    admissible = [r for r in rows if r['nDCG@10'] >= retencion * ndcg_base]
    improvements = [r for r in admissible if r['FSA@10'] < fsa_base]
    if not improvements:
        return next(r for r in rows if r['lambda'] == 0), 'sin_mejora_fsa_estricta_admisible'
    return min(admissible, key=lambda r: (r['FSA@10'], -r['WHO@10'],
                                         -r['nDCG@10'], r['lambda'])), 'mejor_fsa_admisible_desempates_who_ndcg_lambda'


def seleccionar_lambda_validacion(base, config, contexto, *, usuarios, catalogo, fsa, who):
    from comprobaciones_reordenamientos import comprobar_reordenamientos

    base = Path(base).resolve()
    queue = json.loads((base/'registros/estado_cola_05_12.json').read_text(encoding='utf-8'))
    if (queue['bloqueada'] or any(queue['etapas'][f'{i:02}']['estado'] != 'completado' for i in range(1, 6))
            or queue['etapas']['06']['estado'] != 'en_curso'):
        raise RuntimeError('El control de cola no autoriza ejecutar 06')
    if contexto['fase'] != 'validacion':
        raise ValueError('La selección lambda solo admite validación')
    grid = config['reordenamientos']['grilla_lambda']
    if grid != [0, .02, .05, .10, .15, .20, .30, .40, .50, .60, .80, 1]:
        raise ValueError('La grilla lambda difiere del protocolo')
    if any(config['seleccion_pendiente'][key] is not None for key in ('lambda_als', 'lambda_bpr')):
        raise ValueError('Lambda ya seleccionado; verificar y reutilizar, sin repetir')
    ret = config['seleccion_nutricional']['retencion_minima_ndcg']
    fraction = config['seleccion_nutricional']['margen_fraccion_ndcg_base']
    if ret != .95 or fraction != .05:
        raise ValueError('Retención/margen distintos del protocolo')
    routes = config['rutas']
    keys = ('seleccion_lambda_validacion', 'metricas_aditivos_validacion',
            'recomendaciones_aditivos_validacion', 'registro_lambda_validacion')
    paths = {k: ruta_local(base, routes[k]) for k in keys}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError('Hay artefactos de 06; no se sobrescriben sin revisar trazabilidad')
    checks = comprobar_reordenamientos()
    hashes_inputs = verificar_entradas(base, config)
    config_before = sha256(base/'config.json')
    n_users, n_items = contexto['seen'].shape
    candidates = ~contexto['seen']
    fsa, who = np.asarray(fsa), np.asarray(who)
    h = (12 - fsa) / 8
    scores, bases, native_lists, models_sha = {}, {}, {}, {}
    split_sha = {}
    # Primero recuperar y verificar ambas bases; fijar márgenes antes del barrido.
    for model in ('als', 'bpr'):
        report = json.loads(ruta_local(base, routes[f'registro_{model}_validacion']).read_text(encoding='utf-8'))
        if report['estado'] != 'completa' or report['test_ejecutado']:
            raise ValueError('Base sin cierre de validación: ' + model)
        groups = ('sha256_entradas_y_split',) if model == 'als' else ('sha256_entradas', 'sha256_particiones')
        for group in groups:
            for relative, digest in report[group].items():
                if sha256(ruta_local(base, relative)) != digest:
                    raise ValueError('Entrada/split incompatible con modelo: ' + relative)
                if relative == routes['particiones'] or relative == routes['resumen_particiones']:
                    split_sha[relative] = digest
        factor_path = ruta_local(base, routes[f'factores_{model}_validacion'])
        factor_digest = sha256(factor_path)
        if report['sha256_artefactos'][routes[f'factores_{model}_validacion']] != factor_digest:
            raise ValueError('Factores sin trazabilidad: ' + model)
        models_sha[routes[f'factores_{model}_validacion']] = factor_digest
        with np.load(factor_path, allow_pickle=False) as z:
            if model == 'als':
                if z['user_factors'].shape[0] != n_users or z['item_factors'].shape[0] != n_items:
                    raise ValueError('Factores ALS no alineados')
                with threadpool_limits(limits=config['operacion']['hilos_blas'], user_api='blas'):
                    scores[model] = z['user_factors'] @ z['item_factors'].T
            else:
                scores[model] = puntajes_bpr({key: z[key] for key in ('P', 'Q', 'bias')},
                                             hilos_blas=config['operacion']['hilos_blas'])
        if scores[model].shape != (n_users, n_items) or not np.isfinite(scores[model]).all():
            raise ValueError('Scores base no finitos o mal alineados: ' + model)
        aggregate, _, recs = evaluar_metodo(model, scores[model], contexto,
                                           usuarios=usuarios, catalogo=catalogo, fsa=fsa, who=who, k=10)
        previous = pd.read_csv(ruta_local(base, routes[f'grilla_{model}_validacion']), float_precision='round_trip')
        old = previous.loc[previous.seleccionada].iloc[0]
        for metric in config['metricas']['principales']:
            np.testing.assert_allclose(aggregate[metric], old[metric], rtol=0, atol=1e-14)
        ndcg = aggregate['nDCG@10']
        if ndcg <= 0 or ndcg != config['seleccion_pendiente'][f'ndcg_base_validacion_{model}']:
            raise ValueError('nDCG base cero o distinto de la selección: ' + model)
        bases[model] = {**aggregate, 'umbral': ret * ndcg, 'delta': fraction * ndcg}
        native_lists[model] = recs.course_idx.to_numpy().reshape(n_users, 10)
    references = {'fase': 'validacion', 'bases': bases, 'sha256_entradas': hashes_inputs,
                  'sha256_particiones': split_sha, 'sha256_modelos': models_sha,
                  'regla_delta': '0.05 * nDCG_base_validacion; escala absoluta; fijado antes de evaluar lambda'}
    config['seleccion_nutricional']['referencias_fijadas_etapa06'] = references
    for model in ('als', 'bpr'):
        config['seleccion_pendiente'][f'delta_{model}'] = bases[model]['delta']
    (base/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    rows, payloads, endpoints, multiplicative = [], {}, {}, {}
    start_all = time.perf_counter()
    for model in ('als', 'bpr'):
        for lam in grid:
            started = time.perf_counter()
            transformed = aditivo(scores[model], fase='validacion', candidatas=candidates, lam=lam, h=h)
            aggregate, individual, recs = evaluar_metodo(model+'_aditivo', transformed, contexto,
                                                        usuarios=usuarios, catalogo=catalogo, fsa=fsa, who=who, k=10)
            lists = recs.course_idx.to_numpy().reshape(n_users, 10)
            if lam == 0:
                np.testing.assert_array_equal(lists, native_lists[model])
                endpoints[model+'_lambda0_listas_base_exactas'] = True
            if lam == 1:
                expected = top_k(np.broadcast_to(h, (n_users, n_items)), contexto, k=10)
                np.testing.assert_array_equal(lists, expected)
                endpoints[model+'_lambda1_solo_h_e_indice'] = True
            row = {'fase': 'validacion', 'modelo': model, 'metodo': model+'_aditivo', 'lambda': lam,
                   **{k: v for k, v in aggregate.items() if k not in ('fase', 'metodo', 'etiqueta')},
                   **{'base_'+m: bases[model][m] for m in config['metricas']['principales']},
                   'referencia_base': model, 'umbral_ndcg': bases[model]['umbral'],
                   'delta': bases[model]['delta'],
                   'admisible': aggregate['nDCG@10'] >= bases[model]['umbral'],
                   'mejora_fsa_estricta': aggregate['FSA@10'] < bases[model]['FSA@10'],
                   'seleccionada': False, 'motivo': '', 'estado': 'evaluada',
                   'segundos': time.perf_counter()-started}
            rows.append(row)
            individual['lambda'], recs['lambda'] = lam, lam
            payloads[(model, lam)] = (individual, recs)
            print(f"{model} lambda={lam}: nDCG={row['nDCG@10']:.12g}, FSA={row['FSA@10']:.12g}, admisible={row['admisible']}", flush=True)
        mult = multiplicativo(scores[model], fase='validacion', candidatas=candidates, fsa=fsa)
        lists = top_k(mult, contexto, k=10)
        if (lists.shape != (n_users, 10) or np.take_along_axis(contexto['seen'], lists, axis=1).any()
                or (np.diff(np.sort(lists, axis=1), axis=1) == 0).any()):
            raise ValueError('Listas multiplicativas inválidas')
        multiplicative[model] = {'listas_validas': True, 'usuarios': n_users,
                                 'posiciones': int(lists.size), 'metricas_principales_evaluadas': False}
    selected_individual, selected_recs, winners = [], [], {}
    for model in ('als', 'bpr'):
        subset = [r for r in rows if r['modelo'] == model]
        winner, reason = elegir_lambda(subset, ndcg_base=bases[model]['nDCG@10'],
                                       fsa_base=bases[model]['FSA@10'], retencion=ret)
        winners[model] = {'lambda': winner['lambda'], 'motivo': reason,
                          'metricas': {m: winner[m] for m in config['metricas']['principales']}}
        for row in subset:
            row['seleccionada'] = row['lambda'] == winner['lambda']
            row['motivo'] = (reason if row['seleccionada'] else 'no_admisible_retencion' if not row['admisible']
                             else 'admisible_sin_mejora_fsa_estricta' if not row['mejora_fsa_estricta']
                             else 'admisible_no_seleccionada_por_regla')
        individual, recs = payloads[(model, winner['lambda'])]
        selected_individual.append(individual); selected_recs.append(recs)
        config['seleccion_pendiente'][f'lambda_{model}'] = winner['lambda']
    table = pd.DataFrame(rows)
    if len(table) != 24 or table.seleccionada.sum() != 2:
        raise ValueError('Selección lambda incompleta')
    for p in paths.values(): p.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths['seleccion_lambda_validacion'], index=False, lineterminator='\n')
    pd.concat(selected_individual, ignore_index=True).to_csv(paths['metricas_aditivos_validacion'], index=False, lineterminator='\n')
    pd.concat(selected_recs, ignore_index=True).to_csv(paths['recomendaciones_aditivos_validacion'], index=False, lineterminator='\n')
    config['proyecto'].update(etapa_actual='06_seleccion_lambda_validacion', estado='lambda_y_margenes_fijados_beta_pendiente')
    config['seleccion_pendiente']['estado'] = 'lambda_seleccionado_beta_pendiente'
    (base/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    artifacts = {routes[k]: sha256(paths[k]) for k in keys if k != 'registro_lambda_validacion'}
    code_paths = ('funciones_recetas.py', 'seleccion_lambda.py', 'comprobaciones_reordenamientos.py', 'midterm_recetas_response_2.ipynb')
    info = {'etapa': '06_seleccion_lambda_validacion', 'estado': 'completa', 'fase': 'validacion',
            'fecha': datetime.now(ZoneInfo('America/Santiago')).isoformat(),
            'configuraciones_evaluadas': 24, 'referencias': references, 'selecciones': winners,
            'comprobaciones_numericas': checks, 'extremos': endpoints,
            'multiplicativo_fsa': multiplicative, 'test_ejecutado': False, 'entrenamientos_repetidos': False,
            'who_en_score': False, 'tiempo_segundos_barrido': time.perf_counter()-start_all,
            'sha256_artefactos': artifacts, 'sha256_config_antes': config_before,
            'sha256_config_cierre': sha256(base/'config.json'),
            'sha256_codigo': {p: sha256(base/p) for p in code_paths}}
    paths['registro_lambda_validacion'].write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    registrar_ejecucion(base, config, etapa='06_seleccion_lambda_validacion', fase='validacion',
                       hashes=hashes_inputs,
                       decisiones=['Factores 04/05 reutilizados sin entrenar; bases reevaluadas solo en validación.',
                                   'Min–max float64 únicamente entre candidatas no vistas; rango cero a cero.',
                                   'Delta absoluto fijado con base antes del barrido; retención 0.95; mejora FSA estricta.',
                                   'WHO solo métrica/desempate de selección; lambda=1 ordena por h e índice.',
                                   'Multiplicativo FSA verificado sin parámetro extra; sin evaluación test.'],
                       comprobaciones=info)
    return table, info


def verificar_cierre_lambda(base, config):
    """Comprueba artefactos de 06 y cierra la cola sin repetir el barrido."""
    base = Path(base).resolve()
    qp = base/'registros/estado_cola_05_12.json'
    queue = json.loads(qp.read_text(encoding='utf-8'))
    if queue['bloqueada']:
        raise RuntimeError('Cola bloqueada; requiere reparación y reanudación explícitas')
    now = datetime.now(ZoneInfo('America/Santiago')).isoformat()
    routes = config['rutas']
    try:
        info = json.loads(ruta_local(base, routes['registro_lambda_validacion']).read_text(encoding='utf-8'))
        if info['estado'] != 'completa' or info['configuraciones_evaluadas'] != 24 or info['test_ejecutado']:
            raise ValueError('Registro lambda sin cierre completo en validación')
        if not all(info['extremos'].values()) or info['comprobaciones_numericas']['estado'] != 'verificado':
            raise ValueError('Faltan comprobaciones de extremos o ejemplos numéricos')
        for group in ('sha256_entradas', 'sha256_particiones', 'sha256_modelos'):
            for relative, digest in info['referencias'][group].items():
                if sha256(ruta_local(base, relative)) != digest:
                    raise ValueError('Referencia incompatible: '+relative)
        for relative, digest in info['sha256_artefactos'].items():
            if sha256(ruta_local(base, relative)) != digest:
                raise ValueError('Salida incompatible: '+relative)
        table = pd.read_csv(ruta_local(base, routes['seleccion_lambda_validacion']), float_precision='round_trip')
        if (len(table) != 24 or not table.fase.eq('validacion').all()
                or not table.estado.eq('evaluada').all() or table.seleccionada.sum() != 2
                or not np.isfinite(table[config['metricas']['principales']]).all().all()):
            raise ValueError('Tabla lambda incompleta')
        for model in ('als', 'bpr'):
            subset = table.loc[table.modelo.eq(model)]
            if len(subset) != 12 or set(subset['lambda']) != set(config['reordenamientos']['grilla_lambda']):
                raise ValueError('Grilla de doce lambda incompleta: '+model)
            base_metrics = info['referencias']['bases'][model]
            ndcg, fsa = base_metrics['nDCG@10'], base_metrics['FSA@10']
            if ndcg <= 0:
                raise ValueError('Base cero: revisar circuito '+model)
            delta, threshold = .05 * ndcg, .95 * ndcg
            if (config['seleccion_pendiente'][f'delta_{model}'] != delta
                    or not subset.delta.eq(delta).all() or not subset.umbral_ndcg.eq(threshold).all()):
                raise ValueError('Margen/umbral no coinciden con la base fijada')
            if not np.array_equal(subset.admisible, subset['nDCG@10'] >= threshold):
                raise ValueError('Admisibilidad incorrecta')
            if not np.array_equal(subset.mejora_fsa_estricta, subset['FSA@10'] < fsa):
                raise ValueError('Mejora estricta FSA incorrecta')
            winner, _ = elegir_lambda(subset.to_dict('records'), ndcg_base=ndcg, fsa_base=fsa, retencion=.95)
            selected = subset.loc[subset.seleccionada]
            if (len(selected) != 1 or selected['lambda'].iloc[0] != winner['lambda']
                    or config['seleccion_pendiente'][f'lambda_{model}'] != winner['lambda']):
                raise ValueError('Selección incompatible: '+model)
            if not info['multiplicativo_fsa'][model]['listas_validas']:
                raise ValueError('Falta verificación multiplicativa FSA')
        for key, count in (('metricas_aditivos_validacion', 3150), ('recomendaciones_aditivos_validacion', 31500)):
            frame = pd.read_csv(ruta_local(base, routes[key]))
            if len(frame) != count or not frame.fase.eq('validacion').all():
                raise ValueError('Población incorrecta: '+key)
        checks = ['24 combinaciones completas con seis métricas; selección por precisión completa y mejora FSA estricta.',
                  'Margen absoluto/umbral fijados a partir de bases positivas; referencias con hashes vigentes.',
                  'Lambda cero reproduce todas las listas base; lambda uno depende solo de h e índice.',
                  'Min–max y multiplicativo FSA verificados; sin test, WHO en score ni entrenamiento repetido.']
        if queue['etapas']['06']['estado'] != 'completado':
            queue['etapas']['06'] = {'estado': 'completado', 'motivo': 'Criterios de cierre 06 verificados.',
                                      'fecha': now, 'verificaciones': checks,
                                      'evidencia': [routes[k] for k in ('seleccion_lambda_validacion', 'registro_lambda_validacion',
                                                                       'metricas_aditivos_validacion', 'recomendaciones_aditivos_validacion')]
                                      + ['registros/ejecuciones.jsonl', 'config.json', 'README.md']}
        qp.write_text(json.dumps(queue, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        return {'estado': 'verificado', 'comprobaciones': checks}
    except Exception as exc:
        reason = f'Cierre 06 incompleto: {type(exc).__name__}: {exc}'
        queue['bloqueada'] = True
        if queue['primer_bloqueo'] is None:
            queue['primer_bloqueo'] = {'etapa': '06', 'motivo': reason, 'fecha': now}
        queue['etapas']['06'] = {'estado': 'incompleto', 'motivo': reason, 'fecha': now,
                                  'evidencia': [routes['registro_lambda_validacion']]}
        qp.write_text(json.dumps(queue, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        raise
