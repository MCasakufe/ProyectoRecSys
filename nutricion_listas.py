"""Etapa 10: completitud en posiciones emitidas, sin alterar las listas."""
import importlib.metadata
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from funciones_recetas import booleano_estricto, ruta_local, sha256, registrar_ejecucion


OUTPUTS={'resumen':'resultados/nutricion_completa_recomendaciones.csv',
         'detalle':'resultados/nutricion_completa_por_usuario.csv',
         'registro':'registros/nutricion_completa_etapa10.json'}
FSA_COMPLETA='fsa_media_posiciones_nutricion_completa'
WHO_COMPLETA='who_media_posiciones_nutricion_completa'
ETIQUETAS={FSA_COMPLETA:'FSA entre posiciones con nutrición completa',
           WHO_COMPLETA:'WHO entre posiciones con nutrición completa'}
KEYS=['fase','metodo','user_id','user_idx']


def resumir_listas_completas(recomendaciones, recetas, *, k):
    """Unión m:1 por ambos identificadores; media condicional de medias de usuarios."""
    columns=['course_idx','course_id','nutricion_completa_8','fsa','who']
    if (recetas.course_idx.isna().any() or recetas.course_id.isna().any()
            or not recetas.course_idx.is_unique or not recetas.course_id.is_unique):
        raise ValueError('Metadatos receta sin biyección ID/índice única')
    if recetas.nutricion_completa_8.dtype!=bool:
        raise TypeError('La bandera de completitud debe ser bool real, sin interpretar cadenas por truthiness')
    if not np.isfinite(recetas[['fsa','who']].to_numpy()).all():
        raise ValueError('FSA/WHO publicados deben ser finitos; no imputar')
    if recomendaciones.empty or recomendaciones[KEYS+['posicion','course_idx','course_id']].isna().any().any():
        raise ValueError('Listas vacías o identificadores/posiciones ausentes')
    if not pd.api.types.is_integer_dtype(recomendaciones.posicion):
        raise ValueError('Las posiciones deben ser enteros')
    if (recomendaciones.duplicated(KEYS+['posicion']).any()
            or recomendaciones.duplicated(KEYS+['course_idx']).any()):
        raise ValueError('Posiciones o recetas duplicadas dentro de una lista')
    joined=recomendaciones.merge(recetas[columns],on=['course_idx','course_id'],how='left',
                                 validate='many_to_one',indicator=True)
    if len(joined)!=len(recomendaciones) or not joined['_merge'].eq('both').all():
        missing=joined.loc[joined['_merge'].ne('both'),['course_idx','course_id']].head().to_dict('records')
        raise ValueError('Recetas sin metadatos o ID/índice discordantes: '+str(missing))
    sizes=joined.groupby(KEYS).posicion.agg(['size','nunique','min','max'])
    if not (sizes['size'].eq(k)&sizes['nunique'].eq(k)&sizes['min'].eq(1)&sizes['max'].eq(k)).all():
        raise ValueError('Listas no tienen las posiciones esperadas')
    joined['_fsa_completa']=joined.fsa.where(joined.nutricion_completa_8)
    joined['_who_completa']=joined.who.where(joined.nutricion_completa_8)
    detail=joined.groupby(KEYS,sort=False).agg(**{
        'posiciones_emitidas':('posicion','size'),'posiciones_completas':('nutricion_completa_8','sum'),
        'FSA@10':('fsa','mean'),'WHO@10':('who','mean'),
        FSA_COMPLETA:('_fsa_completa','mean'),WHO_COMPLETA:('_who_completa','mean')}).reset_index()
    detail['incluido_media_condicional']=detail.posiciones_completas.gt(0)
    detail['proporcion_posiciones_completas']=detail.posiciones_completas/detail.posiciones_emitidas
    summary=detail.groupby(['fase','metodo'],sort=False).agg(**{
        'usuarios_totales':('user_idx','size'),'usuarios_incluidos':('incluido_media_condicional','sum'),
        'posiciones_emitidas':('posiciones_emitidas','sum'),'posiciones_completas':('posiciones_completas','sum'),
        'FSA@10':('FSA@10','mean'),'WHO@10':('WHO@10','mean'),
        FSA_COMPLETA:(FSA_COMPLETA,'mean'),WHO_COMPLETA:(WHO_COMPLETA,'mean')}).reset_index()
    summary['usuarios_sin_observaciones']=summary.usuarios_totales-summary.usuarios_incluidos
    summary['proporcion_posiciones_completas']=summary.posiciones_completas/summary.posiciones_emitidas
    summary['recetas_catalogo_total']=len(recetas)
    summary['recetas_catalogo_completas']=int(recetas.nutricion_completa_8.sum())
    summary['proporcion_catalogo_completo_8']=recetas.nutricion_completa_8.mean()
    return summary,detail


def _fuentes(base,config):
    frozen=ruta_local(base,config['rutas']['config_congelada'])
    pre=json.loads(ruta_local(base,config['rutas']['registro_congelamiento']).read_text(encoding='utf-8'))
    run=json.loads(ruta_local(base,config['rutas']['registro_test']).read_text(encoding='utf-8'))
    if sha256(frozen)!=pre['sha256_config_congelada'] or json.loads(frozen.read_text(encoding='utf-8'))!=config:
        raise ValueError('Se requiere la copia congelada intacta')
    if run['estado']!='completa' or run['fallos']:
        raise ValueError('Evaluación test sin cierre')
    needed={config['rutas']['recetas']:pre['sha256_entradas'][config['rutas']['recetas']],
            config['rutas']['catalogo']:pre['sha256_entradas'][config['rutas']['catalogo']],
            config['rutas']['usuarios']:pre['sha256_entradas'][config['rutas']['usuarios']]}
    for key in ('recomendaciones_test','metricas_test','comparacion_test'):
        needed[config['rutas'][key]]=run['sha256_artefactos'][config['rutas'][key]]
    for p,h in needed.items():
        if sha256(ruta_local(base,p))!=h: raise ValueError('Fuente incompatible: '+p)
    return pre,run,needed


def _cotejar_totales(base,config,summary,detail):
    old=pd.read_csv(ruta_local(base,config['rutas']['metricas_test']),float_precision='round_trip')
    paired=detail.merge(old[KEYS+['FSA@10','WHO@10']],on=KEYS,how='outer',suffixes=('_nuevo','_08'),
                         validate='one_to_one',indicator=True)
    if not paired['_merge'].eq('both').all(): raise ValueError('Población distinta de 08')
    for metric in ('FSA@10','WHO@10'):
        np.testing.assert_allclose(paired[metric+'_nuevo'],paired[metric+'_08'],rtol=0,atol=1e-14)
    old=pd.read_csv(ruta_local(base,config['rutas']['comparacion_test']),float_precision='round_trip')
    paired=summary.merge(old[['fase','metodo','FSA@10','WHO@10']],on=['fase','metodo'],how='outer',
                         suffixes=('_nuevo','_08'),validate='one_to_one',indicator=True)
    if not paired['_merge'].eq('both').all(): raise ValueError('Métodos distintos de 08')
    for metric in ('FSA@10','WHO@10'):
        np.testing.assert_allclose(paired[metric+'_nuevo'],paired[metric+'_08'],rtol=0,atol=1e-14)


def analizar_nutricion_completa(base,congelada):
    from comprobaciones_nutricion_completa import comprobar_nutricion_completa

    base=Path(base).resolve()
    q=json.loads((base/'registros/estado_cola_05_12.json').read_text(encoding='utf-8'))
    if (q['bloqueada'] or q['etapas']['10']['estado']!='en_curso'
            or any(q['etapas'][f'{n:02}']['estado']!='completado' for n in range(1,10))):
        raise RuntimeError('Control de cola no autoriza 10')
    paths={k:ruta_local(base,p) for k,p in OUTPUTS.items()}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError('Existen salidas de 10; verificar/reutilizar sin sobrescribir')
    pre,run,source_hashes=_fuentes(base,congelada)
    checks=comprobar_nutricion_completa()
    started=time.perf_counter()
    flags=['nutricion_completa_8']+[x+'_utilizable' for x in congelada['nutricion']['atributos']]
    columns=['course_idx','course_id','fsa','who',*flags]
    recipes=pd.read_csv(ruta_local(base,congelada['rutas']['recetas']),usecols=columns,float_precision='round_trip',
                        dtype={flag:'string' for flag in flags})
    for flag in flags: recipes[flag]=booleano_estricto(recipes[flag],nombre=flag)
    if not recipes.nutricion_completa_8.eq(recipes[flags[1:]].all(axis=1)).all():
        raise ValueError('Bandera completa incoherente con las ocho banderas utilizables')
    if (not recipes.fsa.between(4,12).all() or not recipes.who.between(0,7).all()
            or len(recipes)!=7280 or recipes.nutricion_completa_8.sum()!=3434):
        raise ValueError('Metadatos/completitud distintos de las entradas verificadas')
    mapping=pd.read_csv(ruta_local(base,congelada['rutas']['catalogo']),sep='\t',header=None,names=['course_id','course_idx'])
    identity=recipes[['course_id','course_idx']].merge(mapping,on=['course_id','course_idx'],how='outer',validate='one_to_one',indicator=True)
    if len(identity)!=7280 or not identity['_merge'].eq('both').all():
        raise ValueError('Mapa de recetas y metadatos discordantes')
    recs=pd.read_csv(ruta_local(base,congelada['rutas']['recomendaciones_test']))
    if len(recs)!=157500 or set(recs.metodo)!=set(congelada['metodos']) or not recs.fase.eq('test').all():
        raise ValueError('Recomendaciones test incompletas')
    users=pd.read_csv(ruta_local(base,congelada['rutas']['usuarios']),sep='\t',header=None,names=['user_id','user_idx']).set_index('user_idx')
    np.testing.assert_array_equal(recs.user_id.to_numpy(),users.loc[recs.user_idx,'user_id'].to_numpy())
    summary,detail=resumir_listas_completas(recs,recipes,k=10)
    order={m:i for i,m in enumerate(congelada['metodos'])}
    summary=summary.assign(_orden=summary.metodo.map(order)).sort_values('_orden').drop(columns='_orden').reset_index(drop=True)
    detail=detail.assign(_orden=detail.metodo.map(order)).sort_values(['_orden','user_idx']).drop(columns='_orden').reset_index(drop=True)
    summary.insert(2,'etiqueta',summary.metodo.map(congelada['metodos']))
    if len(summary)!=10 or len(detail)!=15750 or not summary.usuarios_totales.eq(1575).all():
        raise ValueError('Población de completitud incorrecta')
    _cotejar_totales(base,congelada,summary,detail)
    associations=[]
    indexed=summary.set_index('metodo')
    for pair in congelada['estadistica']['familia_prevista_etapa08']:
        variant,reference=pair['variante'],pair['base']
        dfsa=float(indexed.loc[variant,'FSA@10']-indexed.loc[reference,'FSA@10'])
        dexposure=float(indexed.loc[variant,'proporcion_posiciones_completas']-indexed.loc[reference,'proporcion_posiciones_completas'])
        associations.append({'variante':variant,'base':reference,'delta_FSA_todas_posiciones':dfsa,
                              'delta_proporcion_exposicion_completa':dexposure,'delta_puntos_porcentuales_exposicion':100*dexposure,
                              'reduccion_FSA_coincide_menor_exposicion_completa':dfsa<0 and dexposure<0,
                              'tipo':'asociación descriptiva; sin diferencia condicional ni contraste estadístico'})
    for p in paths.values(): p.parent.mkdir(parents=True,exist_ok=True)
    summary.to_csv(paths['resumen'],index=False,lineterminator='\n')
    detail.to_csv(paths['detalle'],index=False,lineterminator='\n')
    inference=json.loads((base/'registros/inferencia_etapa09.json').read_text(encoding='utf-8'))
    protected={**run['sha256_artefactos'],**inference['sha256_artefactos']}
    for p,h in {**source_hashes,**protected}.items():
        if sha256(ruta_local(base,p))!=h: raise ValueError('Una fuente/salida previa fue alterada: '+p)
    info={'etapa':'10_nutricion_completa_listas','estado':'completa','fase':'test',
          'fecha':datetime.now(ZoneInfo('America/Santiago')).isoformat(),'sha256_config_congelada':pre['sha256_config_congelada'],
          'sha256_fuentes':source_hashes,'sha256_salidas_08_09_protegidas':protected,
          'sha256_artefactos':{OUTPUTS[k]:sha256(paths[k]) for k in ('resumen','detalle')},
          'sha256_codigo':{p:sha256(base/p) for p in ('nutricion_listas.py','comprobaciones_nutricion_completa.py','midterm_recetas_response_2.ipynb')},
          'versiones':{n:importlib.metadata.version(n) for n in ('numpy','pandas')},
          'catalogo':{'recetas_totales':len(recipes),'recetas_completas':int(recipes.nutricion_completa_8.sum()),
                       'proporcion_recetas_completas':float(recipes.nutricion_completa_8.mean())},
          'filas':{'recomendaciones_leidas':len(recs),'resumen_metodos':len(summary),'detalle_usuario_metodo':len(detail)},
          'etiquetas_visibles':ETIQUETAS,'pruebas_pequenas':checks,'asociaciones_descriptivas':associations,
          'media_condicional':'Media entre usuarios con al menos una posición completa; cada usuario pesa uno, no cada posición.',
          'sin_observaciones':'NaN/ausente; nunca cero','listas_originales_alteradas':False,
          'catalogo_restringido':False,'entrenamientos_ejecutados':False,'contrastes_estadisticos_nuevos':False,
          'diferencias_condicionales_calculadas':False,'segundos_total':time.perf_counter()-started,'fallos':[]}
    paths['registro'].write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    registrar_ejecucion(base,congelada,etapa='10_nutricion_completa_listas',fase='test',hashes=pre['sha256_entradas'],
                       decisiones=['Unión m:1 por course_idx/course_id, bandera bool estricta coherente con ocho nutrientes; listas originales intactas.',
                                   'Medias condicionales por usuario y luego media de usuarios con observaciones; NaN si no hay posiciones completas.',
                                   'Distinguir completitud del catálogo de exposición completa; asociación descriptiva sin causalidad, filtro ni contraste nuevo.'],
                       comprobaciones=info)
    return summary,detail,info


def verificar_cierre_nutricion(base,congelada):
    base=Path(base).resolve(); qp=base/'registros/estado_cola_05_12.json'
    queue=json.loads(qp.read_text(encoding='utf-8'))
    if queue['bloqueada']:
        raise RuntimeError('Cola bloqueada; requiere reparación y reanudación explícitas')
    now=datetime.now(ZoneInfo('America/Santiago')).isoformat()
    try:
        _fuentes(base,congelada)
        info=json.loads(ruta_local(base,OUTPUTS['registro']).read_text(encoding='utf-8'))
        if (info['estado']!='completa' or info['fallos'] or info['pruebas_pequenas']['estado']!='verificado'
                or info['listas_originales_alteradas'] or info['catalogo_restringido']
                or info['entrenamientos_ejecutados'] or info['contrastes_estadisticos_nuevos']):
            raise ValueError('Registro de completitud sin cierre válido')
        for group in ('sha256_fuentes','sha256_artefactos','sha256_salidas_08_09_protegidas'):
            for p,h in info[group].items():
                if sha256(ruta_local(base,p))!=h: raise ValueError('Hash incompatible: '+p)
        summary=pd.read_csv(ruta_local(base,OUTPUTS['resumen']),float_precision='round_trip')
        detail=pd.read_csv(ruta_local(base,OUTPUTS['detalle']),float_precision='round_trip')
        detail['incluido_media_condicional']=booleano_estricto(detail.incluido_media_condicional,nombre='incluido_media_condicional')
        if (len(summary)!=10 or len(detail)!=15750 or set(summary.metodo)!=set(congelada['metodos'])
                or detail.duplicated(KEYS).any() or not summary.fase.eq('test').all() or not detail.fase.eq('test').all()):
            raise ValueError('Detalle/resumen incompletos')
        if (not summary.usuarios_totales.eq(1575).all() or not detail.posiciones_emitidas.eq(10).all()
                or not summary.posiciones_emitidas.eq(summary.usuarios_totales*10).all()
                or not (summary.usuarios_incluidos+summary.usuarios_sin_observaciones).eq(summary.usuarios_totales).all()):
            raise ValueError('Denominadores de usuarios/posiciones incorrectos')
        for frame in (summary,detail):
            if (not frame.posiciones_completas.between(0,frame.posiciones_emitidas).all()
                    or not frame.proporcion_posiciones_completas.between(0,1).all()):
                raise ValueError('Exposición completa fuera de rango')
            np.testing.assert_array_equal(frame.proporcion_posiciones_completas.to_numpy(),(frame.posiciones_completas/frame.posiciones_emitidas).to_numpy())
        zero=detail.posiciones_completas.eq(0)
        if not detail.incluido_media_condicional.eq(~zero).all():
            raise ValueError('Indicador de inclusión incorrecto')
        for metric in (FSA_COMPLETA,WHO_COMPLETA):
            if not detail[metric].isna().eq(zero).all() or not np.isfinite(detail.loc[~zero,metric]).all():
                raise ValueError('Ausente condicional imputado o valor no finito')
        for row in summary.to_dict('records'):
            block=detail.loc[detail.metodo.eq(row['metodo'])]
            included=block.loc[block.incluido_media_condicional]
            if len(block)!=1575 or len(included)!=row['usuarios_incluidos'] or block.posiciones_completas.sum()!=row['posiciones_completas']:
                raise ValueError('Suma de denominadores inconsistente')
            for metric in (FSA_COMPLETA,WHO_COMPLETA):
                if len(included)==0:
                    if not pd.isna(row[metric]): raise ValueError('Media vacía imputada')
                else: np.testing.assert_allclose(row[metric],included[metric].mean(),rtol=0,atol=1e-14)
        if (not summary.recetas_catalogo_total.eq(7280).all() or not summary.recetas_catalogo_completas.eq(3434).all()
                or not summary.proporcion_catalogo_completo_8.eq(3434/7280).all()):
            raise ValueError('Completitud del catálogo incorrecta')
        _cotejar_totales(base,congelada,summary,detail)
        checks=['10 métodos y 15750 pares usuario/método conservados; listas originales intactas.',
                'FSA@10/WHO@10 totales coinciden por usuario y método con 08.',
                'Incluidos + sin observaciones = población; denominadores de posiciones y proporciones válidos.',
                'Medias condicionales promedian usuarios incluidos; NaN exacto cuando no hay posiciones completas.',
                'Completitud de catálogo 3434/7280 separada de exposición; sin restricción, entrenamiento ni nuevos contrastes.']
        if queue['etapas']['10']['estado']!='completado':
            queue['etapas']['10']={'estado':'completado','motivo':'Criterios de cierre de completitud en listas verificados.',
                                   'fecha':now,'verificaciones':checks,
                                   'evidencia':[OUTPUTS[k] for k in ('resumen','detalle','registro')]
                                   +['registros/ejecuciones.jsonl','README.md']}
        qp.write_text(json.dumps(queue,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return {'estado':'verificado','comprobaciones':checks}
    except Exception as exc:
        reason=f'Cierre 10 incompleto: {type(exc).__name__}: {exc}'
        queue['bloqueada']=True
        if queue['primer_bloqueo'] is None: queue['primer_bloqueo']={'etapa':'10','motivo':reason,'fecha':now}
        queue['etapas']['10']={'estado':'incompleto','motivo':reason,'fecha':now,'evidencia':[OUTPUTS['registro']]}
        qp.write_text(json.dumps(queue,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        raise
