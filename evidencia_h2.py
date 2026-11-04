"""Etapa 11: descripción del dataset y cuatro figuras de las tablas verificadas."""
import importlib.metadata
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from funciones_recetas import booleano_estricto, registrar_ejecucion, ruta_local, sha256
from inferencia_test import wilcoxon_diferencias


TABLAS = ('resultados/motivacion_nutricional.csv',
          'resultados/motivacion_nutricional_por_usuario.csv',
          'resultados/cola_larga_recetas.csv')
FIGURAS = ('resultados/figuras/cola_larga.png',
           'resultados/figuras/seleccion_lambda_validacion.png',
           'resultados/figuras/seleccion_beta_validacion.png',
           'resultados/figuras/compromiso_test.png')
REGISTRO = 'registros/evidencia_etapa11.json'
METRICAS = ('nDCG@10', 'FSA@10', 'WHO@10')
OPCIONES_MOTIVACION = dict(zero_method='wilcox', correction=False,
                          method='asymptotic', nan_policy='raise')
ESTILO = {'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
          'legend.fontsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
          'axes.spines.top': False, 'axes.spines.right': False,
          'savefig.dpi': 300, 'figure.facecolor': 'white'}


def motivacion_nutricional(interacciones, recetas):
    """Tres estimandos distintos; contrastes de medias de usuario menos catálogo."""
    if (not recetas.course_idx.is_unique or not recetas.course_id.is_unique
            or recetas[['course_idx', 'course_id', 'fsa', 'who']].isna().any().any()
            or not np.isfinite(recetas[['fsa', 'who']]).all().all()):
        raise ValueError('Metadatos nutricionales sin identidad única o puntajes finitos')
    if interacciones.duplicated(['user_idx', 'course_idx']).any():
        raise ValueError('Interacciones repetidas')
    identities = interacciones[['user_id', 'user_idx']].drop_duplicates()
    if not identities.user_id.is_unique or not identities.user_idx.is_unique:
        raise ValueError('La identidad del usuario no es biunívoca')
    joined = interacciones.merge(recetas[['course_idx', 'course_id', 'fsa', 'who']],
                                on=['course_idx', 'course_id'], how='left',
                                validate='many_to_one', indicator=True)
    if len(joined) != len(interacciones) or not joined['_merge'].eq('both').all():
        raise ValueError('Recetas sin metadatos o ID/índice discordantes')
    detail = joined.groupby(['user_id', 'user_idx']).agg(
        n_interacciones=('course_idx', 'size'),
        fsa_media_interacciones=('fsa', 'mean'), who_media_interacciones=('who', 'mean')
    ).reset_index().sort_values('user_idx').reset_index(drop=True)
    rows = []
    for metric, alternative in (('fsa', 'greater'), ('who', 'less')):
        reference = float(recetas[metric].mean())
        values = detail[metric + '_media_interacciones']
        differences = values.to_numpy() - reference
        detail['delta_' + metric + '_usuario_catalogo'] = differences
        test = wilcoxon_diferencias(differences, dict(OPCIONES_MOTIVACION, alternative=alternative))
        if not test['rutina_ejecutada']:
            test['metodo_efectivo'] = 'convencion_sin_diferencias_motivacion_11'
        direction = differences > 0 if alternative == 'greater' else differences < 0
        rows.append(dict(fase='dataset_completo_descriptivo', metrica=metric.upper(),
                         n_usuarios=len(detail), n_interacciones=len(joined), n_recetas=len(recetas),
                         media_uniforme_catalogo=reference,
                         media_ponderada_interaccion=float(joined[metric].mean()),
                         media_entre_medias_usuarios=float(values.mean()),
                         diferencia_media_usuario_catalogo=float(differences.mean()),
                         diferencia_mediana_usuario_catalogo=float(np.median(differences)),
                         n_usuarios_direccion=int(direction.sum()),
                         porcentaje_usuarios_direccion=100 * float(direction.mean()),
                         direccion='FSA mayor' if alternative == 'greater' else 'WHO menor',
                         familia='motivacion_separada_de_Holm_test', correccion_multiple='ninguna',
                         **test))
    counts = joined.groupby('course_idx').size()
    frequencies = recetas[['course_idx', 'course_id']].copy()
    frequencies['n_interacciones'] = frequencies.course_idx.map(counts).fillna(0).astype('int64')
    frequencies = frequencies.sort_values(['n_interacciones', 'course_idx'], ascending=[False, True]).reset_index(drop=True)
    frequencies['orden_popularidad'] = np.arange(1, len(frequencies) + 1)
    frequencies['interacciones_acumuladas'] = frequencies.n_interacciones.cumsum()
    frequencies['proporcion_recetas_acumulada'] = frequencies.orden_popularidad / len(frequencies)
    frequencies['proporcion_interacciones_acumulada'] = frequencies.interacciones_acumuladas / len(joined)
    return pd.DataFrame(rows), detail, frequencies


def comprobar_motivacion():
    recipes = pd.DataFrame({'course_idx':range(4), 'course_id':range(100,104),
                            'fsa':[4.,6.,8.,10.], 'who':[7.,5.,3.,1.]})
    interactions = pd.DataFrame({'user_id':[11,11,12], 'user_idx':[0,0,1],
                                 'course_idx':[2,3,3], 'course_id':[102,103,103]})
    summary, detail, frequencies = motivacion_nutricional(interactions, recipes)
    fsa, who = summary.iloc[0], summary.iloc[1]
    np.testing.assert_allclose([fsa.media_uniforme_catalogo, fsa.media_ponderada_interaccion,
                               fsa.media_entre_medias_usuarios], [7.,28/3,9.5])
    np.testing.assert_allclose([who.media_uniforme_catalogo, who.media_ponderada_interaccion,
                               who.media_entre_medias_usuarios], [4.,5/3,1.5])
    np.testing.assert_array_equal(detail.delta_fsa_usuario_catalogo, [2.,3.])
    assert fsa.estadistico == 3 and who.estadistico == 0
    assert fsa.porcentaje_usuarios_direccion == who.porcentaje_usuarios_direccion == 100
    assert frequencies.course_idx.tolist() == [3,2,0,1] and frequencies.n_interacciones.sum() == 3
    zero = wilcoxon_diferencias(np.zeros(3), dict(OPCIONES_MOTIVACION, alternative='greater'))
    assert zero['p_crudo'] == 1 and not zero['rutina_ejecutada']
    permuted = motivacion_nutricional(interactions.iloc[::-1], recipes.iloc[::-1])
    for original, shuffled in zip((summary, detail, frequencies), permuted):
        pd.testing.assert_frame_equal(original, shuffled)
    return ['Tres promedios distintos comprobados a mano, sin ponderar usuarios por historial.',
            'Delta usuario-catálogo y direcciones unilaterales: rangos W_FSA=3 y W_WHO=0.',
            'Vector todo cero: p=1 sin invocar rutina; población y ceros conservados.',
            'Frecuencias incluyen ceros y desempatan por índice; permutaciones conservan resultados.']


def _fuentes(base, congelada):
    pre = json.loads((base/'registros/congelamiento_etapa08.json').read_text(encoding='utf-8'))
    hashes = dict(pre['sha256_entradas'], **pre['sha256_particiones'])
    for record in ('lambda_validacion.json', 'beta_validacion.json', 'evaluacion_test.json',
                   'inferencia_etapa09.json', 'nutricion_completa_etapa10.json'):
        report = json.loads((base/'registros'/record).read_text(encoding='utf-8'))
        if report['estado'] != 'completa' or report.get('fallos', []):
            raise ValueError('Cierre previo inválido: ' + record)
        hashes.update(report['sha256_artefactos'])
    hashes['resultados/config_congelada.json'] = pre['sha256_config_congelada']
    hashes['config.json'] = sha256(base/'config.json')
    if json.loads((base/'resultados/config_congelada.json').read_text(encoding='utf-8')) != congelada:
        raise ValueError('Se requiere configuración congelada')
    for path, digest in hashes.items():
        if sha256(ruta_local(base, path)) != digest:
            raise ValueError('Fuente/artefacto previo incompatible: ' + path)
    tables = [pd.read_csv(base/p, float_precision='round_trip') for p in
              ('resultados/seleccion_lambda_validacion.csv', 'resultados/seleccion_beta_validacion.csv',
               'resultados/comparacion_test.csv')]
    lam, beta, test = tables
    chosen = congelada['seleccion_pendiente']
    for model in ('als', 'bpr'):
        subset = lam[lam.modelo.eq(model)].sort_values('lambda')
        np.testing.assert_array_equal(subset['lambda'], congelada['reordenamientos']['grilla_lambda'])
        selected = booleano_estricto(subset.seleccionada, nombre='seleccionada')
        assert selected.sum() == 1 and subset.loc[selected, 'lambda'].item() == chosen['lambda_'+model]
        np.testing.assert_array_equal(subset.umbral_ndcg,
                                     np.full(len(subset), .95 * chosen['ndcg_base_validacion_'+model]))
    np.testing.assert_array_equal(beta.sort_values('beta').beta, congelada['hbpr']['grilla_beta'])
    selected = booleano_estricto(beta.seleccionada, nombre='seleccionada')
    assert selected.sum() == 1 and beta.loc[selected, 'beta'].item() == chosen['beta_hbpr']
    np.testing.assert_array_equal(beta.umbral_ndcg, np.full(len(beta), .95 * chosen['ndcg_base_validacion_bpr']))
    assert len(test) == 10 and test.metodo.is_unique and set(test.metodo) == set(congelada['metodos'])
    assert lam.fase.eq('validacion').all() and beta.fase.eq('validacion').all() and test.fase.eq('test').all()
    for table in tables:
        assert np.isfinite(table[list(METRICAS)].to_numpy()).all()
        assert table.n_usuarios.eq(1575).all() and table.n_recomendaciones.eq(15750).all()
    for method, parameter in (('als_aditivo','lambda_als'), ('bpr_aditivo','lambda_bpr'), ('hbpr','beta_hbpr')):
        assert test.loc[test.metodo.eq(method), 'parametro_valor'].item() == chosen[parameter]
    return hashes, tables


def _terminar(fig, path):
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)


def figuras_desde_tablas(base, congelada, frequencies, lam, beta, test):
    """Sin entrenamiento, interpolación de grillas ni curvas nuevas sobre test."""
    dest = base/'resultados/figuras'; dest.mkdir(parents=True, exist_ok=True)
    n_recipes, n_interactions = len(frequencies), int(frequencies.n_interacciones.sum())
    motivation = pd.read_csv(base/TABLAS[0], float_precision='round_trip')
    n_users_full = int(motivation.n_usuarios.iloc[0])
    validation_note = (f'{int(lam.n_usuarios.iloc[0]):,} usuarios · '
                       f'{int(lam.n_objetivos_total.iloc[0]):,} objetivos · k={int(lam.k.iloc[0])}')
    beta_note = (f'{int(beta.n_usuarios.iloc[0]):,} usuarios · '
                 f'{int(beta.n_objetivos_total.iloc[0]):,} objetivos · k={int(beta.k.iloc[0])}')
    n_top = int(.1*n_recipes)
    top = frequencies.iloc[n_top-1]
    with plt.rc_context(ESTILO):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
        fig.subplots_adjust(bottom=.30, top=.78, wspace=.3)
        axes[0].plot(frequencies.orden_popularidad, frequencies.n_interacciones, color='#2166ac', lw=1.7)
        axes[0].axvline(n_top, color='#b35806', ls='--', lw=1)
        axes[0].set(xlabel='Receta ordenada por frecuencia descendente', ylabel='Número de interacciones', title='Frecuencia por receta')
        axes[1].plot(100*frequencies.proporcion_recetas_acumulada,
                     100*frequencies.proporcion_interacciones_acumulada, color='#2166ac', lw=1.8)
        share = 100*float(top.proporcion_interacciones_acumulada)
        axes[1].scatter([10], [share], color='#b35806', zorder=3)
        axes[1].axvline(10, color='#b35806', ls='--', lw=1)
        axes[1].annotate(f'10% del catálogo → {share:.2f}%\nde las interacciones',
                         xy=(10, share), xytext=(33, 25), fontsize=10,
                         arrowprops=dict(arrowstyle='-', color='#666666'))
        axes[1].set(xlim=(0,100), ylim=(0,101), xlabel='Recetas acumuladas (%)', ylabel='Interacciones acumuladas (%)', title='Concentración acumulada')
        for ax in axes: ax.grid(alpha=.2)
        fig.suptitle('Popularidad · dataset completo, descripción', y=.96, fontsize=14)
        fig.text(.5,.87,f'{n_recipes:,} recetas · {n_interactions:,} interacciones observadas · {n_users_full:,} usuarios',ha='center')
        fig.text(.5,.07,f'Las {n_top} recetas del 10% más popular reúnen {int(top.interacciones_acumuladas):,}/{n_interactions:,} interacciones.\nHistorial completo para descripción; estas frecuencias no son scores predictivos.',ha='center',fontsize=9)
        _terminar(fig, dest/'cola_larga.png')

        chosen = congelada['seleccion_pendiente']
        fig, axes = plt.subplots(2,3,figsize=(11,6.5))
        fig.subplots_adjust(bottom=.19, top=.80, wspace=.3, hspace=.65)
        for row, model in enumerate(('als','bpr')):
            sub = lam[lam.modelo.eq(model)].sort_values('lambda')
            value = chosen['lambda_'+model]
            selected = sub.loc[sub['lambda'].eq(value)].iloc[0]
            for col, metric in enumerate(METRICAS):
                ax = axes[row,col]
                ax.plot(sub['lambda'], sub[metric], 'o-', color='#2166ac', ms=3.5, lw=1.4)
                ax.axvline(value, color='#b35806', ls='--', lw=1.1)
                ax.scatter([value],[selected[metric]],color='#b35806',s=50,zorder=4)
                ax.set(title=f'{model.upper()} · {metric}',xlabel='λ',ylabel=metric,xticks=[0,.2,.4,.6,.8,1])
                ax.grid(alpha=.2)
                if col==0:
                    threshold = float(sub.umbral_ndcg.iloc[0])
                    ax.axhline(threshold,color='#238b45',ls=':',lw=1.5)
        fig.suptitle('Validación · reordenamiento aditivo sobre ALS y BPR',y=.97,fontsize=14)
        fig.text(.5,.91,'Grillas completas · '+validation_note,ha='center')
        values=[]
        for model in ('als','bpr'):
            threshold=float(lam.loc[lam.modelo.eq(model),'umbral_ndcg'].iloc[0])
            values.append(f'{model.upper()}: λ={chosen["lambda_"+model]:g} · umbral 95%={threshold:.6f}')
        fig.text(.5,.86,'     |     '.join(values),ha='center',fontsize=10)
        fig.legend(handles=[Line2D([],[],color='#2166ac',marker='o',label='Grilla de validación'),
                            Line2D([],[],color='#b35806',ls='--',label='λ elegido'),
                            Line2D([],[],color='#238b45',ls=':',label='95% del nDCG base')],
                   loc='lower center',bbox_to_anchor=(.5,.075),ncol=3,frameon=False,fontsize=9)
        fig.text(.5,.025,'El umbral de validación no establece no inferioridad en test.\nFSA menor / WHO mayor es mejor; nDCG mayor es mejor.',ha='center',fontsize=9)
        _terminar(fig, dest/'seleccion_lambda_validacion.png')

        beta = beta.sort_values('beta'); x = np.arange(len(beta))
        selected_position = int(np.flatnonzero(beta.beta.to_numpy()==chosen['beta_hbpr'])[0])
        fig, axes = plt.subplots(1,3,figsize=(11,4.2))
        fig.subplots_adjust(bottom=.25,top=.76,wspace=.3)
        for col, metric in enumerate(METRICAS):
            ax=axes[col]
            ax.plot(x,beta[metric],'o-',color='#2166ac',ms=4,lw=1.4)
            ax.axvline(selected_position,color='#b35806',ls='--',lw=1)
            ax.scatter([selected_position],[beta.iloc[selected_position][metric]],s=50,color='#b35806',zorder=4)
            reference = float(beta.iloc[0][metric])
            ax.axhline(reference,color='#666666',ls='--',lw=1,label=f'BPR = {reference:.6f}')
            if col==0:
                threshold=float(beta.umbral_ndcg.iloc[0])
                ax.axhline(threshold,color='#238b45',ls=':',lw=1.5,label=f'95% BPR = {threshold:.6f}')
            ax.set(xlabel='β (grilla; separación uniforme)',ylabel=metric,
                   title=metric+(' (menor es mejor)' if metric=='FSA@10' else ' (mayor es mejor)'),
                   xticks=x,xticklabels=[f'{v:g}' for v in beta.beta])
            ax.grid(alpha=.2); ax.legend(loc='best',fontsize=8)
        fig.suptitle('Validación · H-BPR con hiperparámetros base fijados',y=.96,fontsize=14)
        fig.text(.5,.86,f'β elegido = {chosen["beta_hbpr"]:g} (naranja) · BPR de referencia · '+beta_note,ha='center')
        fig.text(.5,.065,'Cada punto corresponde a una β de la grilla de validación; β=0 reutiliza BPR.\nFSA menor / WHO mayor es mejor. No es una curva de test.',ha='center',fontsize=9)
        _terminar(fig, dest/'seleccion_beta_validacion.png')

        test=test.set_index('metodo').loc[list(congelada['metodos'])].reset_index()
        fig, axes = plt.subplots(1,2,figsize=(10.8,6.1))
        fig.subplots_adjust(bottom=.38,top=.82,wspace=.27)
        handles=[]
        offsets_fsa={2:(7,15),5:(7,-13),6:(5,-12),7:(9,-17),8:(-17,10)}
        offsets_who={2:(12,9),5:(12,-14),6:(5,6),7:(18,11),8:(-18,10)}
        for number, row in enumerate(test.to_dict('records'),1):
            color=plt.get_cmap('tab10')(number-1); marker='o' if number<=5 else 's'
            label=f'{number}. {row["etiqueta"]}'
            if pd.notna(row['parametro_nombre']): label+=f' ({row["parametro_nombre"]}={row["parametro_valor"]:g})'
            handles.append(Line2D([],[],marker=marker,color=color,ls='',markersize=6,label=label))
            for ax,metric in zip(axes,('FSA@10','WHO@10')):
                ax.scatter([row['nDCG@10']],[row[metric]],color=color,marker=marker,s=55,zorder=3)
                offsets=offsets_fsa if metric=='FSA@10' else offsets_who
                ax.annotate(str(number),(row['nDCG@10'],row[metric]),xytext=offsets.get(number,(5,5)),
                            textcoords='offset points',fontsize=9,
                            bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=.1),
                            arrowprops=dict(arrowstyle='-',color='#777777',lw=.6) if number in (2,5,7,8) else None)
        for ax,metric in zip(axes,('FSA@10','WHO@10')):
            ax.set(xlabel='nDCG@10 (mayor es mejor)',ylabel=metric+(' (menor es mejor)' if metric=='FSA@10' else ' (mayor es mejor)'))
            ax.margins(x=.12,y=.14); ax.grid(alpha=.2)
        fig.suptitle('Test · diez configuraciones congeladas',y=.96,fontsize=14)
        fig.text(.5,.88,f'{int(test.n_usuarios.iloc[0]):,} usuarios · {int(test.n_objetivos_total.iloc[0]):,} objetivos · '
                 f'{int(test.n_recomendaciones.iloc[0]):,} posiciones por método · k={int(test.k.iloc[0])}',ha='center')
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=2,frameon=False,fontsize=9)
        fig.text(.5,.025,'Puntos sin conectar; no hay barrido ni selección por test. La inferencia corresponde a 09.',ha='center',fontsize=9)
        _terminar(fig, dest/'compromiso_test.png')
    return {'recetas_top_10_por_ciento':n_top,'interacciones_top_10_por_ciento':int(top.interacciones_acumuladas),
            'proporcion_interacciones_top_10_por_ciento':float(top.proporcion_interacciones_acumulada)}


def producir_evidencia_h2(base, congelada):
    base=Path(base).resolve()
    queue=json.loads((base/'registros/estado_cola_05_12.json').read_text(encoding='utf-8'))
    if (queue['bloqueada'] or queue['etapas']['11']['estado']!='en_curso'
            or any(queue['etapas'][f'{i:02}']['estado']!='completado' for i in range(1,11))):
        raise RuntimeError('Control de cola no autoriza 11')
    if any((base/p).exists() for p in (*TABLAS,*FIGURAS,REGISTRO)):
        raise FileExistsError('Existen salidas de 11: verificar/reutilizar sin sobrescribir')
    hashes, (lam,beta,test) = _fuentes(base, congelada)
    checks=comprobar_motivacion(); started=time.perf_counter()
    interactions=pd.read_csv(base/'datos/interacciones_analisis.csv')
    recipes=pd.read_csv(base/'datos/recetas_analisis.csv',float_precision='round_trip')
    assert len(interactions)==151148 and len(recipes)==7280 and interactions.user_idx.nunique()==1575
    for field in ('course','user'):
        mapping=pd.read_csv(base/f'datos/origen/{field}2index.txt',sep='\t',header=None,names=[field+'_id',field+'_idx'])
        source=recipes if field=='course' else interactions[[field+'_id',field+'_idx']].drop_duplicates()
        match=source[[field+'_id',field+'_idx']].merge(mapping,how='outer',on=[field+'_id',field+'_idx'],validate='one_to_one',indicator=True)
        assert match['_merge'].eq('both').all()
    summary,detail,frequencies=motivacion_nutricional(interactions,recipes)
    for table,path in zip((summary,detail,frequencies),TABLAS):
        table.to_csv(base/path,index=False,lineterminator='\n')
    # Las figuras consumen los CSV persistidos, incluidas frecuencias sin redondeo.
    concentration=figuras_desde_tablas(base,congelada,pd.read_csv(base/TABLAS[2],float_precision='round_trip'),lam,beta,test)
    for path,digest in hashes.items():
        if sha256(ruta_local(base,path))!=digest: raise ValueError('Artefacto previo alterado: '+path)
    info={'etapa':'11_evidencia_descriptiva','estado':'completa_pendiente_inspeccion_visual','fecha':datetime.now(ZoneInfo('America/Santiago')).isoformat(),
          'sha256_fuentes_y_salidas_previas':hashes,'sha256_artefactos':{p:sha256(base/p) for p in (*TABLAS,*FIGURAS)},
          'sha256_codigo':{p:sha256(base/p) for p in ('evidencia_h2.py','inferencia_test.py','midterm_recetas_response_2.ipynb')},
          'versiones':{n:importlib.metadata.version(n) for n in ('numpy','pandas','scipy','matplotlib')},
          'filas':dict(zip(TABLAS,[len(summary),len(detail),len(frequencies)])),
          'motivacion':{'opciones_operativas_11':OPCIONES_MOTIVACION,'alternativas':{'FSA':'greater','WHO':'less'},
                        'diferencia':'media de interacciones del usuario - media uniforme del catálogo',
                        'familia':'dos contrastes motivacionales separados de Holm test; p crudos, sin corrección adicional',
                        'uso':'dataset completo descriptivo; no feature, causalidad ni consumo confirmado'},
          'concentracion':concentration,'pruebas_pequenas':checks,'resolucion_dpi':300,
          'parametros_marcados':{k:congelada['seleccion_pendiente'][k] for k in ('lambda_als','lambda_bpr','beta_hbpr')},
          'inspeccion_visual':{'estado':'pendiente','figuras':[]},'entrenamientos_ejecutados':False,
          'familia_Holm_test_modificada':False,'selecciones_modificadas':False,'segundos_total':time.perf_counter()-started,'fallos':[]}
    (base/REGISTRO).write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    registrar_ejecucion(base,congelada,etapa='11_evidencia_descriptiva',fase='descriptivo_validacion_test',
                       hashes={p:h for p,h in hashes.items() if p.startswith('datos/')},
                       decisiones=['Promedios de catálogo, interacciones y usuarios separados; Wilcoxon unilateral motivacional, sin Holm test.',
                                   'Cuatro figuras desde CSV verificados, parámetros congelados y fases explícitas; inspección visual pendiente.'],comprobaciones=info)
    return summary,info


def verificar_cierre_evidencia(base, congelada):
    base=Path(base).resolve(); qp=base/'registros/estado_cola_05_12.json'
    queue=json.loads(qp.read_text(encoding='utf-8'))
    if queue['bloqueada'] or any(queue['etapas'][f'{i:02}']['estado']!='completado' for i in range(1,11)):
        raise RuntimeError('Control de cola no autoriza cierre 11')
    info=json.loads((base/REGISTRO).read_text(encoding='utf-8'))
    if info['estado']!='completa' or info['inspeccion_visual']['estado']!='verificado' or info['fallos']:
        raise ValueError('Falta cerrar cálculo/inspección visual de 11')
    if set(info['inspeccion_visual']['figuras'])!=set(FIGURAS):
        raise ValueError('Inspección visual incompleta')
    for group in ('sha256_fuentes_y_salidas_previas','sha256_artefactos'):
        for p,h in info[group].items():
            if sha256(ruta_local(base,p))!=h: raise ValueError('Hash incompatible: '+p)
    summary=pd.read_csv(base/TABLAS[0],float_precision='round_trip')
    assert len(summary)==2 and set(summary.metrica)=={'FSA','WHO'} and summary.n_usuarios.eq(1575).all()
    assert summary.n_interacciones.eq(151148).all() and summary.n_recetas.eq(7280).all()
    assert np.isfinite(summary[['diferencia_media_usuario_catalogo','diferencia_mediana_usuario_catalogo','p_crudo']]).all().all()
    checks=['Dos contrastes unilaterales del dataset completo con tres promedios, población, ceros/empates y p crudos registrados.',
            'Cuatro PNG a 300 dpi derivados de CSV reales; fases, denominadores y selecciones congeladas coherentes.',
            'Inspección visual de las cuatro imágenes completa; sin recortes ni superposiciones que impidan lectura.',
            'Artefactos previos intactos; sin entrenamiento, cambio de selección ni ampliación de Holm test.']
    if queue['etapas']['11']['estado']!='completado':
        queue['etapas']['11']={'estado':'completado','motivo':'Criterios de cierre de evidencia motivacional y figuras verificados.',
                              'fecha':datetime.now(ZoneInfo('America/Santiago')).isoformat(),'verificaciones':checks,
                              'evidencia':[*TABLAS,*FIGURAS,REGISTRO,'README.md','registros/ejecuciones.jsonl']}
        qp.write_text(json.dumps(queue,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return {'estado':'verificado','comprobaciones':checks}
