"""Apoyo de integración: ejecución desde cero solo en una copia vacía autorizada."""
import copy
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from funciones_recetas import sha256, ruta_local


def _escribir(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def preparar_desde_cero(base):
    """No borra resultados ni restablece la cola original: exige una copia vacía."""
    base=Path(base).resolve()
    marker=base/'registros/autorizacion_reproduccion.json'
    if not marker.is_file() or any((base/'resultados').glob('*')):
        raise RuntimeError('Reproducción solo en copia controlada, sin resultados/cachés previos')
    authorization=json.loads(marker.read_text(encoding='utf-8'))
    if authorization['objetivo']!='12_reproduccion_desde_cero' or authorization['carpeta_copia']!=str(base):
        raise RuntimeError('Autorización de reproducción no corresponde a esta copia')
    if (base/'registros/estado_cola_05_12.json').exists():
        raise RuntimeError('La copia ya tiene cola; no reiniciar ni repetir automáticamente')
    reference=json.loads((base/'config.json').read_text(encoding='utf-8'))
    _escribir(base/'registros/config_referencia_reproduccion.json', reference)
    config=copy.deepcopy(reference)
    for key in config['seleccion_pendiente']:
        config['seleccion_pendiente'][key] = False if key=='configuracion_congelada' else ("pendiente_reproduccion" if key=='estado' else None)
    config['als']['politica_items_sin_soporte'].pop('observacion', None)
    config['seleccion_nutricional'].pop('referencias_fijadas_etapa06',None)
    for key in ('referencia_bpr_etapa07','parametros_base_fijados_etapa07','seleccion'):
        config['hbpr'].pop(key,None)
    config['proyecto'].update(etapa_actual='01_preparacion',estado='reproduccion_desde_cero')
    _escribir(base/'config.json',config)
    now=datetime.now(ZoneInfo('America/Santiago')).isoformat()
    queue={'bloqueada':False,'primer_bloqueo':None,'zona_horaria':'America/Santiago',
           'alcance':'Cola nueva de la copia de reproducción; no modifica la cola de Entrega.',
           'etapas':{f'{n:02}':{'estado':'pendiente','motivo':'Aún no ejecutado en esta copia.',
                              'fecha':now,'evidencia':[]} for n in range(1,13)}}
    _escribir(base/'registros/estado_cola_05_12.json',queue)
    # Audita solo accesos del proyecto. Python y dependencias instaladas se registran aparte.
    project=Path(authorization['raiz_proyecto']).resolve()
    runtime=[Path(p).resolve() for p in authorization['rutas_runtime']]
    reads=set(); writes=set()
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        path=Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(project) and not path.is_relative_to(base) and not any(path.is_relative_to(p) for p in runtime):
            raise PermissionError('Lectura/escritura de proyecto fuera de copia: '+str(path))
        if path.is_relative_to(base):
            mode=args[1] or ''; flags=args[2]
            relative=path.relative_to(base).as_posix()
            if isinstance(mode,str) and any(c in mode for c in 'wax+') or flags & (os.O_WRONLY|os.O_RDWR):
                writes.add(relative)
            else:
                reads.add(relative)
    sys.addaudithook(audit)
    return config,reads,writes


def paso_copia(base,numero,*,cerrado=False,evidencia=()):
    """Registra el avance real 01–04 y abre 05–11 para sus cierres existentes."""
    base=Path(base); qp=base/'registros/estado_cola_05_12.json'
    q=json.loads(qp.read_text(encoding='utf-8')); key=f'{numero:02}'
    if q['bloqueada'] or any(q['etapas'][f'{n:02}']['estado']!='completado' for n in range(1,numero)):
        raise RuntimeError('Cola de reproducción bloqueada antes de '+key)
    if cerrado:
        if any(not ruta_local(base,p).is_file() for p in evidencia):
            raise FileNotFoundError('Evidencia incompleta en '+key)
    q['etapas'][key]={'estado':'completado' if cerrado else 'en_curso',
                     'motivo':'Comprobaciones del notebook aprobadas en esta copia.' if cerrado else 'Ejecución explícita del notebook en esta copia.',
                     'fecha':datetime.now(ZoneInfo('America/Santiago')).isoformat(),'evidencia':list(evidencia)}
    _escribir(qp,q)


def revision_bpr_copia(base,config):
    from comprobaciones_bpr import comprobar_bpr
    _escribir(Path(base)/'registros/revision_bpr_etapa05.json',{
        'momento':'antes de la grilla regenerada en 12','comprobacion_previa':comprobar_bpr(),
        'correccion':'Implementación vigente: copias previas y np.add.at para suma de gradientes, incluidos sesgos.',
        'muestreo':config['bpr']['limitacion_muestreo'],
        'politica_sin_soporte':config['bpr']['politica_items_sin_soporte']})


def revision_hbpr_copia(base,config):
    from comprobaciones_hbpr import comprobar_hbpr
    selected=config['seleccion_pendiente']['bpr']
    config['hbpr']['parametros_base_fijados_etapa07']={
        k:selected[k] for k in ('factores','lr','regularizacion','epocas','batch','semilla',
                                'intentos_negativos','init_std','sesgo_inicial','init_media')}
    _escribir(Path(base)/'config.json',config)
    _escribir(Path(base)/'registros/revision_hbpr_etapa07.json',{
        'momento':'antes de la grilla regenerada en 12','comprobaciones_previas':comprobar_hbpr(base),
        'margen_bpr_previo':config['seleccion_pendiente']['delta_bpr'],
        'revision':'Mismo entrenador compartido verificado; término nutricional sin ponderar, sin regularización adicional.',
        'rng':config['hbpr']['politica_rng']})


def comparar_antes_de_test(base,config):
    """Si cambia una decisión o métrica base, detener antes de puntuar test."""
    base=Path(base)
    reference=json.loads((base/'registros/config_referencia_reproduccion.json').read_text(encoding='utf-8'))
    for key,value in reference['seleccion_pendiente'].items():
        if key in ('estado','configuracion_congelada'): continue
        if config['seleccion_pendiente'][key]!=value:
            raise RuntimeError('Discrepancia de validación antes de test: '+key)
    differences=[]
    def visit(old,new,path):
        if isinstance(old,dict) and isinstance(new,dict):
            for k in sorted(set(old)|set(new)): visit(old.get(k),new.get(k),path+[k])
        elif old!=new:
            name='.'.join(path)
            operational=any('sha256' in p for p in path) or name=='operacion.entorno_probado'
            if not operational:
                raise RuntimeError('Configuración distinta de referencia antes de test: '+name)
            differences.append({'campo':name,'anterior':old,'reproduccion':new,'causa':'Hash de artefacto/registro regenerado o descripción operativa del entorno.'})
    visit(reference,config,[])
    report={'estado':'coinciden_decisiones_y_protocolo','momento':'después de congelar y antes de cualquier métrica test',
            'sha256_referencia':sha256(base/'registros/config_referencia_reproduccion.json'),
            'sha256_config_regenerada':sha256(base/'resultados/config_congelada.json'),
            'diferencias_operativas':differences}
    _escribir(base/'registros/comparacion_pre_test_reproduccion.json',report)
    return report


def guardar_accesos(base,reads,writes):
    _escribir(Path(base)/'registros/accesos_reproduccion.json',{
        'lecturas_proyecto':sorted(reads),'escrituras_proyecto':sorted(writes),
        'accesos_proyecto_fuera_de_copia':0,'control':'Audit hook de Python rechaza accesos del proyecto fuera de la copia; no incluye librerías del intérprete.'})
