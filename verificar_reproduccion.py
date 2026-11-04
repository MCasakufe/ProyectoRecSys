"""Prueba 12: copia vacía, venv con dependencias compartidas y kernel Jupyter nuevo.

Ejecutar desde Entrega: python verificar_reproduccion.py
No reintenta entrenamientos ni borra la copia: se conserva hasta inspección visual.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import venv
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import numpy as np
import pandas as pd

from funciones_recetas import sha256


def comparar_tablas(original,copia):
    comparisons=[]
    for source in sorted((original/'resultados').glob('*.csv')):
        target=copia/'resultados'/source.name
        if not target.is_file(): raise FileNotFoundError('Salida no regenerada: '+source.name)
        old=pd.read_csv(source,float_precision='round_trip'); new=pd.read_csv(target,float_precision='round_trip')
        extra=set(new)-set(old); missing=set(old)-set(new)
        # En 07 se añadieron contadores nutricionales al entrenador compartido.
        # La grilla histórica de 05 no tenía esas columnas: beta=0 exige ceros reales.
        nutrition={'pares_nutricionales_'+s for s in ('propuestos','actualizados','descartados','misma_receta','empate_distintos')}
        if missing or (extra and (source.name!='grilla_bpr_validacion.csv' or extra!=nutrition)):
            raise ValueError('Esquema distinto: '+source.name)
        for c in extra:
            if not new[c].eq(0).all(): raise ValueError('Contador nutricional no nulo en BPR beta=0: '+c)
        # Los tiempos son observaciones operativas; todas las demás columnas se comparan.
        columns=[c for c in old if 'segundos' not in c]
        pd.testing.assert_frame_equal(old[columns],new[columns],check_dtype=False,check_exact=False,atol=1e-14,rtol=1e-12)
        for c in ('user_id','user_idx','course_id','course_idx','posicion','split','seleccionada'):
            if c in old: np.testing.assert_array_equal(old[c],new[c])
        for c in ('p_crudo','p_holm'):
            if c in old: np.testing.assert_allclose(old[c],new[c],rtol=1e-12,atol=0,equal_nan=True)
        comparisons.append({'archivo':'resultados/'+source.name,'filas':len(new),
                            'sha256_previo':sha256(source),'sha256_reproducido':sha256(target),
                            'igualdad_bytes':source.read_bytes()==target.read_bytes(),
                            'columnas_nuevas_instrumentacion_cero':sorted(extra),
                            'columnas_operativas_excluidas':[c for c in old if c not in columns],
                            'comparacion':'IDs/listas/decisiones exactos; resto atol=1e-14 y rtol=1e-12; p solo rtol=1e-12'})
    factors=[]
    for source in sorted((original/'resultados').glob('*.npz')):
        with np.load(source,allow_pickle=False) as a,np.load(copia/'resultados'/source.name,allow_pickle=False) as b:
            assert set(a.files)==set(b.files),source.name
            for key in a.files: np.testing.assert_array_equal(a[key],b[key],err_msg=source.name+':'+key)
            factors.append({'archivo':'resultados/'+source.name,'arrays_identicos':list(a.files)})
    return comparisons,factors


def main():
    base=Path(__file__).resolve().parent
    queue=json.loads((base/'registros/estado_cola_05_12.json').read_text(encoding='utf-8'))
    if queue['bloqueada'] or queue['etapas']['12']['estado'] not in ('en_curso','completado') or any(queue['etapas'][f'{i:02}']['estado']!='completado' for i in range(1,12)):
        raise RuntimeError('La cola no autoriza la prueba 12; no reanudar ni repetir automáticamente')
    root=Path(tempfile.mkdtemp(prefix='_reproduccion_12_',dir=base)).resolve()
    package=root/'paquete'; package.mkdir()
    environment=root/'entorno'; runtime=root/'runtime'; runtime.mkdir()
    record_path=base/'registros/reproduccion_etapa12.json'
    report={'estado':'en_curso','copia_temporal':str(root),'paquete':str(package),
            'entorno':str(environment),'instalacion_nueva_dependencias':False,
            'aislamiento':'venv nuevo con system-site-packages; kernel, directorio, configuración Jupyter/IPython y datos aislados',
            'archivos_copiados':{},'fallos':[]}
    def save(): record_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save(); started=time.perf_counter()
    try:
        for source in [*base.glob('*.py'),*(base/n for n in ('config.json','requirements.txt','midterm_recetas_response_2.ipynb'))]:
            shutil.copyfile(source,package/source.name)
        for name in ('datos','preparacion_datos'):
            shutil.copytree(base/name,package/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for source in package.rglob('*'):
            if source.is_file(): report['archivos_copiados'][source.relative_to(package).as_posix()]=sha256(source)
        assert not (package/'resultados').exists() and not (package/'registros').exists()
        (package/'registros').mkdir()
        marker={'objetivo':'12_reproduccion_desde_cero','carpeta_copia':str(package),
                'raiz_proyecto':str(base),'rutas_runtime':[str(environment),str(runtime)]}
        (package/'registros/autorizacion_reproduccion.json').write_text(json.dumps(marker,indent=2)+'\n',encoding='utf-8')
        save(); print('COPIA VACÍA:',package,flush=True)
        # El TEMP heredado del sandbox no permite escribir al subproceso ensurepip.
        # Todos los temporales del entorno/kernel quedan en nuestra carpeta controlada.
        local_temp=runtime/'tmp'; local_temp.mkdir()
        os.environ['TEMP']=str(local_temp); os.environ['TMP']=str(local_temp)
        tempfile.tempdir=str(local_temp)
        venv.EnvBuilder(with_pip=False,system_site_packages=True).create(environment)
        print('VENV CREADO (dependencias instaladas compartidas; sin ensurepip).',flush=True)
        python=environment/'Scripts/python.exe'
        env=dict(os.environ, PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',
                 IPYTHONDIR=str(runtime/'ipython'),JUPYTER_CONFIG_DIR=str(runtime/'jupyter-config'),
                 JUPYTER_RUNTIME_DIR=str(runtime),MPLCONFIGDIR=str(runtime/'matplotlib'),
                 PIP_CACHE_DIR=str(runtime/'pip-cache'),PIP_DISABLE_PIP_VERSION_CHECK='1',RECETAS_REPRODUCIR='1')
        env.pop('PYTHONPATH',None); env.pop('PYTHONHOME',None)
        probe="import sys,json,importlib.metadata as m; print(json.dumps({'python':sys.version,'ejecutable':sys.executable,'prefix':sys.prefix,'versiones':{n:m.version(n) for n in ['numpy','pandas','scipy','matplotlib','implicit','threadpoolctl','ipykernel','nbformat','nbclient','jupyter_client']}}))"
        result=subprocess.run([str(python),'-c',probe],cwd=package,env=env,capture_output=True,text=True,encoding='utf-8',check=True)
        report['runtime_comprobado']=json.loads(result.stdout)
        save(); print('IMPORTACIONES/VERSIONES COMPROBADAS.',flush=True)
        installed=subprocess.run([str(python),'-m','pip','install','--no-index','--dry-run','-r','requirements.txt'],cwd=package,env=env,capture_output=True,text=True,encoding='utf-8',timeout=45)
        report['comando_dependencias']={'argv':[str(python),'-m','pip','install','--no-index','--dry-run','-r','requirements.txt'],
                                       'exit_code':installed.returncode,'stdout':installed.stdout,'stderr':installed.stderr}
        if installed.returncode: raise RuntimeError('Dependencias incompatibles: '+installed.stderr)
        spec=runtime/'kernels/recetas12'; spec.mkdir(parents=True)
        (spec/'kernel.json').write_text(json.dumps({'argv':[str(python),'-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'],
                                                   'display_name':'Recetas reproducción local','language':'python'}),encoding='utf-8')
        def manager(name):
            return KernelManager(kernel_name='recetas12',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(runtime/'kernels')]),connection_file=str(runtime/name))
        # Prueba solo de arranque/importación; no entrena ni ejecuta el experimento.
        smoke=nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('import numpy, pandas, scipy, matplotlib, implicit\nprint("kernel local listo")')])
        pilot_manager=manager('pilot.json')
        try:
            NotebookClient(smoke,km=pilot_manager,timeout=45,startup_timeout=45,shutdown_kernel='immediate').execute(cwd=str(package),env=env)
        finally:
            if pilot_manager.has_kernel: pilot_manager.shutdown_kernel(now=True)
        report['prueba_arranque_kernel']='correcta'; save(); print('KERNEL NUEVO LISTO; comienza única ejecución completa.',flush=True)
        notebook=nbformat.read(package/'midterm_recetas_response_2.ipynb',as_version=4)
        events=[]
        def start(cell,cell_index,**kwargs):
            if cell.cell_type=='code': print('INICIO CELDA',cell_index,flush=True)
        def finish(cell,cell_index,**kwargs):
            if cell.cell_type=='code':
                events.append({'celda':cell_index,'execution_count':cell.execution_count,'segundos_desde_inicio':time.perf_counter()-started})
                print('FIN CELDA',cell_index,flush=True)
        nb_start=time.perf_counter()
        complete_manager=manager('complete.json')
        client=NotebookClient(notebook,km=complete_manager,timeout=900,startup_timeout=45,shutdown_kernel='immediate',
                              on_cell_start=start,on_cell_executed=finish,record_timing=True)
        try: client.execute(cwd=str(package),env=env)
        finally:
            nbformat.write(notebook,package/'midterm_recetas_response_2.ipynb')
            if complete_manager.has_kernel: complete_manager.shutdown_kernel(now=True)
        report['segundos_notebook']=time.perf_counter()-nb_start
        report['celdas_ejecutadas']=events
        assert len(events)==19 and all(c.execution_count is not None for c in notebook.cells if c.cell_type=='code')
        report['tablas_comparadas'],report['modelos_comparados']=comparar_tablas(base,package)
        report['comparacion_antes_test']=json.loads((package/'registros/comparacion_pre_test_reproduccion.json').read_text(encoding='utf-8'))
        report['accesos']=json.loads((package/'registros/accesos_reproduccion.json').read_text(encoding='utf-8'))
        report['estado']='ejecucion_y_comparacion_completas_pendiente_revision_visual'
        report['segundos_total']=time.perf_counter()-started; save()
        print('NOTEBOOK COMPLETO Y COMPARADO:',len(report['tablas_comparadas']),'CSV,',len(report['modelos_comparados']),'NPZ. Falta inspección visual y cierre documental.',flush=True)
    except Exception as exc:
        report.update(estado='fallido',fallos=[f'{type(exc).__name__}: {exc}'],segundos_total=time.perf_counter()-started)
        save(); raise


if __name__=='__main__': main()
