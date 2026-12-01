# Recomendación de recetas: relevancia vs. calidad nutricional (Grupo 11, IIC3633 2026-2)

**Pregunta:** ¿cuánto puede mejorarse la calidad nutricional (FSA/WHO) de un top-10 de recetas, cuánta relevancia se pierde al hacerlo y conviene incorporar la salud **durante el entrenamiento** (H-BPR) o **después**, mediante reordenamiento?

Dataset: MealRec+H (recetas individuales; 1.575 usuarios, 7.280 recetas y 151.148 valoraciones), fijado en el commit `8bd7d7d7effb505be4a7d2074b28abad802fe0f7` de <https://github.com/WUT-IDEA/MealRecPlus>. Las copias locales necesarias ya están en `datos/` con sus hashes.

## Estructura

```text
ProyectoRecSys/
├── README.md                       # Este archivo
├── requirements.txt                # Dependencias con versión fija (incluye scikit-learn para la etapa final)
├── config.json                     # Protocolo del avance H2
├── midterm_recetas_response_2.ipynb # Notebook del H2 (etapas 01–12)
├── funciones_recetas.py, seleccion_*.py, evaluacion_test.py, inferencia_test.py, ...  # Código del H2
├── comprobaciones_*.py             # Pruebas unitarias del H2
├── datos/                          # Entradas verificadas (interacciones, recetas, mapas, procedencia)
├── preparacion_datos/              # Regeneración opcional de datos/ desde el dataset original
├── resultados/, registros/         # Salidas y registros del H2 (no se modifican en la etapa final)
├── informe_h2/                     # Fuente LaTeX del informe intermedio
│
├── final/                          # ===== ETAPA FINAL =====
│   ├── config_final.json           # Protocolo PRERREGISTRADO: grillas, reglas de selección y familia de Holm
│   ├── comun.py                    # Carga, ranking, métricas, BPR/H-BPR/H-BPR-w/H-BPR-u, híbrido, TF-IDF, estadística
│   ├── f00_verificacion.py         # Comprueba que comun.py reproduce exactamente las cifras del H2
│   ├── f01_grillas.py              # Grillas ampliadas ALS (120) y BPR (48 corridas x 3 épocas) en validación
│   ├── f02_contenido.py            # TF-IDF y grilla del híbrido estilo LightFM en validación
│   ├── f03_salud.py                # Blending, λ (h_FSA y h_comb), β de las 3 variantes H-BPR, diagnóstico,
│   │                               #   catálogo completo -> escribe resultados_final/congelada_final.json
│   ├── f04_test.py                 # Evaluación única en test (3 semillas), bootstrap, Wilcoxon/Holm, catálogo completo
│   ├── f05_explicativos.py         # Most Popular con partición aleatoria, deriva de popularidad, Wilcoxon vs media
│   ├── f06_figuras.py / f06_figuras_es.py  # Figuras del paper (inglés) y del póster (español)
│   └── f07_descriptivos.py         # Comparaciones descriptivas fuera de la familia de Holm
├── resultados_final/               # Todas las salidas de la etapa final (CSV, JSON, figuras, logs)
├── paper_final/                    # Paper (plantilla ICML 2021): main.tex, secciones/, referencias.bib, figuras/
└── poster_final/                   # Póster A0 (tikzposter): poster.tex, figuras/
```

## Instalación

Probado en Windows 11 con CPython 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

LightFM no compila en CPython 3.13/Windows, por lo que el híbrido se implementó en NumPy siguiendo la formulación de Kula (2015) (`final/comun.py`, `entrenar_hibrido`).

## Reproducir la etapa final

Ejecutar desde `final/`, en orden. Cada script lee las salidas del anterior y escribe en `resultados_final/`:

```bash
cd final
python f00_verificacion.py   # ~3 min: verifica que se reproducen exactamente las cifras del H2
python f01_grillas.py        # ~18 min con 7 procesos
python f02_contenido.py      # ~3 min
python f03_salud.py          # ~2 min; congela la configuración (congelada_final.json)
python f04_test.py           # ~3 min; única evaluación en test
python f05_explicativos.py
python f07_descriptivos.py
python f06_figuras.py && python f06_figuras_es.py
```

Los tiempos corresponden a un equipo de 8 núcleos. Los procesos paralelos usan unos 300 MB cada uno; si hay poca RAM, reduzca `mp.Pool(...)`.

**Disciplina de evaluación.** Toda selección (hiperparámetros, λ, β, w, márgenes δ) se hace con `train_interno → validacion` según `final/config_final.json`, que se fijó antes de ejecutar cualquier experimento. Test se usa una sola vez, en `f04_test.py`, con `congelada_final.json`. La partición de test ya había sido inspeccionada en la exploración previa al H2, por lo que los análisis motivados por sus resultados se declaran exploratorios.

## Salidas principales (`resultados_final/`)

| Archivo | Contenido |
| --- | --- |
| `grilla_als_final.csv`, `grilla_bpr_final.csv`, `grilla_tfidf_final.csv`, `grilla_hibrido_final.csv` | Grillas completas en validación |
| `seleccion_lambda_final.csv`, `seleccion_beta_final.csv`, `seleccion_w_blend.csv` | Curvas de selección en validación |
| `congelada_final.json` | Configuración congelada antes de test |
| `diagnostico_hbpr.json` | Descomposición sesgo/factores y correlaciones de H-BPR |
| `comparacion_test_final_semillas.csv`, `comparacion_test_final.csv` | Métricas en test por semilla y media ± desviación |
| `inferencia_test_final.csv` | Efectos, IC bootstrap, margen, Wilcoxon, signo y Holm (familia prerregistrada) |
| `estabilidad_semillas.csv` | Clasificación del margen por semilla |
| `catalogo_completo_test_semillas.csv`, `inferencia_catalogo_completo.csv` | Experimento con las 3.434 recetas de nutrición completa |
| `explicativos.json`, `comparaciones_descriptivas_test.csv` | Análisis pedidos en la corrección del H2 |
| `metricas_por_usuario_test_final.csv` | Métricas por usuario (semilla 42) |
| `figuras/` | Figuras en PDF/PNG (`*_es` = versiones en español para el póster) |

## Métricas

P@10, R@10 y nDCG@10 (ganancia binaria), FSA@10 (menor es mejor) y WHO@10 (mayor es mejor) como media de la lista; cobertura del catálogo; proporción de posiciones con nutrientes completos; coincidencia con Most Popular.

La cobertura divide las recetas distintas recomendadas entre las elegibles para el experimento, antes de excluir las recetas vistas por cada usuario. El denominador es 7.280 en el catálogo general y 3.434 en el restringido.

Las coberturas de las filas con `catalogo=completo` en `seleccion_lambda_final.csv`, `seleccion_beta_restringido_final.csv` y `catalogo_completo_test_semillas.csv` se corrigieron a partir del commit `b814176` con `round(cobertura_anterior * 7280) / 3434`. Así se conserva el número de recetas distintas de cada corrida. `f03_salud.py` y `f04_test.py` ya generan la cobertura corregida con el evaluador común.

## Paper y póster

- `paper_final/main.tex`: compilar desde `paper_final/` con `latexmk -pdf main.tex` o `tectonic main.tex`. En Overleaf puede compilarse con pdfLaTeX y BibTeX.
- `poster_final/poster.tex`: subir la carpeta a Overleaf y compilar con pdfLaTeX (A0 vertical).

| Contenido del paper | Salidas en el repositorio |
| --- | --- |
| Historial y composición del dataset | `resultados/motivacion_nutricional.csv`, `resultados/cola_larga_recetas.csv`, `resultados/resumen_particiones.csv`, `datos/recetas_analisis.csv` |
| Parámetros y figura de validación | `grilla_*_final.csv`, `bases_validacion_final.csv`, `congelada_final.json`, `seleccion_lambda_final.csv` y `seleccion_beta_final.csv`. Desde la raíz, `python paper_final/generar_evidencia.py` regenera la Figura 1 en `paper_final/figuras/` y calcula los resúmenes adicionales de WHO, completitud y catálogo restringido a partir de las salidas guardadas. |
| Tablas de modelos y completitud | `comparacion_test_final_semillas.csv` (semilla 42) y `comparacion_test_final.csv` (tres semillas). `listas_test_semilla42.npz` permite recalcular cobertura y completitud de la corrida principal. |
| Efectos, diagnóstico y estabilidad | `inferencia_test_final.csv`, `diagnostico_hbpr.json`, `estabilidad_semillas.csv` |
| Análisis exploratorios | `catalogo_completo_test_semillas.csv`, `inferencia_catalogo_completo.csv`, `comparaciones_descriptivas_test.csv` y `explicativos.json` |

Las rutas de salida de la etapa final son relativas a `resultados_final/`.
