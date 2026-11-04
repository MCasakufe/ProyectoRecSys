"""Apoyo local del notebook. Importar este módulo no entrena ni evalúa modelos.

Las funciones numéricas proceden del notebook preliminar; requieren datos y
contexto de fase explícitos. El notebook valida y persiste el split en 02;
las corridas de modelos corresponden a etapas posteriores.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
from scipy.special import expit
from threadpoolctl import threadpool_info, threadpool_limits


METODOS = {
    "random": "Random", "most_popular": "Más populares", "mas_saludable": "Más saludable",
    "als": "ALS", "bpr": "BPR", "als_aditivo": "ALS + aditivo",
    "bpr_aditivo": "BPR + aditivo", "hbpr": "H-BPR",
    "als_multiplicativo_fsa": "ALS + multiplicativo FSA",
    "bpr_multiplicativo_fsa": "BPR + multiplicativo FSA",
}
METRICAS_USUARIO = ["P@10", "R@10", "nDCG@10", "FSA@10", "WHO@10"]


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ruta_local(base, relativa):
    base = Path(base).resolve()
    path = Path(relativa)
    if path.is_absolute() or not (base / path).resolve().is_relative_to(base):
        raise ValueError(f"Se requiere una ruta dentro de Entrega: {relativa}")
    return base / path


def cargar_config(base):
    config = json.loads((Path(base) / "config.json").read_text(encoding="utf-8"))
    for relative in config["rutas"].values():
        ruta_local(base, relative)
    return config


def verificar_entradas(base, config):
    """Verifica exclusivamente las cinco copias locales; no consulta el origen."""
    required = ("interacciones", "recetas", "manifest", "usuarios", "catalogo", "procedencia")
    missing = [config["rutas"][key] for key in required if not ruta_local(base, config["rutas"][key]).is_file()]
    if missing:
        raise FileNotFoundError(f"Etapa 01 incompleta; faltan copias locales: {missing}")
    provenance = json.loads(ruta_local(base, config["rutas"]["procedencia"]).read_text(encoding="utf-8"))
    manifest = json.loads(ruta_local(base, config["rutas"]["manifest"]).read_text(encoding="utf-8"))
    if (config["datos"]["commit"] != "8bd7d7d7effb505be4a7d2074b28abad802fe0f7"
            or provenance["commit"] != config["datos"]["commit"] or manifest["commit"] != provenance["commit"]):
        raise ValueError("El commit de configuración, procedencia y manifiesto debe coincidir")
    verified = {}
    expected = {config["rutas"][key] for key in ("interacciones", "recetas", "manifest", "usuarios", "catalogo")}
    entries = [entry for entry in provenance["archivos"] if entry["tipo"] == "entrada"]
    if {entry["destino"] for entry in entries} != expected or len(entries) != 5:
        raise ValueError("La procedencia debe identificar las cinco entradas")
    for entry in entries:
        path = ruta_local(base, entry["destino"])
        digest = sha256(path)
        if path.is_symlink() or digest != entry["sha256_copia"] or digest != entry["sha256_origen"]:
            raise ValueError(f"SHA256 o copia física inválida: {entry['destino']}")
        verified[entry["destino"]] = digest
    manifest_files = {entry["path"]: entry for entry in manifest["files"]}
    for key, original in (("usuarios", "meta_data/user2index.txt"), ("catalogo", "meta_data/course2index.txt")):
        if verified[config["rutas"][key]] != manifest_files[original]["sha256"]:
            raise ValueError(f"El mapa no coincide con el manifiesto: {original}")
    return verified


def cargar_datos(base, config):
    """Carga solo datos locales; alinea por índice y crea feedback binario.

    No recalcula FSA/WHO, no imputa nutrientes ni genera particiones. Antes de
    llamarla se deben verificar los hashes con verificar_entradas.
    """
    paths = config["rutas"]
    interactions = pd.read_csv(ruta_local(base, paths["interacciones"]))
    flags = ["nutricion_completa_8", "nutricion_completa_fsa"] + [
        f"{nutrient}_{suffix}" for nutrient in config["nutricion"]["atributos"]
        for suffix in ("utilizable", "declarado_completo")]
    recipes = pd.read_csv(ruta_local(base, paths["recetas"]), dtype={flag: "string" for flag in flags})
    for flag in flags:
        recipes[flag] = booleano_estricto(recipes[flag], nombre=flag)
    users = pd.read_csv(ruta_local(base, paths["usuarios"]), sep="\t", header=None,
                        names=["user_id", "user_idx"], dtype="int64")
    items = pd.read_csv(ruta_local(base, paths["catalogo"]), sep="\t", header=None,
                        names=["course_id", "course_idx"], dtype="int64")
    interactions["fecha"] = pd.to_datetime(interactions["fecha"], format="ISO8601", errors="raise")
    # Nunca usar rating como intensidad; ambos valores positivos reciben uno.
    if not interactions["rating"].isin([4, 5]).all():
        raise ValueError("La señal positiva requiere ratings exclusivamente 4/5")
    interactions["feedback"] = np.ones(len(interactions), dtype=np.int8)
    users = users.sort_values("user_idx").reset_index(drop=True)
    items = items.sort_values("course_idx").reset_index(drop=True)
    recipes = recipes.sort_values("course_idx").reset_index(drop=True)
    validar_datos(interactions, recipes, users, items, config)
    return interactions, recipes, users, items


def booleano_estricto(series, *, nombre):
    """True/False textuales a bool real; rechaza ausentes y valores ambiguos."""
    normalized = series.astype("string").str.strip().str.lower()
    if normalized.isna().any() or not normalized.isin(["true", "false"]).all():
        raise ValueError(f"Booleano inválido en {nombre}; se requiere True/False sin ausentes")
    return normalized.map({"true": True, "false": False}).astype(bool)


def validar_datos(interacciones, recetas, usuarios, catalogo, config):
    """Verificación completa sobre las tablas derivadas, sin rehacer su análisis."""
    checks = []

    def check(nombre, condicion):
        if not bool(condicion):
            raise ValueError(f"Validación de datos: {nombre}")
        checks.append(nombre)

    for frame, columns in ((interacciones, ["user_id", "user_idx", "course_id", "course_idx"]),
                           (recetas, ["course_id", "course_idx"]),
                           (usuarios, ["user_id", "user_idx"]), (catalogo, ["course_id", "course_idx"])):
        for column in columns:
            check(f"{column}: enteros sin ausentes", pd.api.types.is_integer_dtype(frame[column])
                  and not pd.api.types.is_bool_dtype(frame[column]) and frame[column].notna().all())
    for mapping, identifier, index in ((usuarios, "user_id", "user_idx"), (catalogo, "course_id", "course_idx")):
        check(f"{identifier}/{index}: biyección original", mapping[identifier].is_unique and mapping[index].is_unique)
        check(f"{index}: mapa contiguo 0..N-1", np.array_equal(mapping[index].to_numpy(), np.arange(len(mapping))))
        check(f"{index}: rango de interacciones", interacciones[index].between(0, len(mapping) - 1).all())
        reference = mapping.set_index(identifier)[index]
        check(f"{identifier}: correspondencia exacta con mapa", interacciones[identifier].map(reference).eq(interacciones[index]).all())
        check(f"{identifier}: cobertura del mapa", set(interacciones[identifier]) == set(mapping[identifier]))
    check("pares originales únicos", not interacciones.duplicated(["user_id", "course_id"]).any())
    check("pares de índices únicos", not interacciones.duplicated(["user_idx", "course_idx"]).any())
    check("catálogo alineado por course_idx", recetas[["course_id", "course_idx"]].equals(catalogo))
    check("ratings exclusivamente 4/5", interacciones["rating"].isin([4, 5]).all())
    check("feedback binario uniforme", interacciones["feedback"].eq(1).all())
    check("fechas interpretadas sin ausentes", pd.api.types.is_datetime64_any_dtype(interacciones["fecha"])
          and interacciones["fecha"].notna().all())
    for score, low, high in (("fsa", 4, 12), ("who", 0, 7)):
        check(f"{score}: numérico, finito y en rango [{low}, {high}]", pd.api.types.is_numeric_dtype(recetas[score])
              and np.isfinite(recetas[score]).all() and recetas[score].between(low, high).all())
    flags = [f"{nutrient}_utilizable" for nutrient in config["nutricion"]["atributos"]]
    for flag in ["nutricion_completa_8", *flags]:
        check(f"{flag}: booleano real sin ausentes", pd.api.types.is_bool_dtype(recetas[flag]) and recetas[flag].notna().all())
    check("completitud igual a conjunción de ocho banderas", recetas["nutricion_completa_8"].eq(recetas[flags].all(axis=1)).all())
    # Validar las cantidades ya procesadas, sin recalcular flags ni imputar.
    for nutrient in config["nutricion"]["atributos"]:
        usable = recetas[f"{nutrient}_utilizable"]
        values = recetas[nutrient]
        check(f"{nutrient}: cantidades utilizables finitas/no negativas", np.isfinite(values[usable]).all() and values[usable].ge(0).all())
        check(f"{nutrient}: ausencias preservadas", values[~usable].isna().all())
        check(f"{nutrient}: utilizable implica declarado completo", recetas.loc[usable, f"{nutrient}_declarado_completo"].eq(True).all())
    counts = {"usuarios": int(len(usuarios)), "recetas": int(len(recetas)), "interacciones": int(len(interacciones)),
              "nutricion_completa_8": int(recetas["nutricion_completa_8"].sum())}
    reference = config["datos"]["referencias_por_comprobar"]
    if counts != reference:
        raise ValueError(f"Tamaños distintos; investigar antes de continuar: observados={counts}, referencias={reference}")
    checks.append("tamaños de referencia comprobados")
    return {"estado": "validado", "conteos_observados": counts, "comprobaciones": checks,
            "ratings_observados": {str(key): int(value) for key, value in interacciones.rating.value_counts().sort_index().items()},
            "fecha_min": interacciones.fecha.min().isoformat(), "fecha_max": interacciones.fecha.max().isoformat(),
            "semantica_fecha": "dateLastModified de la reseña; no consumo confirmado ni corte temporal global",
            "booleanos": "mapeo explícito True/False; nunca bool(cadena)", "feedback": "rating 4 y 5 -> 1",
            "nutricion": "FSA/WHO y cantidades conservados; sin recálculo ni imputación"}


def crear_particiones(interacciones, config):
    """Dos holdouts temporales por usuario; salida con una fila por interacción."""
    rule = config["particion"]
    if rule["orden"] != ["user_idx", "fecha", "course_idx"]:
        raise ValueError("Orden temporal incompatible con el protocolo")
    columns = ["user_id", "user_idx", "course_id", "course_idx", "fecha", "feedback"]
    result = interacciones[columns].sort_values(rule["orden"], kind="stable").reset_index(drop=True)
    result["split"] = pd.Series("train_interno", index=result.index, dtype="string")
    size = result.groupby("user_idx")["course_idx"].transform("size")
    position = result.groupby("user_idx").cumcount()
    n_test = np.maximum(1, np.round(rule["fraccion_test_por_usuario"] * size)).astype(int)
    test = position >= size - n_test
    result.loc[test, "split"] = "test"
    outer = result.loc[~test]
    size_outer = outer.groupby("user_idx")["course_idx"].transform("size")
    position_outer = outer.groupby("user_idx").cumcount()
    n_validation = np.maximum(1, np.round(rule["fraccion_validacion_del_entrenamiento_exterior_por_usuario"] * size_outer)).astype(int)
    result.loc[outer.index[position_outer >= size_outer - n_validation], "split"] = "validacion"
    return result


def reconstruir_fase(particiones, *, fase):
    """Reconstruye entrenamiento/objetivos desde la asignación persistida, sin modelo."""
    if fase == "validacion":
        train = particiones["split"].eq("train_interno")
        target = particiones["split"].eq("validacion")
    elif fase == "test":
        train = particiones["split"].isin(["train_interno", "validacion"])
        target = particiones["split"].eq("test")
    else:
        raise ValueError("La fase debe ser validacion o test")
    return particiones.loc[train].reset_index(drop=True), particiones.loc[target].reset_index(drop=True)


def validar_particiones(particiones, interacciones, usuarios, catalogo, config):
    checks = []

    def check(nombre, condicion):
        if not bool(condicion):
            raise ValueError(f"Validación de particiones: {nombre}")
        checks.append(nombre)

    p = particiones
    order = ["user_idx", "fecha", "course_idx"]
    columns = ["user_id", "user_idx", "course_id", "course_idx", "fecha", "feedback"]
    expected = interacciones[columns].sort_values(order, kind="stable").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(p[columns].reset_index(drop=True), expected, check_dtype=False)
    except AssertionError as error:
        raise ValueError("La partición no conserva todas las identidades/fechas/feedback en orden temporal") from error
    check("exhaustividad, IDs/índices, fechas y orden físico", len(p) == len(interacciones))
    for column in ["user_id", "user_idx", "course_id", "course_idx"]:
        check(f"{column}: entero sin ausentes", pd.api.types.is_integer_dtype(p[column]) and p[column].notna().all())
    check("etiquetas exactas y sin ausentes", p["split"].notna().all() and set(p["split"]) == {"train_interno", "validacion", "test"})
    check("pares originales únicos", not p.duplicated(["user_id", "course_id"]).any())
    check("pares de índices únicos", not p.duplicated(["user_idx", "course_idx"]).any())
    check("feedback binario", p["feedback"].eq(1).all())
    rank = p["split"].map({"train_interno": 0, "validacion": 1, "test": 2})
    check("orden temporal por usuario con desempate por receta", rank.groupby(p["user_idx"]).diff().dropna().ge(0).all())
    sizes = p.groupby("user_idx").size().reindex(usuarios["user_idx"], fill_value=0)
    counts = pd.crosstab(p["user_idx"], p["split"]).reindex(index=usuarios["user_idx"], columns=["train_interno", "validacion", "test"], fill_value=0)
    expected_test = np.maximum(1, np.round(config["particion"]["fraccion_test_por_usuario"] * sizes)).astype(int)
    expected_validation = np.maximum(1, np.round(config["particion"]["fraccion_validacion_del_entrenamiento_exterior_por_usuario"] * (sizes - expected_test))).astype(int)
    check("20% exterior por usuario y redondeo NumPy", counts["test"].eq(expected_test).all())
    check("20% interior por usuario y redondeo NumPy", counts["validacion"].eq(expected_validation).all())
    check("historial interno y objetivos en ambos holdouts por usuario", counts.gt(0).all().all())
    pair_sets = {label: set(zip(frame.user_idx, frame.course_idx)) for label, frame in p.groupby("split")}
    check("conjuntos disjuntos", not (pair_sets["train_interno"] & pair_sets["validacion"]
          or pair_sets["train_interno"] & pair_sets["test"] or pair_sets["validacion"] & pair_sets["test"]))
    observed = {label: int((p["split"] == label).sum()) for label in ("train_interno", "validacion", "test")}
    observed["entrenamiento_exterior"] = observed["train_interno"] + observed["validacion"]
    reference = config["particion"]["referencias_no_resultados"]
    if observed != reference:
        raise ValueError(f"Tamaños distintos; investigar datos, orden y redondeo: observados={observed}, referencias={reference}")
    checks.append("cuatro tamaños de referencia comprobados, exterior derivado sin duplicación")
    rows, phases = [], {}
    for label in ("train_interno", "validacion", "test", "entrenamiento_exterior"):
        frame = p[p["split"].isin(["train_interno", "validacion"])] if label == "entrenamiento_exterior" else p[p["split"].eq(label)]
        by_user = frame.groupby("user_idx").size()
        rows.append({"conjunto": label, "derivado_union": label == "entrenamiento_exterior",
                     "n_interacciones": int(len(frame)), "n_usuarios": int(frame.user_idx.nunique()),
                     "n_recetas": int(frame.course_idx.nunique()), "min_interacciones_usuario": int(by_user.min()),
                     "max_interacciones_usuario": int(by_user.max()), "fecha_min": frame.fecha.min().isoformat(),
                     "fecha_max": frame.fecha.max().isoformat()})
    for phase in ("validacion", "test"):
        train, target = reconstruir_fase(p, fase=phase)
        train_counts = train.groupby("user_idx").size().reindex(usuarios.user_idx, fill_value=0)
        target_counts = target.groupby("user_idx").size().reindex(usuarios.user_idx, fill_value=0)
        candidates = len(catalogo) - train_counts
        check(f"{phase}: usuarios conocidos y con objetivos", train_counts.gt(0).all() and target_counts.gt(0).all())
        check(f"{phase}: al menos k candidatas no vistas por usuario", candidates.ge(config["k"]).all())
        support = np.bincount(train.course_idx, minlength=len(catalogo))
        cold = catalogo.loc[support[catalogo.course_idx] == 0, ["course_id", "course_idx"]]
        cold_targets = target[target.course_idx.isin(cold.course_idx)]
        phases[phase] = {"n_entrenamiento": int(len(train)), "n_objetivos": int(len(target)),
                        "min_historial_usuario": int(train_counts.min()), "min_objetivos_usuario": int(target_counts.min()),
                        "min_candidatas_no_vistas": int(candidates.min()), "max_candidatas_no_vistas": int(candidates.max()),
                        "n_items_sin_soporte": int(len(cold)), "n_objetivos_sin_soporte": int(len(cold_targets)),
                        "n_usuarios_con_objetivos_sin_soporte": int(cold_targets.user_idx.nunique()),
                        "items_sin_soporte": cold.to_dict("records"),
                        "objetivos_sin_soporte": cold_targets[["user_id", "user_idx", "course_id", "course_idx"]].to_dict("records"),
                        "tratamiento_sin_soporte": "Conservar ítems y objetivos. Puntuación por modelo pendiente de etapas de selección; sin eliminar ni restringir catálogo."}
    return pd.DataFrame(rows), {"estado": "validado", "comprobaciones": checks, "conteos_observados": observed,
                               "redondeo": f"np.round, empates al entero par; NumPy {np.__version__}",
                               "empates_fecha_por_usuario": int(p.duplicated(["user_idx", "fecha"], keep=False).sum()),
                               "fases": phases}


def persistir_particiones(base, interacciones, usuarios, catalogo, config):
    """Crea o reutiliza el split verificado. Nunca sobrescribe una asignación distinta."""
    path = ruta_local(base, config["rutas"]["particiones"])
    summary_path = ruta_local(base, config["rutas"]["resumen_particiones"])
    proposed = crear_particiones(interacciones, config)
    if path.exists():
        # No estrechar enteros antes de validar: p. ej. 257 no debe desbordar a 1.
        partitions = pd.read_csv(path, dtype={"split": "string"})
        partitions["fecha"] = pd.to_datetime(partitions["fecha"], format="ISO8601", errors="raise")
        try:
            pd.testing.assert_frame_equal(partitions, proposed, check_dtype=False)
        except AssertionError as error:
            raise ValueError("El split existente difiere del protocolo/datos actuales. No se reemplaza: investigar y registrar la causa antes de cambiarlo.") from error
        action = "reutilizado_sin_reescribir"
    else:
        partitions = proposed
        action = "creado"
    summary, report = validar_particiones(partitions, interacciones, usuarios, catalogo, config)
    # Comprobar ambos archivos antes de escribir cualquiera de ellos.
    if summary_path.exists():
        try:
            pd.testing.assert_frame_equal(pd.read_csv(summary_path), summary, check_dtype=False)
        except AssertionError as error:
            raise ValueError("El resumen existente difiere de la partición verificada; no se reemplaza sin explicar la causa.") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    if action == "creado":
        partitions.to_csv(path, index=False, encoding="utf-8", date_format="%Y-%m-%dT%H:%M:%S.%f", lineterminator="\n")
    if not summary_path.exists():
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_path, index=False, encoding="utf-8", lineterminator="\n")
    return partitions, summary, report, action


def registrar_ejecucion(base, config, *, etapa, fase, hashes, decisiones, comprobaciones):
    """Registro operativo JSONL; no es una tabla de resultados experimentales."""
    path = ruta_local(base, config["rutas"]["registro_ejecuciones"])
    path.parent.mkdir(parents=True, exist_ok=True)
    code_paths = ["midterm_recetas_response_2.ipynb", "funciones_recetas.py", "comprobaciones_evaluador.py", "comprobaciones_bpr.py",
                  "seleccion_lambda.py", "comprobaciones_reordenamientos.py",
                  "seleccion_beta.py", "comprobaciones_hbpr.py",
                  "evaluacion_test.py",
                  "inferencia_test.py", "comprobaciones_inferencia.py",
                  "nutricion_listas.py", "comprobaciones_nutricion_completa.py",
                  "evidencia_h2.py",
                  "integracion_recetas.py", "verificar_reproduccion.py",
                  "preparacion_datos/descargar_mealrec.py", "preparacion_datos/analizar_mealrec.py"]
    record = {
        "fecha_utc": datetime.now(timezone.utc).isoformat(), "etapa": etapa, "fase": fase,
        "python": platform.python_version(), "plataforma": platform.platform(),
        "versiones": {name: importlib.metadata.version(name) for name in
                      ("numpy", "pandas", "scipy", "matplotlib", "implicit", "threadpoolctl",
                       "ipykernel", "nbformat", "nbclient")},
        "semilla": config["semilla"], "commit_datos": config["datos"]["commit"],
        "sha256_config": sha256(Path(base) / "config.json"), "sha256_entradas": hashes,
        "sha256_codigo": {relative: sha256(Path(base) / relative) for relative in code_paths},
        "decisiones": decisiones, "comprobaciones": comprobaciones,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return record


def contexto_fase(entrenamiento, objetivos, *, fase, n_usuarios, n_recetas):
    """Adapta particiones ya comprobadas; nunca elige ni genera un split.

    Objetivos y entrenamiento deben traer user_idx/course_idx; no existe un
    contexto global ni una fase predeterminada. La fila u representa user_idx=u.
    """
    if fase not in {"validacion", "test"}:
        raise ValueError("La fase debe ser validacion o test")
    if n_usuarios < 1 or n_recetas < 1:
        raise ValueError("Las dimensiones del contexto deben ser positivas")
    masks = []
    for frame in (entrenamiento, objetivos):
        if any(not pd.api.types.is_integer_dtype(frame[column]) or frame[column].isna().any()
               for column in ("user_idx", "course_idx")):
            raise ValueError("El contexto requiere índices enteros sin ausentes")
        if frame.duplicated(["user_idx", "course_idx"]).any():
            raise ValueError("Pares duplicados en el contexto")
        if not frame["user_idx"].between(0, n_usuarios - 1).all() or not frame["course_idx"].between(0, n_recetas - 1).all():
            raise ValueError("Índices fuera de rango")
        mask = np.zeros((n_usuarios, n_recetas), dtype=bool)
        mask[frame["user_idx"], frame["course_idx"]] = True
        masks.append(mask)
    seen, relevant = masks
    without_targets = np.flatnonzero(~relevant.any(axis=1))
    if without_targets.size:
        raise ValueError(f"Usuarios sin objetivos; detener evaluación principal. user_idx={without_targets.tolist()}")
    without_history = np.flatnonzero(~seen.any(axis=1))
    if without_history.size:
        raise ValueError(f"Usuarios sin historial de entrenamiento. user_idx={without_history.tolist()}")
    if (seen & relevant).any():
        raise ValueError("Entrenamiento y objetivos del contexto deben ser disjuntos")
    return {"fase": fase, "train": entrenamiento, "seen": seen, "rel": relevant,
            "n_rel": relevant.sum(axis=1)}


def top_k(scores, contexto, *, k):
    seen = contexto["seen"]
    scores = np.asarray(scores)
    if scores.shape != seen.shape or scores.ndim != 2:
        raise ValueError("Scores y matriz de vistos deben tener la misma forma usuario × receta")
    bad = np.argwhere(~seen & ~np.isfinite(scores))
    if bad.size:
        raise ValueError(f"Scores no finitos entre candidatas; primeras coordenadas user_idx/course_idx={bad[:10].tolist()}")
    if not isinstance(k, (int, np.integer)) or k < 1 or ((~seen).sum(axis=1) < k).any():
        raise ValueError("No hay suficientes candidatas no vistas")
    masked = np.where(seen, -np.inf, scores)
    # Las columnas están en índice ascendente: el orden estable resuelve empates.
    return np.argsort(-masked, axis=1, kind="stable")[:, :k]


def por_usuario(listas, contexto, *, fsa, who, k):
    listas = np.asarray(listas)
    if k != 10:
        raise ValueError("Este protocolo y los nombres de métricas requieren k=10")
    n_users, n_items = contexto["seen"].shape
    n_rel = np.asarray(contexto["n_rel"])
    if n_rel.shape != (n_users,) or not np.issubdtype(n_rel.dtype, np.integer):
        raise ValueError("Denominadores de objetivos inválidos")
    without_targets = np.flatnonzero(n_rel <= 0)
    if without_targets.size:
        raise ValueError(f"Usuarios sin objetivos; detener evaluación principal. user_idx={without_targets.tolist()}")
    if contexto["rel"].shape != (n_users, n_items) or not np.array_equal(n_rel, contexto["rel"].sum(axis=1)):
        raise ValueError("Los denominadores no coinciden con los objetivos del contexto")
    fsa, who = np.asarray(fsa), np.asarray(who)
    if fsa.shape != (n_items,) or who.shape != (n_items,) or not np.isfinite(fsa).all() or not np.isfinite(who).all():
        raise ValueError("Vectores nutricionales no finitos o no alineados con el catálogo")
    if listas.shape != (contexto["seen"].shape[0], k):
        raise ValueError("Tamaño de listas incompatible")
    if not np.issubdtype(listas.dtype, np.integer) or (listas < 0).any() or (listas >= contexto["seen"].shape[1]).any():
        raise ValueError("IDs de receta inválidos")
    if (np.diff(np.sort(listas, axis=1), axis=1) == 0).any() or np.take_along_axis(contexto["seen"], listas, axis=1).any():
        raise ValueError("Las listas contienen repetidos o recetas vistas")
    hits = np.take_along_axis(contexto["rel"], listas, axis=1).astype(float)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.cumsum(discounts)[np.minimum(n_rel, k) - 1]
    return pd.DataFrame({"user_idx": np.arange(len(listas)), "n_objetivos": n_rel,
                         "P@10": hits.sum(1) / k, "R@10": hits.sum(1) / n_rel,
                         "nDCG@10": (hits * discounts).sum(1) / ideal,
                         "FSA@10": np.asarray(fsa)[listas].mean(1),
                         "WHO@10": np.asarray(who)[listas].mean(1)})


def resumen(metodo, listas, contexto, *, fsa, who, k):
    if metodo not in METODOS:
        raise ValueError(f"Identificador de método desconocido: {metodo}")
    individual = por_usuario(listas, contexto, fsa=fsa, who=who, k=k)
    distinct = int(len(np.unique(listas)))
    n_items = contexto["seen"].shape[1]
    return {"fase": contexto["fase"], "metodo": metodo, "etiqueta": METODOS[metodo],
            **individual[METRICAS_USUARIO].mean().to_dict(), "Cobertura@10": distinct / n_items,
            "n_usuarios": int(len(individual)), "n_usuarios_sin_objetivos": 0, "k": int(k),
            "n_objetivos_total": int(individual.n_objetivos.sum()),
            "min_objetivos_usuario": int(individual.n_objetivos.min()),
            "max_objetivos_usuario": int(individual.n_objetivos.max()),
            "n_recomendaciones": int(np.asarray(listas).size),
            "n_recetas_recomendadas": distinct, "n_recetas_catalogo": int(n_items)}


def evaluar_metodo(metodo, scores, contexto, *, usuarios, catalogo, fsa, who, k):
    """Interfaz común: scores de una fase explícita -> agregado, métricas y listas.

    Los scores llegan ya construidos. Los objetivos solo se consultan al medir
    relevancia; no participan en la construcción ni en el desempate del ranking.
    Mapas y filas de salida se alinean por índice, aunque los mapas estén barajados.
    """
    if metodo not in METODOS:
        raise ValueError(f"Identificador de método desconocido: {metodo}")
    maps = []
    for mapping, index, identifier, size in (
        (usuarios, "user_idx", "user_id", contexto["seen"].shape[0]),
        (catalogo, "course_idx", "course_id", contexto["seen"].shape[1]),
    ):
        if len(mapping) != size or not mapping[index].is_unique or not mapping[identifier].is_unique:
            raise ValueError(f"Mapa inválido para la salida: {index}")
        aligned = mapping.set_index(index)[identifier].reindex(np.arange(size))
        if aligned.isna().any():
            raise ValueError(f"Mapa incompleto para la salida: {index}")
        maps.append(aligned.to_numpy())
    user_ids, item_ids = maps
    lists = top_k(scores, contexto, k=k)
    individual = por_usuario(lists, contexto, fsa=fsa, who=who, k=k)
    individual.insert(0, "user_id", user_ids[individual["user_idx"].to_numpy()])
    individual.insert(0, "metodo", metodo)
    individual.insert(0, "fase", contexto["fase"])
    recommendations = pd.DataFrame({
        "fase": contexto["fase"], "metodo": metodo,
        "user_id": np.repeat(user_ids, k), "user_idx": np.repeat(np.arange(len(user_ids)), k),
        "posicion": np.tile(np.arange(1, k + 1), len(user_ids)),
        "course_id": item_ids[lists.ravel()], "course_idx": lists.ravel(),
    })
    aggregate = resumen(metodo, lists, contexto, fsa=fsa, who=who, k=k)
    return aggregate, individual, recommendations


def normalizar(scores, *, fase, candidatas):
    """Min–max float64 por usuario únicamente entre candidatas explícitas.

    Vistos no participan en operaciones aritméticas ni en extremos; su salida
    es cero y el ranking común los excluye. No existe fase predeterminada.
    """
    if fase not in {"validacion", "test"}:
        raise ValueError("Fase explícita inválida para normalizar")
    scores = np.asarray(scores, dtype=np.float64)
    candidatas = np.asarray(candidatas)
    if scores.ndim != 2 or candidatas.shape != scores.shape or candidatas.dtype != bool:
        raise ValueError("Candidatas deben ser una máscara booleana usuario×receta alineada")
    if not candidatas.any(axis=1).all():
        raise ValueError("Usuario sin candidatas")
    if not np.isfinite(scores[candidatas]).all():
        raise ValueError("Scores de candidatas no finitos")
    normalized = np.zeros_like(scores)
    for u in range(len(scores)):
        active = candidatas[u]
        values = scores[u, active]
        lower, upper = values.min(), values.max()
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            span = upper - lower
            if span != 0:
                normalized[u, active] = (values - lower) / span
    if not np.isfinite(normalized).all():
        raise FloatingPointError("Min–max produjo valores no finitos")
    return normalized


def aditivo(scores, *, fase, candidatas, lam, h):
    if not np.isfinite(lam) or not 0 <= lam <= 1:
        raise ValueError("Lambda debe estar entre cero y uno")
    r = normalizar(scores, fase=fase, candidatas=candidatas)
    h = np.asarray(h, dtype=np.float64)
    if h.shape != (r.shape[1],) or not np.isfinite(h).all() or ((h < 0) | (h > 1)).any():
        raise ValueError("h debe estar alineado y ser finito en [0,1]")
    return np.where(candidatas, (1 - lam) * r + lam * h[None, :], 0.0)


def multiplicativo(scores, *, fase, candidatas, fsa):
    r = normalizar(scores, fase=fase, candidatas=candidatas)
    fsa = np.asarray(fsa, dtype=np.float64)
    if fsa.shape != (r.shape[1],) or not np.isfinite(fsa).all() or ((fsa < 4) | (fsa > 12)).any():
        raise ValueError("FSA debe estar alineado y ser finito en [4,12]")
    return np.where(candidatas, r * (13 - fsa)[None, :], 0.0)


def puntajes_baselines(contexto, *, fsa, who, semilla):
    """Usa exclusivamente train/vistos y nutrición del catálogo, nunca objetivos.

    Random asigna números por fila user_idx ascendente. El score saludable es
    un rango ordinal entero del orden exacto (FSA asc, WHO desc, índice asc).
    """
    n_users, n_items = contexto["seen"].shape
    indices = np.arange(n_items)
    popularidad = np.bincount(contexto["train"]["course_idx"], minlength=n_items)
    healthy_order = np.lexsort((indices, -np.asarray(who), np.asarray(fsa)))
    healthy_score = np.empty(n_items, dtype=float)
    healthy_score[healthy_order] = -np.arange(n_items)
    return {"random": np.random.default_rng(semilla).random((n_users, n_items)),
            "most_popular": np.broadcast_to(popularidad, (n_users, n_items)),
            "mas_saludable": np.broadcast_to(healthy_score, (n_users, n_items))}


def matriz_als_binaria(entrenamiento, *, n_usuarios, n_recetas):
    """Construye CSR usuario×receta con una unidad por interacción positiva."""
    columnas = ("user_idx", "course_idx")
    if any(col not in entrenamiento for col in columnas):
        raise ValueError("El entrenamiento ALS requiere user_idx y course_idx explícitos")
    for col, limite in (("user_idx", n_usuarios), ("course_idx", n_recetas)):
        values = entrenamiento[col]
        if (not pd.api.types.is_integer_dtype(values) or values.isna().any()
                or not values.between(0, limite - 1).all()):
            raise ValueError(f"Índices inválidos para CSR ALS: {col}")
    if entrenamiento.duplicated(list(columnas)).any():
        raise ValueError("El entrenamiento ALS contiene pares usuario-receta repetidos")
    if "feedback" in entrenamiento and not entrenamiento["feedback"].eq(1).all():
        raise ValueError("ALS usa feedback positivo binario igual a 1")
    valores = np.ones(len(entrenamiento), dtype=np.float32)
    matriz = sp.csr_matrix(
        (valores, (entrenamiento["user_idx"].to_numpy(),
                   entrenamiento["course_idx"].to_numpy())),
        shape=(n_usuarios, n_recetas), dtype=np.float32,
    )
    matriz.sum_duplicates()
    matriz.sort_indices()
    if (matriz.shape != (n_usuarios, n_recetas) or matriz.nnz != len(entrenamiento)
            or not np.array_equal(matriz.data, np.ones(matriz.nnz, dtype=np.float32))):
        raise ValueError("La CSR no conserva dimensiones completas y valores binarios")
    return matriz


def entrenar_als(matriz, *, factores, regularizacion, alpha, iteraciones,
                 semilla, hilos, hilos_blas):
    """Entrena CPU ALS sobre CSR usuarios×ítems; implicit aplica alpha una vez."""
    if not sp.isspmatrix_csr(matriz) or matriz.ndim != 2:
        raise TypeError("ALS requiere una matriz CSR explícita usuario×receta")
    if not np.isfinite(matriz.data).all() or not np.array_equal(
            matriz.data, np.ones(matriz.nnz, dtype=np.float32)):
        raise ValueError("La CSR de ALS debe contener únicamente positivos binarios 1")
    if factores < 1 or hilos < 1 or hilos_blas < 1 or iteraciones < 1:
        raise ValueError("Factores, iteraciones e hilos ALS/BLAS deben ser positivos")
    model = AlternatingLeastSquares(
        factors=factores, regularization=regularizacion, iterations=iteraciones,
        alpha=alpha, random_state=semilla, use_gpu=False, num_threads=hilos,
    )
    with threadpool_limits(limits=hilos_blas, user_api="blas"):
        model.fit(matriz, show_progress=False)
        efectivos = [
            {key: info.get(key) for key in ("internal_api", "prefix", "num_threads")}
            for info in threadpool_info()
        ]
    usuarios = np.asarray(model.user_factors)
    items = np.asarray(model.item_factors)
    esperados = (matriz.shape[0], factores), (matriz.shape[1], factores)
    if usuarios.shape != esperados[0] or items.shape != esperados[1]:
        raise ValueError(
            f"Orientación ALS inesperada: user_factors={usuarios.shape}, "
            f"item_factors={items.shape}, esperado={esperados}"
        )
    if not np.isfinite(usuarios).all() or not np.isfinite(items).all():
        raise FloatingPointError("implicit ALS produjo factores no finitos")
    return model, efectivos


def seleccionar_als_validacion(base, config, contexto, *, usuarios, catalogo,
                               fsa, who):
    """Ejecuta la grilla ALS congelada desde cero solo sobre validación."""
    base = Path(base).resolve()
    if contexto.get("fase") != "validacion":
        raise ValueError("La grilla ALS de etapa 04 solo admite fase validacion")
    if config["als"]["seleccion"]["fase"] != "validacion":
        raise ValueError("La configuración ALS debe seleccionar en validación")
    policy = config["als"].get("politica_items_sin_soporte", {})
    if policy.get("estado") != "fijada_antes_de_validacion" or not policy.get("usar_factores_nativos"):
        raise ValueError("Fije antes de medir la política nativa para ítems sin soporte")
    if config["seleccion_pendiente"].get("als") is not None:
        raise ValueError("ALS ya fue seleccionado; no reentrene automáticamente")

    routes = config["rutas"]
    output_keys = ("grilla_als_validacion", "factores_als_validacion", "registro_als_validacion")
    outputs = {key: ruta_local(base, routes[key]) for key in output_keys}
    present = [str(path.relative_to(base)) for path in outputs.values() if path.exists()]
    if present:
        raise FileExistsError(
            "Ya existen artefactos de etapa 04; inspeccione su trazabilidad antes de reusar "
            f"o retirar: {present}"
        )

    n_usuarios, n_recetas = contexto["seen"].shape
    if len(usuarios) != n_usuarios or len(catalogo) != n_recetas:
        raise ValueError("Mapas y dimensiones del contexto ALS no coinciden")
    entrenamiento = contexto["train"]
    matriz = matriz_als_binaria(
        entrenamiento, n_usuarios=n_usuarios, n_recetas=n_recetas,
    )
    matriz_seen = sp.csr_matrix(contexto["seen"], dtype=np.float32)
    if (matriz != matriz_seen).nnz:
        raise ValueError("La matriz CSR no coincide con los vistos de validación")
    sin_soporte = np.asarray(matriz.getnnz(axis=0) == 0)
    grid = config["als"]["grilla"]
    parametros = [
        (factores, regularizacion, alpha)
        for factores in grid["factores"]
        for regularizacion in grid["regularizacion"]
        for alpha in grid["alpha"]
    ]
    if len(parametros) != 12 or len(set(parametros)) != 12:
        raise ValueError("La grilla ALS debe contener exactamente 12 combinaciones distintas")

    rows = []
    best_key, best_factors = None, None
    policy_observation = None
    hilos = int(config["operacion"]["hilos_als"])
    hilos_blas = int(config["operacion"]["hilos_blas"])
    version_implicit = importlib.metadata.version("implicit")
    blas_inicial = [
        {key: info.get(key) for key in ("internal_api", "prefix", "num_threads")}
        for info in threadpool_info()
    ]

    for factores, regularizacion, alpha in parametros:
        model = scores = uf = itf = None
        row = {
            "fase": "validacion", "metodo": "als", "factores": int(factores),
            "regularizacion": float(regularizacion), "alpha": int(alpha),
            "iteraciones": int(config["als"]["fijos"]["iteraciones"]),
            "semilla": int(config["als"]["fijos"]["semilla"]),
            "hilos_als": hilos, "hilos_blas": hilos_blas,
            "estado": "fallida", "seleccionada": False,
            "segundos_entrenamiento": None, "segundos_puntuacion": None,
            "segundos_evaluacion": None, "segundos_total": None,
            "n_items_sin_soporte": int(sin_soporte.sum()),
            "n_factores_cero_sin_soporte": None,
            "n_scores_cero_sin_soporte": None,
            "error": None,
        }
        started = time.perf_counter()
        try:
            fit_started = time.perf_counter()
            model, hilos_efectivos = entrenar_als(
                matriz, factores=factores, regularizacion=regularizacion,
                alpha=alpha, iteraciones=row["iteraciones"], semilla=row["semilla"],
                hilos=hilos, hilos_blas=hilos_blas,
            )
            row["segundos_entrenamiento"] = time.perf_counter() - fit_started
            uf = np.asarray(model.user_factors)
            itf = np.asarray(model.item_factors)
            cold_factor_zero = np.all(itf[sin_soporte] == 0, axis=1)
            row["n_factores_cero_sin_soporte"] = int(cold_factor_zero.sum())

            score_started = time.perf_counter()
            with threadpool_limits(limits=hilos_blas, user_api="blas"):
                scores = uf @ itf.T
            row["segundos_puntuacion"] = time.perf_counter() - score_started
            if scores.shape != (n_usuarios, n_recetas) or not np.isfinite(scores).all():
                raise FloatingPointError("Scores ALS no finitos o con orientación/dimensiones inválidas")
            row["n_scores_cero_sin_soporte"] = int(
                np.all(scores[:, sin_soporte] == 0, axis=0).sum()
            ) if sin_soporte.any() else 0

            if policy_observation is None:
                policy_observation = {
                    "primera_combinacion": {"factores": int(factores),
                                             "regularizacion": float(regularizacion),
                                             "alpha": int(alpha)},
                    "items_sin_soporte": int(sin_soporte.sum()),
                    "factores_sin_soporte_exactamente_cero": row["n_factores_cero_sin_soporte"],
                    "scores_sin_soporte_exactamente_cero": row["n_scores_cero_sin_soporte"],
                    "politica": policy["descripcion"],
                    "hilos_blas_efectivos": hilos_efectivos,
                }

            eval_started = time.perf_counter()
            aggregate, _, _ = evaluar_metodo(
                "als", scores, contexto, usuarios=usuarios, catalogo=catalogo,
                fsa=fsa, who=who, k=config["k"],
            )
            row["segundos_evaluacion"] = time.perf_counter() - eval_started
            for key in ("P@10", "R@10", "nDCG@10", "FSA@10", "WHO@10",
                        "Cobertura@10", "n_usuarios", "n_usuarios_sin_objetivos",
                        "n_objetivos_total", "min_objetivos_usuario",
                        "max_objetivos_usuario", "n_recomendaciones",
                        "n_recetas_recomendadas", "n_recetas_catalogo"):
                row[key] = aggregate[key]
            row["estado"] = "ejecutada"
            selection_key = (-float(row["nDCG@10"]), int(factores),
                             -float(regularizacion), int(alpha))
            if best_key is None or selection_key < best_key:
                best_key = selection_key
                best_factors = (uf.copy(), itf.copy())
            print(
                f"ALS factores={factores}, regularizacion={regularizacion}, alpha={alpha}: "
                f"nDCG@10={row['nDCG@10']:.12g}; "
                f"train={row['segundos_entrenamiento']:.2f}s, "
                f"eval={row['segundos_evaluacion']:.2f}s",
                flush=True,
            )
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:2000]
            print(f"ALS {factores}/{regularizacion}/{alpha} FALLÓ: {row['error']}", flush=True)
        finally:
            row["segundos_total"] = time.perf_counter() - started
            rows.append(row)
            model = scores = uf = itf = None

    result = pd.DataFrame(rows)
    if len(result) != 12 or result[["factores", "regularizacion", "alpha"]].drop_duplicates().shape[0] != 12:
        raise RuntimeError("La grilla no produjo sus doce filas únicas")
    failures = result["estado"].ne("ejecutada")
    if failures.any():
        result.to_csv(outputs["grilla_als_validacion"], index=False, encoding="utf-8", lineterminator="\n")
        raise RuntimeError(
            "Selección ALS incompleta: " + str(result.loc[failures, ["factores", "regularizacion", "alpha", "error"]]
                                                .to_dict("records"))
        )
    winner = min(
        rows,
        key=lambda row: (-float(row["nDCG@10"]), int(row["factores"]),
                         -float(row["regularizacion"]), int(row["alpha"])),
    )
    winner_mask = (
        result["factores"].eq(winner["factores"])
        & result["regularizacion"].eq(winner["regularizacion"])
        & result["alpha"].eq(winner["alpha"])
    )
    result.loc[winner_mask, "seleccionada"] = True

    grid_path = outputs["grilla_als_validacion"]
    factor_path = outputs["factores_als_validacion"]
    metadata_path = outputs["registro_als_validacion"]
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(grid_path, index=False, encoding="utf-8", lineterminator="\n")
    np.savez_compressed(
        factor_path, user_factors=best_factors[0], item_factors=best_factors[1],
        factores=int(winner["factores"]), regularizacion=float(winner["regularizacion"]),
        alpha=int(winner["alpha"]), iteraciones=int(winner["iteraciones"]),
        semilla=int(winner["semilla"]),
    )

    config["proyecto"]["etapa_actual"] = "04_seleccion_als_validacion"
    config["proyecto"]["estado"] = "als_seleccionado_validacion_bpr_pendiente"
    config["seleccion_pendiente"]["als"] = {
        "factores": int(winner["factores"]),
        "regularizacion": float(winner["regularizacion"]),
        "alpha": int(winner["alpha"]),
        "iteraciones": int(winner["iteraciones"]),
        "semilla": int(winner["semilla"]), "fase": "validacion",
        "regla": "nDCG@10 descendente; factores ascendente; regularización descendente; alpha ascendente",
    }
    config["seleccion_pendiente"]["ndcg_base_validacion_als"] = float(winner["nDCG@10"])
    config["operacion"]["entorno_probado"] = (
        f"CPython {platform.python_version()} Windows x64; implicit {version_implicit}; "
        "grilla ALS completa en validación; CPU ALS 1 hilo, BLAS 1 hilo"
    )
    config["als"]["politica_items_sin_soporte"]["observacion"] = policy_observation
    config_path = base / "config.json"
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    import importlib.metadata as metadata
    hash_keys = ("interacciones", "recetas", "manifest", "usuarios", "catalogo",
                 "particiones", "resumen_particiones")
    hashes = {routes[key]: sha256(ruta_local(base, routes[key])) for key in hash_keys}
    code_keys = ("funciones_recetas.py", "midterm_recetas_response_2.ipynb")
    versions = {name: metadata.version(name) for name in
                ("numpy", "pandas", "scipy", "implicit", "threadpoolctl")}
    info = {
        "etapa": "04_seleccion_als_validacion", "estado": "completa",
        "fase": "validacion", "commit_datos": config["datos"]["commit"],
        "sha256_config_final": sha256(config_path), "sha256_artefactos": {
            routes["grilla_als_validacion"]: sha256(grid_path),
            routes["factores_als_validacion"]: sha256(factor_path),
        },
        "sha256_entradas_y_split": hashes,
        "sha256_codigo": {key: sha256(base / key) for key in code_keys},
        "versiones": versions,
        "api_implicit": {
            "entrada_fit": "CSR: filas usuarios, columnas recetas",
            "factores": {"user_factors": list(best_factors[0].shape),
                         "item_factors": list(best_factors[1].shape)},
            "alpha_aplicaciones": 1,
            "uso_gpu": False, "hilos_als": hilos, "hilos_blas": hilos_blas,
            "hilos_blas_antes_de_limitar": blas_inicial,
        },
        "politica_items_sin_soporte": policy_observation,
        "combinaciones": 12,
        "tiempo_segundos_total": float(result["segundos_total"].sum()),
        "ganador": {key: winner[key] for key in
                    ("factores", "regularizacion", "alpha", "iteraciones", "semilla",
                     "nDCG@10", "segundos_entrenamiento", "segundos_evaluacion",
                     "segundos_total")},
        "ndcg_base_cero": bool(winner["nDCG@10"] == 0),
        "test_ejecutado": False,
        "fallos": [],
    }
    metadata_path.write_text(
        json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result, best_factors, info


def actualizar_bpr(P, Q, bias, u, i, j, *, lr, peso, regularizacion):
    """Ascenso de log-sigmoide; suma por lote desde una instantánea previa.

    np.add.at acumula todas las apariciones, incluso un ítem en ambos roles.
    La regularización es por participación, incluidos los dos sesgos.
    """
    pu, qi, qj = P[u].copy(), Q[i].copy(), Q[j].copy()
    bi, bj = bias[i].copy(), bias[j].copy()
    g = peso * expit(-(np.sum(pu * (qi - qj), axis=1) + bi - bj))
    np.add.at(P, u, lr * (g[:, None] * (qi - qj) - regularizacion * pu))
    np.add.at(Q, i, lr * (g[:, None] * pu - regularizacion * qi))
    np.add.at(Q, j, lr * (-g[:, None] * pu - regularizacion * qj))
    np.add.at(bias, i, lr * (g - regularizacion * bi))
    np.add.at(bias, j, lr * (-g - regularizacion * bj))


def muestrear_negativos_bpr(rng, u, vistos, *, intentos_negativos):
    """Uniforme inicial + hasta cinco remuestreos; no descarta residuales."""
    j = rng.integers(0, vistos.shape[1], len(u))
    iniciales = int(vistos[u, j].sum())
    remuestreados = 0
    for _ in range(intentos_negativos):
        invalid = vistos[u, j]
        if not invalid.any():
            break
        remuestreados += int(invalid.sum())
        j[invalid] = rng.integers(0, vistos.shape[1], int(invalid.sum()))
    return j, {"pares": len(u), "coincidencias_iniciales": iniciales,
               "extracciones_remuestreo": remuestreados,
               "coincidencias_residuales": int(vistos[u, j].sum())}


def muestrear_pares_nutricionales(rng, u, i, *, h, indptr, items_u):
    """Una positiva adicional del mismo usuario; empates descartados sin reintento."""
    n_pos = indptr[u + 1] - indptr[u]
    if (n_pos <= 0).any():
        raise ValueError("Usuario sin positivas para el par nutricional")
    other = items_u[indptr[u] + (rng.random(len(u)) * n_pos).astype(int)]
    healthier = np.where(h[i] >= h[other], i, other)
    less_healthy = np.where(h[i] >= h[other], other, i)
    different = h[healthier] > h[less_healthy]
    same = i == other
    stats = {"pares_nutricionales_propuestos": len(u),
             "pares_nutricionales_actualizados": int(different.sum()),
             "pares_nutricionales_descartados": int((~different).sum()),
             "pares_nutricionales_misma_receta": int(same.sum()),
             "pares_nutricionales_empate_distintos": int((~different & ~same).sum())}
    return healthier, less_healthy, different, stats


def entrenar_bpr(contexto, *, h=None, beta=0.0, factores, lr, regularizacion,
                 epocas, batch, semilla, intentos_negativos, init_std, progreso=False):
    """BPR/H-BPR compartido; lee exclusivamente train y seen de entrenamiento.

    La rama nutricional solo se activa con beta>0. Con beta=0 no se consume RNG
    nutricional ni se consulta h. Inicialización N(0,init_std), sesgo cero, suma.
    """
    vistos = np.asarray(contexto["seen"])
    if vistos.ndim != 2 or vistos.dtype != bool:
        raise ValueError("BPR requiere vistos booleanos explícitos usuario×receta")
    n_users, n_items = vistos.shape
    train = contexto["train"]
    csr = matriz_als_binaria(train, n_usuarios=n_users, n_recetas=n_items)
    if (csr != sp.csr_matrix(vistos, dtype=np.float32)).nnz:
        raise ValueError("Vistos BPR deben coincidir exactamente con train, sin holdouts")
    if not vistos.any(axis=1).all():
        raise ValueError("BPR requiere historial positivo por usuario conocido")
    if min(factores, batch, epocas) < 1 or intentos_negativos < 0 or beta < 0:
        raise ValueError("Parámetros BPR inválidos")
    r = np.random.default_rng(semilla)
    P = r.normal(0, init_std, (n_users, factores))
    Q = r.normal(0, init_std, (n_items, factores))
    bias = np.zeros(n_items, dtype=np.float64)
    inicializacion = {name: hashlib.sha256(a.tobytes()).hexdigest()
                      for name, a in (("P", P), ("Q", Q), ("bias", bias))}
    sin_soporte = ~vistos.any(axis=0)
    Q_inicial_sin_soporte = Q[sin_soporte].copy()
    negativos_por_item = np.zeros(n_items, dtype=np.int64)
    tu = train["user_idx"].to_numpy()
    ti = train["course_idx"].to_numpy()
    if beta > 0:
        h = np.asarray(h)
        if h.shape != (n_items,) or not np.isfinite(h).all() or ((h < 0) | (h > 1)).any():
            raise ValueError("H-BPR requiere h explícito alineado y finito en [0,1]")
        indptr = np.concatenate([[0], np.cumsum(np.bincount(tu, minlength=n_users))])
        items_u = ti[np.argsort(tu, kind="stable")]
    por_epoca = []
    traza_positivos, traza_negativos, traza_nutricional = (hashlib.sha256() for _ in range(3))
    nutritional_keys = ("pares_nutricionales_propuestos", "pares_nutricionales_actualizados",
                        "pares_nutricionales_descartados", "pares_nutricionales_misma_receta",
                        "pares_nutricionales_empate_distintos")
    for epoch in range(epocas):
        stats = {"epoca": epoch + 1, "pares": 0, "coincidencias_iniciales": 0,
                 "extracciones_remuestreo": 0, "coincidencias_residuales": 0}
        stats.update({key: 0 for key in nutritional_keys})
        perm = r.permutation(len(tu))
        for start in range(0, len(perm), batch):
            positions = perm[start:start + batch]
            traza_positivos.update(np.asarray(positions, dtype="<i8").tobytes())
            u, i = tu[positions], ti[positions]
            j, sampled = muestrear_negativos_bpr(
                r, u, vistos, intentos_negativos=intentos_negativos,
            )
            for key, value in sampled.items():
                stats[key] += value
            traza_negativos.update(np.asarray(j, dtype="<i8").tobytes())
            negativos_por_item += np.bincount(j, minlength=n_items)
            with np.errstate(over="raise", invalid="raise"):
                actualizar_bpr(P, Q, bias, u, i, j, lr=lr, peso=1.0,
                               regularizacion=regularizacion)
                if beta > 0:
                    healthier, less_healthy, different, nutritional = muestrear_pares_nutricionales(
                        r, u, i, h=h, indptr=indptr, items_u=items_u,
                    )
                    if not (vistos[u, healthier] & vistos[u, less_healthy]).all():
                        raise ValueError("El par nutricional no pertenece al historial interno del mismo usuario")
                    for key, value in nutritional.items():
                        stats[key] += value
                    traza_nutricional.update(np.asarray(np.column_stack((healthier, less_healthy)), dtype="<i8").tobytes())
                    actualizar_bpr(P, Q, bias, u[different], healthier[different],
                                   less_healthy[different], lr=lr, peso=beta, regularizacion=0.0)
        if not all(np.isfinite(a).all() for a in (P, Q, bias)):
            raise FloatingPointError(f"BPR produjo parámetros no finitos en época {epoch+1}")
        por_epoca.append(stats)
        if progreso and (epoch + 1) % 10 == 0:
            print(f"BPR/H-BPR beta={beta}, lr={lr}, reg={regularizacion}: época {epoch+1}/{epocas}; "
                  f"residuales={sum(x['coincidencias_residuales'] for x in por_epoca)}, "
                  f"pares nutricionales descartados={sum(x['pares_nutricionales_descartados'] for x in por_epoca)}", flush=True)
    incidencias = {key: sum(x[key] for x in por_epoca) for key in
                   ("pares", "coincidencias_iniciales", "extracciones_remuestreo", "coincidencias_residuales",
                    *nutritional_keys)}
    incidencias.update({
        "items_sin_soporte": int(sin_soporte.sum()),
        "negativos_sin_soporte": int(negativos_por_item[sin_soporte].sum()),
        "items_sin_soporte_muestreados": int(np.count_nonzero(negativos_por_item[sin_soporte])),
        "items_sin_soporte_factor_modificado": int(np.any(Q[sin_soporte] != Q_inicial_sin_soporte, axis=1).sum()),
        "items_sin_soporte_sesgo_modificado": int(np.count_nonzero(bias[sin_soporte])),
    })
    return {"P": P, "Q": Q, "bias": bias, "incidencias": incidencias,
            "muestreo_por_epoca": por_epoca, "sha256_inicializacion": inicializacion,
            "sha256_secuencia": {"positivos": traza_positivos.hexdigest(),
                                  "negativos": traza_negativos.hexdigest(),
                                  "pares_nutricionales": traza_nutricional.hexdigest()}}


def puntajes_bpr(modelo, *, hilos_blas):
    """Scores nativos de todo el catálogo; no recibe objetivos ni filtra soporte."""
    P, Q, bias = (np.asarray(modelo[key]) for key in ("P", "Q", "bias"))
    if P.ndim != 2 or Q.ndim != 2 or P.shape[1] != Q.shape[1] or bias.shape != (len(Q),):
        raise ValueError("Factores/sesgos BPR con dimensiones incompatibles")
    if not all(np.isfinite(a).all() for a in (P, Q, bias)):
        raise FloatingPointError("Parámetros BPR no finitos")
    with threadpool_limits(limits=hilos_blas, user_api="blas"):
        scores = P @ Q.T + bias[None, :]
    if not np.isfinite(scores).all():
        raise FloatingPointError("Scores BPR no finitos")
    return scores


def seleccionar_bpr_validacion(base, config, contexto, *, usuarios, catalogo, fsa, who):
    """Etapa 05: seis ajustes NumPy independientes, beta=0, solo validación."""
    from zoneinfo import ZoneInfo

    base = Path(base).resolve()
    queue_path = base / "registros/estado_cola_05_12.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    if (queue["bloqueada"] or any(queue["etapas"][f"{n:02}"]["estado"] != "completado"
                                  for n in range(1, 5))
            or queue["etapas"]["05"]["estado"] != "en_curso"):
        raise RuntimeError("El control de cola no autoriza ejecutar 05")
    if contexto["fase"] != "validacion":
        raise ValueError("La selección BPR solo admite validación")
    if config["seleccion_pendiente"]["bpr"] is not None:
        raise ValueError("BPR ya fue seleccionado; no repetir la grilla")
    grid = config["bpr"]["grilla"]
    if grid != {"lr": [0.005, 0.01, 0.05], "regularizacion": [0.001, 0.01]}:
        raise ValueError("La grilla BPR difiere de las seis combinaciones fijadas")
    fixed = config["bpr"]["fijos"]
    for key, value in {"factores": 64, "init_media": 0, "init_std": 0.1,
                       "sesgo_inicial": 0, "batch": 1024, "epocas": 40,
                       "semilla": 42, "intentos_negativos": 5}.items():
        if fixed[key] != value:
            raise ValueError(f"Parámetro fijo BPR incorrecto: {key}")
    review_path = base / "registros/revision_bpr_etapa05.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    if review["comprobacion_previa"]["estado"] != "verificado":
        raise RuntimeError("Faltan comprobaciones numéricas BPR previas")
    hashes_inputs = verificar_entradas(base, config)
    split_report = json.loads(ruta_local(base, config["rutas"]["validacion_datos_particiones"]).read_text(encoding="utf-8"))
    hashes_split = split_report["sha256_particiones"]
    for relative, digest in hashes_split.items():
        if sha256(ruta_local(base, relative)) != digest:
            raise ValueError("Split incompatible: " + relative)
    routes = config["rutas"]
    output_keys = ("grilla_bpr_validacion", "factores_bpr_validacion", "registro_bpr_validacion",
                   "metricas_bpr_validacion", "recomendaciones_bpr_validacion")
    outputs = {key: ruta_local(base, routes[key]) for key in output_keys}
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("Hay artefactos BPR previos; no se sobrescriben automáticamente")
    config_before = sha256(base / "config.json")
    n_users, n_items = contexto["seen"].shape
    # El entrenador no recibe rel/n_rel ni las interacciones del holdout.
    training_context = {"train": contexto["train"], "seen": contexto["seen"]}
    rows, audits = [], []
    best_key, best_model, best_individual, best_recs = None, None, None, None
    for lr in grid["lr"]:
        for reg in grid["regularizacion"]:
            row = {"fase": "validacion", "metodo": "bpr", "lr": lr,
                   "regularizacion": reg, "factores": fixed["factores"],
                   "batch": fixed["batch"], "epocas": fixed["epocas"],
                   "semilla": fixed["semilla"], "init_media": 0, "init_std": fixed["init_std"],
                   "sesgo_inicial": 0, "beta": 0, "intentos_negativos": fixed["intentos_negativos"],
                   "estado": "fallida", "seleccionada": False, "error": None,
                   "segundos_entrenamiento": None, "segundos_puntuacion": None,
                   "segundos_evaluacion": None}
            started = time.perf_counter()
            model = scores = individual = recs = None
            try:
                fit_started = time.perf_counter()
                model = entrenar_bpr(
                    training_context, beta=0.0, factores=fixed["factores"], lr=lr,
                    regularizacion=reg, epocas=fixed["epocas"], batch=fixed["batch"],
                    semilla=fixed["semilla"], intentos_negativos=fixed["intentos_negativos"],
                    init_std=fixed["init_std"], progreso=True,
                )
                row["segundos_entrenamiento"] = time.perf_counter() - fit_started
                score_started = time.perf_counter()
                scores = puntajes_bpr(model, hilos_blas=config["operacion"]["hilos_blas"])
                if scores.shape != (n_users, n_items):
                    raise ValueError("Scores BPR no alineados con dimensiones completas")
                row["segundos_puntuacion"] = time.perf_counter() - score_started
                eval_started = time.perf_counter()
                aggregate, individual, recs = evaluar_metodo(
                    "bpr", scores, contexto, usuarios=usuarios, catalogo=catalogo,
                    fsa=fsa, who=who, k=config["k"],
                )
                row["segundos_evaluacion"] = time.perf_counter() - eval_started
                row.update({key: value for key, value in aggregate.items()
                            if key not in ("fase", "metodo", "etiqueta")})
                row.update(model["incidencias"])
                row["estado"] = "ejecutada"
                audits.append({"lr": lr, "regularizacion": reg,
                               "sha256_inicializacion": model["sha256_inicializacion"],
                               "incidencias": model["incidencias"],
                               "muestreo_por_epoca": model["muestreo_por_epoca"]})
                key = (-float(row["nDCG@10"]), -float(reg), float(lr))
                if best_key is None or key < best_key:
                    best_key, best_model = key, model
                    best_individual, best_recs = individual, recs
                print(f"BPR lr={lr}, reg={reg}: nDCG@10={row['nDCG@10']:.12g}; "
                      f"residuales={row['coincidencias_residuales']}", flush=True)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                print(f"BPR lr={lr}, reg={reg} FALLÓ: {row['error']}", flush=True)
            finally:
                row["segundos_total"] = time.perf_counter() - started
                rows.append(row)
                model = scores = individual = recs = None
    result = pd.DataFrame(rows)
    failed = result["estado"].ne("ejecutada").any()
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    if failed:
        result.to_csv(outputs["grilla_bpr_validacion"], index=False, lineterminator="\n")
        reason = "No se completaron seis candidatas BPR: " + str(result.loc[result.estado.ne("ejecutada"), ["lr", "regularizacion", "error"]].to_dict("records"))
        queue["bloqueada"] = True
        now = datetime.now(ZoneInfo("America/Santiago")).isoformat()
        if queue["primer_bloqueo"] is None:
            queue["primer_bloqueo"] = {"etapa": "05", "motivo": reason, "fecha": now}
        queue["etapas"]["05"] = {"estado": "fallido", "motivo": reason, "fecha": now,
                                  "evidencia": [routes["grilla_bpr_validacion"]]}
        queue_path.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(reason)
    if len(rows) != 6 or len({json.dumps(a["sha256_inicializacion"], sort_keys=True) for a in audits}) != 1:
        raise RuntimeError("No hay seis inicializaciones BPR idénticas")
    winner = min(rows, key=lambda r: (-float(r["nDCG@10"]), -float(r["regularizacion"]), float(r["lr"])))
    mask = result.lr.eq(winner["lr"]) & result.regularizacion.eq(winner["regularizacion"])
    result.loc[mask, "seleccionada"] = True
    result.to_csv(outputs["grilla_bpr_validacion"], index=False, lineterminator="\n")
    np.savez_compressed(outputs["factores_bpr_validacion"],
                        P=best_model["P"], Q=best_model["Q"], bias=best_model["bias"],
                        lr=winner["lr"], regularizacion=winner["regularizacion"], beta=0,
                        factores=64, semilla=42, epocas=40, batch=1024)
    best_individual.to_csv(outputs["metricas_bpr_validacion"], index=False, lineterminator="\n")
    best_recs.to_csv(outputs["recomendaciones_bpr_validacion"], index=False, lineterminator="\n")
    config["seleccion_pendiente"]["bpr"] = {
        "lr": winner["lr"], "regularizacion": winner["regularizacion"],
        **fixed, "beta": 0, "fase": "validacion",
        "regla": "nDCG@10 descendente; regularización descendente; lr ascendente",
    }
    config["seleccion_pendiente"]["ndcg_base_validacion_bpr"] = float(winner["nDCG@10"])
    config["seleccion_pendiente"]["estado"] = "modelos_seleccionados_reordenamientos_pendientes"
    config["proyecto"].update(etapa_actual="05_seleccion_bpr_validacion",
                              estado="als_bpr_seleccionados_solo_validacion")
    config["operacion"]["entorno_probado"] += "; grilla BPR NumPy completa solo validación"
    (base / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    artifacts = {routes[k]: sha256(outputs[k]) for k in output_keys if k != "registro_bpr_validacion"}
    code_paths = ("funciones_recetas.py", "comprobaciones_bpr.py", "midterm_recetas_response_2.ipynb")
    info = {"etapa": "05_seleccion_bpr_validacion", "estado": "completa", "fase": "validacion",
            "fecha": datetime.now(ZoneInfo("America/Santiago")).isoformat(),
            "commit": config["datos"]["commit"], "python": platform.python_version(),
            "versiones": {n: importlib.metadata.version(n) for n in ("numpy", "pandas", "scipy", "threadpoolctl")},
            "sha256_config_antes": config_before, "sha256_config_cierre": sha256(base / "config.json"),
            "sha256_entradas": hashes_inputs, "sha256_particiones": hashes_split,
            "sha256_codigo": {p: sha256(base / p) for p in code_paths},
            "sha256_artefactos": artifacts, "sha256_revision_previa": sha256(review_path),
            "comprobaciones_previas": review["comprobacion_previa"], "corridas": audits,
            "seleccion": config["seleccion_pendiente"]["bpr"],
            "ndcg_base_validacion": float(winner["nDCG@10"]),
            "tiempo_segundos_total": float(result.segundos_total.sum()),
            "modelo_forma": {k: list(best_model[k].shape) for k in ("P", "Q", "bias")},
            "hilos_blas_puntuacion": config["operacion"]["hilos_blas"],
            "politica_sin_soporte": config["bpr"]["politica_items_sin_soporte"],
            "beta": 0, "h_bpr_entrenado": False, "test_ejecutado": False, "fallos": []}
    outputs["registro_bpr_validacion"].write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    registrar_ejecucion(base, config, etapa="05_seleccion_bpr_validacion", fase="validacion",
                       hashes=hashes_inputs,
                       decisiones=[review["correccion"], review["muestreo"], review["politica_sin_soporte"],
                                   "Seis candidatas completas; selección por precisión completa; beta=0; sin test."],
                       comprobaciones=info)
    return result, info


def verificar_cierre_bpr(base, config):
    """Coteja salidas completas y cierra 05; no vuelve a ajustar ningún modelo."""
    from zoneinfo import ZoneInfo

    base = Path(base).resolve()
    queue_path = base / "registros/estado_cola_05_12.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    if queue["bloqueada"]:
        raise RuntimeError("La cola está bloqueada; requiere reparación y reanudación explícitas")
    now = datetime.now(ZoneInfo("America/Santiago")).isoformat()
    routes = config["rutas"]
    try:
        info = json.loads(ruta_local(base, routes["registro_bpr_validacion"]).read_text(encoding="utf-8"))
        if info["estado"] != "completa" or info["fallos"] or info["test_ejecutado"] or info["h_bpr_entrenado"]:
            raise ValueError("El registro BPR no acredita cierre completo solo en validación")
        for group in ("sha256_entradas", "sha256_particiones", "sha256_artefactos"):
            for relative, digest in info[group].items():
                if sha256(ruta_local(base, relative)) != digest:
                    raise ValueError("Hash incompatible: " + relative)
        grid = pd.read_csv(ruta_local(base, routes["grilla_bpr_validacion"]), float_precision="round_trip")
        if (len(grid) != 6 or not grid.estado.eq("ejecutada").all()
                or grid.seleccionada.sum() != 1 or not grid.fase.eq("validacion").all()):
            raise ValueError("La grilla no tiene seis candidatas completas y una seleccionada")
        if set(zip(grid.lr, grid.regularizacion)) != {(lr, reg) for lr in (.005, .01, .05) for reg in (.001, .01)}:
            raise ValueError("Grilla BPR distinta del protocolo")
        if not np.isfinite(grid[config["metricas"]["principales"]].to_numpy()).all():
            raise ValueError("Métricas de grilla no finitas")
        if not (grid.n_usuarios.eq(1575).all() and grid.n_objetivos_total.eq(24179).all()
                and grid.n_recomendaciones.eq(15750).all() and grid.n_recetas_catalogo.eq(7280).all()):
            raise ValueError("Población o denominadores BPR incorrectos")
        winner = min(grid.to_dict("records"), key=lambda r: (-r["nDCG@10"], -r["regularizacion"], r["lr"]))
        selected = grid.loc[grid.seleccionada].iloc[0]
        expected = config["seleccion_pendiente"]["bpr"]
        if any(winner[k] != selected[k] or winner[k] != expected[k] for k in ("lr", "regularizacion")):
            raise ValueError("Ganador incompatible con la regla de selección")
        if winner["nDCG@10"] != config["seleccion_pendiente"]["ndcg_base_validacion_bpr"]:
            raise ValueError("nDCG base no coincide")
        if winner["nDCG@10"] == 0:
            raise ValueError("nDCG base BPR cero: revisar circuito antes de cerrar")
        with np.load(ruta_local(base, routes["factores_bpr_validacion"]), allow_pickle=False) as z:
            for key, shape in (("P", (1575, 64)), ("Q", (7280, 64)), ("bias", (7280,))):
                if z[key].shape != shape or not np.isfinite(z[key]).all():
                    raise ValueError("Parámetros guardados BPR inválidos: " + key)
        for run in info["corridas"]:
            epochs = run["muestreo_por_epoca"]
            if len(epochs) != 40 or any(e["pares"] != 96734 for e in epochs):
                raise ValueError("Recorrido por época incompleto")
            if sum(e["coincidencias_residuales"] for e in epochs) != run["incidencias"]["coincidencias_residuales"]:
                raise ValueError("Conteos de muestreo incoherentes")
        checks = ["Seis corridas completas, seis métricas finitas y ganador por precisión completa.",
                  "1575 usuarios, 24179 objetivos, 15750 posiciones por configuración y catálogo 7280.",
                  "Cuarenta recorridos completos de train_interno por candidata; incidencias por época trazadas.",
                  "Factores/sesgos guardados finitos y alineados; hashes de datos, split y salidas verificados.",
                  "Comprobaciones pequeñas previas de actualización, acumulación y reproducibilidad aprobadas; sin H-BPR ni test."]
        evidence = [routes[k] for k in ("grilla_bpr_validacion", "factores_bpr_validacion", "registro_bpr_validacion",
                                        "metricas_bpr_validacion", "recomendaciones_bpr_validacion")]
        evidence += ["registros/revision_bpr_etapa05.json", "registros/ejecuciones.jsonl", "README.md"]
        if queue["etapas"]["05"]["estado"] != "completado":
            queue["etapas"]["05"] = {"estado": "completado", "motivo": "Criterios de cierre BPR verificados.",
                                      "fecha": now, "evidencia": evidence, "verificaciones": checks}
        queue_path.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"estado": "verificado", "comprobaciones": checks}
    except Exception as exc:
        reason = f"Cierre 05 incompleto: {type(exc).__name__}: {exc}"
        queue["bloqueada"] = True
        if queue["primer_bloqueo"] is None:
            queue["primer_bloqueo"] = {"etapa": "05", "motivo": reason, "fecha": now}
        queue["etapas"]["05"] = {"estado": "incompleto", "motivo": reason, "fecha": now,
                                  "evidencia": [routes["registro_bpr_validacion"]]}
        queue_path.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
