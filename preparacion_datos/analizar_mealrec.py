"""Regenera solamente los dos CSV de entrada, sin informes ni experimentos.

Adaptación local del analizador de la propuesta: conserva parse_nutrition y sus
criterios. Insumos mínimos locales; salida separada en datos/regenerados.
Ejecutar opcionalmente desde Entrega: python preparacion_datos/analizar_mealrec.py
"""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "preparacion_datos" / "insumos"
ORIGIN = ROOT / "datos" / "origen"
OUTPUT = ROOT / "datos" / "regenerados"
CHECKS: list[dict] = []

CORE = {
    "calories": ("Energía", "kcal"), "fat": ("Grasa total", "g"),
    "saturatedFat": ("Grasa saturada", "g"), "sodium": ("Sodio", "mg"),
    "carbohydrates": ("Carbohidratos", "g"), "fiber": ("Fibra", "g"),
    "sugars": ("Azúcares", "g"), "protein": ("Proteína", "g"),
}

def check(name: str, condition: bool, detail: str) -> None:
    CHECKS.append({"comprobacion": name, "correcto": bool(condition), "detalle": detail})
    if not condition:
        raise ValueError(f"{name}: {detail}")

def pairs(path: Path, names: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None, names=names, dtype="int64")

def parse_nutrition(recipes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    objects = []
    for row in recipes[["course_id", "nutritions"]].itertuples(index=False):
        try:
            obj = ast.literal_eval(row.nutritions)
        except (SyntaxError, ValueError, TypeError) as exc:
            raise ValueError(f"No se puede interpretar nutritions de receta {row.course_id}") from exc
        if not isinstance(obj, dict) or not all(isinstance(value, dict) for value in obj.values()):
            raise ValueError(f"Estructura nutricional inesperada: {row.course_id}")
        objects.append(obj)
    check("Parseo seguro de nutrición", len(objects) == len(recipes), "ast.literal_eval, sin eval ni ejecución de texto")
    amount = pd.DataFrame([{key: value.get("amount") for key, value in obj.items()} for obj in objects]).apply(pd.to_numeric, errors="coerce")
    complete = pd.DataFrame([{key: value.get("hasCompleteData") is True for key, value in obj.items()} for obj in objects]).fillna(False).astype(bool)
    units = pd.DataFrame([{key: value.get("unit") for key, value in obj.items()} for obj in objects])
    summary = []
    clean = pd.DataFrame(index=recipes.index)
    usable = pd.DataFrame(index=recipes.index)
    for key in sorted(amount):
        known_units = sorted(units[key].dropna().unique())
        expected_unit = CORE[key][1] if key in CORE else (known_units[0] if len(known_units) == 1 else None)
        numeric_ok = amount[key].notna() & np.isfinite(amount[key]) & amount[key].ge(0)
        valid = numeric_ok & complete[key] & units[key].eq(expected_unit)
        clean[key] = amount[key].where(valid)
        usable[key] = valid
        series = clean[key].dropna()
        summary.append({"nutriente": key, "nombre": CORE.get(key, (key, ""))[0], "unidad": expected_unit,
                        "n_total": len(recipes), "n_utilizable": int(valid.sum()),
                        "pct_utilizable": 100 * valid.mean(), "n_declarado_incompleto": int((~complete[key]).sum()),
                        "n_sin_cantidad": int(amount[key].isna().sum()), "n_sin_unidad": int(units[key].isna().sum()),
                        "n_cantidad_negativa": int(amount[key].lt(0).sum()), "n_ceros_completos": int(series.eq(0).sum()),
                        "media": series.mean(), "desv_estandar": series.std(), "min": series.min(),
                        "q25": series.quantile(.25), "mediana": series.median(), "q75": series.quantile(.75),
                        "p95": series.quantile(.95), "p99": series.quantile(.99), "max": series.max()})
    recipes["nutricion_completa_8"] = usable[list(CORE)].all(axis=1)
    recipes["nutricion_completa_fsa"] = usable[["fat", "saturatedFat", "sodium", "sugars"]].all(axis=1)
    # No convertir datos incompletos en cero: a menudo contienen cantidades
    # positivas estimadas. Se mantienen los originales y se enmascaran aquí.
    for key in CORE:
        recipes[key] = clean[key]
        recipes[f"{key}_utilizable"] = usable[key]
        recipes[f"{key}_cantidad_original"] = amount[key]
        recipes[f"{key}_declarado_completo"] = complete[key]
    return recipes, clean, pd.DataFrame(summary)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    # No se actualizan el manifiesto importado ni los CSV activos.
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    source = json.loads((ORIGIN / "manifest.json").read_text(encoding="utf-8"))
    inputs = json.loads((INPUT / "manifest.json").read_text(encoding="utf-8"))
    if not source["commit"] == inputs["commit"] == config["datos"]["commit"] == "8bd7d7d7effb505be4a7d2074b28abad802fe0f7":
        raise ValueError("El commit debe ser el fijado para esta entrega")
    for entry in inputs["files"]:
        check(f"SHA256 {entry['path']}", digest(INPUT / entry["path"]) == entry["sha256"], "Insumo mínimo verificado")
    for filename in ("user2index.txt", "course2index.txt"):
        expected = next(entry["sha256"] for entry in source["files"] if entry["path"] == f"meta_data/{filename}")
        check(f"SHA256 {filename}", digest(ORIGIN / filename) == expected, "Mapa alineado al commit")
    users = pairs(ORIGIN / "user2index.txt", ["user_id", "user_idx"])
    items = pairs(ORIGIN / "course2index.txt", ["course_id", "course_idx"])
    recipes = pd.read_csv(INPUT / "course_sin_resenas.csv")
    interactions = pd.read_csv(INPUT / "user_course.csv")
    for mapping, identifier, index in ((users, "user_id", "user_idx"), (items, "course_id", "course_idx")):
        check(f"Mapa {identifier}", mapping[identifier].is_unique and mapping[index].is_unique
              and set(mapping[index]) == set(range(len(mapping))), "IDs e índices únicos y contiguos")
    check("Catálogo completo", recipes.course_id.is_unique and set(recipes.course_id) == set(items.course_id), "Mismos IDs que el mapa")
    check("Usuarios", set(interactions.user_id) == set(users.user_id), "Mismos IDs que el mapa")
    check("Recetas referenciadas", set(interactions.course_id) == set(items.course_id), "Todas en el catálogo")
    check("Pares únicos", not interactions.duplicated(["user_id", "course_id"]).any(), "Sin duplicados")
    check("Señal positiva", interactions.rating.isin([4, 5]).all(), "Ratings 4/5")
    recipes = recipes.merge(items, on="course_id", validate="one_to_one").sort_values("course_idx").reset_index(drop=True)
    interactions = interactions.merge(users, on="user_id", validate="many_to_one").merge(items, on="course_id", validate="many_to_one")
    interactions["fecha"] = pd.to_datetime(interactions.dateLastModified.astype("string").str.strip(), format="mixed", errors="raise")
    check("Fechas", interactions.fecha.notna().all(), "Sin fechas ausentes")
    for score, limits in (("fsa", (4, 12)), ("who", (0, 7))):
        values = np.loadtxt(INPUT / f"course_{score}.txt")
        check(f"Puntaje {score}", len(values) == len(items) and np.isfinite(values).all()
              and ((values >= limits[0]) & (values <= limits[1])).all(), "Alineado y dentro de rango")
        recipes[score] = values[recipes.course_idx]
    recipes, _, _ = parse_nutrition(recipes)
    counts = interactions.groupby("course_id").size()
    recipes["n_interacciones"] = recipes.course_id.map(counts).fillna(0).astype(int)
    # n_interacciones describe el dataset completo: nunca usar como predictor.
    columns = ["course_id", "course_idx", "course_name", "category", "ingredients", "tags", "fsa", "who", "n_interacciones",
               "nutricion_completa_8", "nutricion_completa_fsa"] + [col for col in recipes if any(col == key or col.startswith(key + "_") for key in CORE)]
    outputs = {"recetas_analisis.csv": recipes[columns],
               "interacciones_analisis.csv": interactions[["user_id", "user_idx", "course_id", "course_idx", "rating", "fecha"]]}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, frame in outputs.items():
        target = OUTPUT / filename
        frame.to_csv(target, index=False, encoding="utf-8-sig")
        active = ROOT / "datos" / filename
        pd.testing.assert_frame_equal(pd.read_csv(active), pd.read_csv(target))
        print(f"{filename}: {len(frame)} filas; igualdad de contenido con entrada activa; SHA256={digest(target)}")
    print("Regeneración local terminada. CSV activos y procedencia sin modificar; no se entrenó ni evaluó.")


if __name__ == "__main__":
    main()
