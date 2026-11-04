"""Descarga opcional de insumos mínimos de MealRec+H con commit fijo.

Adaptado del descargador de la propuesta. Nunca usa main ni ejecuta código
externo. Los ZIP se verifican y procesan en un temporal dentro de Entrega;
solo se conservan las columnas necesarias, sin reseñas, ni ZIP grandes.
No reemplaza entradas activas ni los mapas importados.
"""
from __future__ import annotations
import hashlib
import json
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "preparacion_datos" / "insumos"
COMMIT = "8bd7d7d7effb505be4a7d2074b28abad802fe0f7"
REPO = "WUT-IDEA/MealRecPlus"
COLUMNS = ["course_id", "course_name", "category", "ingredients", "nutritions", "tags"]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(url, destination):
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "MealRecH-course-analysis"})
            with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    source = json.loads((ROOT / "datos/origen/manifest.json").read_text(encoding="utf-8"))
    if not source["commit"] == config["datos"]["commit"] == COMMIT:
        raise ValueError("El commit debe ser el fijado para esta entrega")
    entries = {entry["path"]: entry for entry in source["files"]}
    # Los dos mapas locales ya provienen del commit y no se reemplazan.
    for filename in ("user2index.txt", "course2index.txt"):
        if sha256(ROOT / "datos/origen" / filename) != entries[f"meta_data/{filename}"]["sha256"]:
            raise ValueError(f"Mapa local distinto: {filename}")
    with tempfile.TemporaryDirectory(prefix="_descarga_", dir=ROOT / "preparacion_datos") as directory:
        temporary = Path(directory)
        generated = []
        for relative in ("meta_data/course.zip", "meta_data/user_course.zip", "healthiness/course_fsa.txt", "healthiness/course_who.txt"):
            entry = entries[relative]
            path = temporary / Path(relative).name
            quoted = urllib.parse.quote(entry["source_path"], safe="/")
            url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{quoted}"
            print(f"Descargando {relative} del commit {COMMIT}", flush=True)
            fetch(url, path)
            with path.open("rb") as handle:
                lfs = handle.read(64).startswith(b"version https://git-lfs.github.com/spec/v1")
            if lfs:
                fetch(f"https://media.githubusercontent.com/media/{REPO}/{COMMIT}/{quoted}", path)
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"SHA256 distinto del manifiesto: {relative}")
            if path.suffix == ".zip":
                basename = "course.csv" if relative == "meta_data/course.zip" else "user_course.csv"
                with zipfile.ZipFile(path) as archive:
                    names = [name for name in archive.namelist() if Path(name).name == basename and not name.startswith("__MACOSX")]
                    if len(names) != 1:
                        raise ValueError(f"Miembro CSV ambiguo en {relative}")
                    output = temporary / ("course_sin_resenas.csv" if basename == "course.csv" else basename)
                    with archive.open(names[0]) as handle:
                        if basename == "course.csv":
                            pd.read_csv(handle, usecols=COLUMNS).to_csv(output, index=False, encoding="utf-8-sig")
                        else:
                            with output.open("wb") as destination:
                                shutil.copyfileobj(handle, destination)
                generated.append(output)
            else:
                generated.append(path)
        # Preparar todo antes de escribir. Una copia distinta requiere revisión.
        for path in generated:
            destination = TARGET / path.name
            if destination.exists() and sha256(destination) != sha256(path):
                raise ValueError(f"Insumo local distinto: {path.name}; no se sobrescribe")
        TARGET.mkdir(parents=True, exist_ok=True)
        for path in generated:
            destination = TARGET / path.name
            if not destination.exists():
                shutil.copyfile(path, destination)
        manifest = {"commit": COMMIT, "descripcion": "Insumos mínimos, sin reseñas ni ZIP; descarga explícita verificada contra datos/origen/manifest.json.",
                    "files": [{"path":path.name,"bytes":path.stat().st_size,"sha256":sha256(path)} for path in generated]}
        (TARGET / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Insumos mínimos disponibles. Ejecute analizar_mealrec.py solo si desea regenerar los dos CSV.")


if __name__ == "__main__":
    main()
