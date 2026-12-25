#!/usr/bin/env python3
"""Puts list.json and models/*.json together in one models.json, the file that apps read.

    build.py <models.json to write> [published models.json]

With the published file it also checks that a change is allowed: a higher version, and no other content for an id that
is already in use. Whether the models are good says model-check.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def number(version):
    if not re.fullmatch(r"\d+(\.\d+)+", version):
        sys.exit(f"not a version: {version}")
    return [int(n) for n in version.split(".")]


def build():
    release = json.loads((HERE / "list.json").read_text())
    number(release["version"])
    ids = release["models"]
    there = {p.stem for p in (HERE / "models").glob("*.json")}
    if set(ids) != there or len(ids) != len(there):
        sys.exit(f"list.json and models/ differ: {sorted(set(ids) ^ there) or 'a model is there twice'}")
    models = []
    for id in ids:
        model = json.loads((HERE / "models" / f"{id}.json").read_text())
        if model["id"] != id:
            sys.exit(f"models/{id}.json is about {model['id']}")
        if not model.get("licence") or not model.get("source", "").startswith("https://"):
            sys.exit(f"{id} does not say its licence and source")
        models.append(model)
    return {**release, "models": models}


def compare(new, old):
    if new == old:
        return
    if number(new["version"]) <= number(old["version"]):
        sys.exit(f"{old['version']} is published: raise the version in list.json")
    before = {m["id"]: m for m in old["models"]}
    now = {m["id"]: m for m in new["models"]}
    for id, model in before.items():
        if id not in now:
            sys.exit(f"{id} is in use: set \"retired\": true instead of removing it")
        if any(model[key] != now[id][key] for key in ("files", "family")):
            sys.exit(f"{id} is in use: other files need another id")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    release = build()
    if len(sys.argv) == 3:
        compare(release, json.loads(Path(sys.argv[2]).read_text()))
    Path(sys.argv[1]).write_text(json.dumps(release, ensure_ascii=False, indent=1) + "\n")
    print(f"{sys.argv[1]}: version {release['version']}, {len(release['languages'])} languages, {len(release['models'])} models")
