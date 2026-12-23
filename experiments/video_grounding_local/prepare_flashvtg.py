"""Install the pinned FlashVTG release in ignored local model directories."""

import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mini_agent.video.visual_backend import (CLIP_SHA, DEFAULT_PYTHON, DEPS, FLASH, FLASH_COMMIT,
    FLASH_SHA, FLASH_SRC, HERO_COMMIT, HERO_SRC, OPT_SHA, ROOT, SLOWFAST_SHA, sha256)

ZIP_URL = ("https://www.dropbox.com/scl/fo/5p45sbdyw66dyd7uerqlu/ADa-udzNY7qINE72gU17ktQ"
           "?rlkey=x9vtaf6vseenja6yz4h9faycb&dl=1")
ZIP_SHA = "3d1bcdc1c97af1a9f8365239e02d068c83ca3e82fe9900dff1692ba42e9b19b8"
SF_URL = "https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400/SLOWFAST_8x8_R50.pkl"


def write_verified(path, source, expected):
    temp = path.with_suffix(path.suffix + ".part")
    try:
        with temp.open("wb") as target:
            shutil.copyfileobj(source, target)
        if sha256(temp) != expected:
            raise ValueError(f"Wrong SHA-256 for {path.name}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fetch(path, url, expected):
    if path.is_file() and sha256(path) == expected:
        return
    with urllib.request.urlopen(url, timeout=90) as source:
        write_verified(path, source, expected)


def checkout(path, url, commit):
    if not path.exists():
        subprocess.run(["git", "clone", url, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", commit], check=True)
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise ValueError(f"Unexpected checkout at {path}: {head}; existing files were left alone")


def prepare():
    if not DEFAULT_PYTHON.is_file() or not (ROOT / "ViT-B-32.pt").is_file():
        raise SystemExit("Install the existing local CLIP model environment with prepare_models.py first.")
    if sha256(ROOT / "ViT-B-32.pt") != CLIP_SHA:
        raise SystemExit("The existing CLIP weights do not match the OpenAI ViT-B/32 release.")
    FLASH.mkdir(parents=True, exist_ok=True)
    archive = FLASH / "official.zip"
    assets = [("model_best.ckpt", FLASH_SHA), ("opt.json", OPT_SHA)]
    missing = [(name, digest) for name, digest in assets
               if not (FLASH / name).is_file() or sha256(FLASH / name) != digest]
    if missing:
        fetch(archive, ZIP_URL, ZIP_SHA)
        with zipfile.ZipFile(archive) as release:
            for name, expected in missing:
                with release.open(name) as source:
                    write_verified(FLASH / name, source, expected)
    fetch(FLASH / "SLOWFAST_8x8_R50.pkl", SF_URL, SLOWFAST_SHA)
    checkout(FLASH_SRC, "https://github.com/Zhuo-Cao/FlashVTG.git", FLASH_COMMIT)
    checkout(HERO_SRC, "https://github.com/linjieli222/HERO_Video_Feature_Extractor.git", HERO_COMMIT)
    # The pinned HERO module eagerly imports Detectron2 for the unused AVA
    # detection head. The Kinetics classification backbone never uses ROIAlign.
    path = HERO_SRC / "slowfast/slowfast/models/head_helper.py"
    old = "from detectron2.layers import ROIAlign"
    new = "from torchvision.ops import RoIAlign as ROIAlign"
    code = path.read_text(encoding="utf-8")
    if new not in code:
        if code.count(old) != 1:
            raise ValueError(f"Unexpected HERO source: {path}")
        path.write_text(code.replace(old, new), encoding="utf-8")
    packages = ["nncore==0.4.2", "fvcore==0.1.5.post20221221", "yacs==0.1.8",
                "iopath==0.1.10", "portalocker==3.1.1", "tabulate==0.9.0", "termcolor==2.4.0",
                "jsonlines==4.0.0", "attrs==25.4.0", "simplejson==3.20.2", "PyYAML==6.0.3", "joblib==1.5.3"]
    if os.name == "nt":
        packages.append("pywin32==311")
    subprocess.run([str(DEFAULT_PYTHON), "-m", "pip", "install", "--disable-pip-version-check",
                    "--target", str(DEPS), "--no-deps", *packages], check=True)
    print("Pinned FlashVTG assets installed. Inference runs locally in the visual worker.")


if __name__ == "__main__":
    prepare()
