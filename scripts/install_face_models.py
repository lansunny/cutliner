"""Install the optional, checksummed OpenCV Zoo models for the People panel."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CUTLINER_DATA_DIR") or ROOT / "studio_data")
BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
MODELS = (
    ("face_detection_yunet", "face_detection_yunet_2023mar.onnx",
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", 232589),
    ("face_recognition_sface", "face_recognition_sface_2021dec.onnx",
     "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79", 38696353),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(os.environ.get("CUTLINER_FACE_MODELS")
                                                               or DATA / "weights" / "faces"))
    directory = parser.parse_args().directory.expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    for family, name, expected, size in MODELS:
        target = directory / name
        if target.is_file():
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
                    print(f"Already verified: {name}")
                    continue
            raise SystemExit(f"Existing model failed checksum; move it aside before retrying: {target}")
        digest = hashlib.sha256()
        received = 0
        temporary = None
        try:
            with NamedTemporaryFile(dir=directory, delete=False) as stream:
                temporary = Path(stream.name)
                with urlopen(f"{BASE}{family}/{name}", timeout=45) as response:
                    while chunk := response.read(1024 * 1024):
                        received += len(chunk)
                        if received > size:
                            raise ValueError(f"Model exceeds expected size: {name}")
                        digest.update(chunk)
                        stream.write(chunk)
            if received != size or digest.hexdigest() != expected:
                raise ValueError(f"Model checksum/size mismatch: {name}")
            temporary.replace(target)
            print(f"Installed: {target}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
