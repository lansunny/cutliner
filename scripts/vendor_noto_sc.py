"""Mirror Google's published Noto Sans SC WOFF2 shards without modifying font binaries."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "frontend/public/fonts/noto-sans-sc"
CSS = "https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400..600&display=swap"
LICENSE = "https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/OFL.txt"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
SHARD = re.compile(r"https://fonts\.gstatic\.com/s/notosanssc/v\d+/[\w.-]+\.woff2")


def download(url):
    for retry in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": UA}), timeout=20) as response:
                return response.read()
        except (OSError, TimeoutError):
            if retry == 2:
                raise


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    css = download(CSS).decode("utf-8")
    sources = list(dict.fromkeys(SHARD.findall(css)))
    assert len(sources) == css.count("@font-face"), "Unexpected font stylesheet; inspect it before replacing the mirror"
    assert len(sources) > 90 and "font-weight: 400 600" in css and "font-display: swap" in css
    versions = {url.split("/")[-2] for url in sources}
    assert len(versions) == 1, versions

    def save(row):
        index, url = row
        name = f"sc-{index:03}.woff2"
        blob = download(url)
        assert blob[:4] == b"wOF2" and len(blob) >= 1_000, url
        (TARGET / name).write_bytes(blob)
        return {"path": name, "source": url, "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        files = list(pool.map(save, enumerate(sources)))
    for entry in files:
        css = css.replace(entry["source"], entry["path"])
    assert "https://" not in css and "http://" not in css
    license_text = download(LICENSE)
    assert b"SIL OPEN FONT LICENSE" in license_text
    (TARGET / "OFL.txt").write_bytes(license_text)
    (TARGET / "fonts.css").write_text("/* Google Fonts Noto Sans SC; local mirror, see manifest.json and OFL.txt. */\n" + css, encoding="utf-8")
    total = sum(item["bytes"] for item in files)
    (TARGET / "manifest.json").write_text(json.dumps({"family": "Noto Sans SC", "cdn_version": versions.pop(),
        "weights": "400–600 (variable)", "format": "WOFF2 / Unicode ranges", "license": LICENSE,
        "upstream": "https://github.com/google/fonts/blob/main/ofl/notosanssc/upstream_info.md",
        "stylesheet_source": CSS, "request_user_agent": UA, "bytes": total, "shards": files}, indent=2), encoding="utf-8")
    print(f"Mirrored {len(files)} shards; {total} WOFF2 bytes")


if __name__ == "__main__":
    main()
