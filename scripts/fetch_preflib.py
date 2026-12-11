"""Download the PrefLib 00036 kidney-exchange benchmark into data/preflib/."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/PrefLib/PrefLib-Data/releases/download/v1.0/00036_kidney.zip"
DEST = Path(__file__).resolve().parents[1] / "data" / "preflib"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL} (about 192 MB) ...")
    with urllib.request.urlopen(URL) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(DEST)
    print(f"extracted {len(list(DEST.glob('*.wmd')))} instances into {DEST}")


if __name__ == "__main__":
    sys.exit(main())
