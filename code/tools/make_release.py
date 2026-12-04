"""Pack the project code, raw data and generated figures into release/.

The bundle contains what is needed to rerun the experiments and to redraw every
figure: the package, the experiment and figure scripts, tests, raw data and the
generated figures/tables.  Paper sources are not included.

Usage (from the repository root):  python code/tools/make_release.py
"""

import hashlib
import os
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CODE = os.path.join(ROOT, "code")
OUT_DIR = os.path.join(ROOT, "release")
NAME = "tokcount-code-data"
INCLUDE = ["README.md", "requirements.txt", "ENVIRONMENT.txt", "tokcount", "experiments", "figures", "tests",
           "data", "tools"]
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIX = (".pyc", ".log", ".aux", ".fls", ".fdb_latexmk")


def files():
    for item in INCLUDE:
        path = os.path.join(CODE, item)
        if os.path.isfile(path):
            yield path
            continue
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fn in sorted(filenames):
                if fn.endswith(SKIP_SUFFIX):
                    continue
                yield os.path.join(dirpath, fn)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    zpath = os.path.join(OUT_DIR, NAME + ".zip")
    manifest = []
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files():
            rel = os.path.relpath(p, CODE)
            with open(p, "rb") as f:
                data = f.read()
            manifest.append("%s  %s" % (hashlib.sha256(data).hexdigest(), rel))
            z.writestr(os.path.join(NAME, rel), data)
        z.writestr(os.path.join(NAME, "MANIFEST.sha256"), "\n".join(manifest) + "\n")
    with open(os.path.join(OUT_DIR, "MANIFEST.sha256"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    print("wrote", zpath, "with", len(manifest), "files")


if __name__ == "__main__":
    main()
