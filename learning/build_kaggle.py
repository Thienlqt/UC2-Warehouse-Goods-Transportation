"""Run python learning/build_kaggle.py to build a single notebook for Kaggle import."""

import base64
import json
from pathlib import Path
import tempfile
import textwrap

from uc2_learning.packaging import build_archive, verify_archive


def build_notebook(output):
    root = Path(__file__).resolve().parent
    notebook = json.loads((root / "notebooks/kaggle.ipynb").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "uc2.tar.gz"
        build_archive(root, bundle)
        digest = verify_archive(bundle)["archive_sha256"]
        payload = base64.b64encode(bundle.read_bytes()).decode("ascii")

    # Keep the editable notebook small. Embed a snapshot only in the upload copy.
    stage = next(i for i, cell in enumerate(notebook["cells"]) if cell["id"] == "kaggle-stage")
    source = f'''# Embedded project snapshot. An explicit UC2_BUNDLE_PATH overrides it.
import base64
import hashlib
import tempfile

if not BUNDLE_PATH:
    archive = base64.b64decode("""
{textwrap.fill(payload, width=100)}
""")
    if hashlib.sha256(archive).hexdigest() != "{digest}":
        raise ValueError("The embedded bundle is damaged. Reimport the notebook.")
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as snapshot:
        snapshot.write(archive)
        BUNDLE_PATH = snapshot.name
'''
    notebook["cells"].insert(stage, {
        "cell_type": "code",
        "id": "uc2-snapshot",
        "metadata": {"jupyter": {"source_hidden": True}},
        "source": source.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    })
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return digest


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "dist/uc2-kaggle.ipynb"
    print(f"Built {output} with bundle SHA-256 {build_notebook(output)}")
