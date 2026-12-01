#!/usr/bin/env python3
"""Apply the V1-FB inference adapter in a new directory."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="GridMM 713139f checkout or extracted source")
    parser.add_argument("--work-dir", type=Path, required=True, help="New evaluation workspace")
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    destination = args.work_dir.resolve()
    if destination.exists() or destination.is_symlink():
        parser.error(f"Choose a new --work-dir. Path already exists: {destination}")
    manifest = json.loads((HERE / "upstream_gridmm_sha256.json").read_text())
    differences = [
        name for name, digest in manifest.items()
        if not (upstream / name).is_file()
        or hashlib.sha256((upstream / name).read_bytes()).hexdigest() != digest
    ]
    if differences:
        parser.error("Expected GridMM upstream commit 713139f; files missing or changed:\n" +
                     "\n".join(differences))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v1fb-eval-", dir=destination.parent) as scratch:
        workspace = Path(scratch) / "workspace"
        for name in manifest:
            path = workspace / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = (upstream / name).read_bytes()
            path.write_bytes(data.replace(b"\r\n", b"\n"))
        for section, name in (("01_lsccr", "lsccr.py"), ("02_statetrack", "statetrack.py")):
            shutil.copyfile(HERE.parent / section / name, workspace / "map_nav_src/models" / name)
        patch = str(HERE / "v1fb_inference.patch")
        subprocess.run(["git", "apply", "--check", patch], cwd=workspace, check=True)
        subprocess.run(["git", "apply", patch], cwd=workspace, check=True)
        (workspace / ".gridmm_v1fb_eval").write_text("713139f GridMM / V1-FB inference\n")
        workspace.rename(destination)
    print(f"Evaluation workspace: {destination}")


if __name__ == "__main__":
    main()
