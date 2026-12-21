#!/usr/bin/env python3
"""Download the OpenVINO plugin that runs the network on Intel GPUs.

The plugin is a library ONNX Runtime loads at run time, so it works with the
runtime from fetch_onnxruntime.py and needs no rebuild. It holds OpenVINO
itself; an Intel GPU also needs Intel's OpenCL driver on the system. The
engine finds the plugin in third_party/openvino when it was built in this
checkout, and in a folder named `openvino` beside the executable otherwise.

    python3 tools/fetch_openvino.py
    python3 tools/fetch_openvino.py --target /path/to/release/openvino
"""
import argparse
import hashlib
import io
import platform
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

VERSION = "1.9.0"
PACKAGE = "onnxruntime_ep_openvino"
# The wheels of https://pypi.org/project/onnxruntime-ep-openvino/, by system:
# path below files.pythonhosted.org/packages, and SHA-256.
WHEELS = {
    "Linux": (
        "d8/01/456c195870a76af4e035046042910b4974d52ea5a8fb268765eea14e1766/"
        f"{PACKAGE}-{VERSION}-py3-none-manylinux_2_28_x86_64.whl",
        "dc354a128868312a98bce8adf2540b8eb4c40190f307d55f2227d8979b28bc40",
    ),
    "Windows": (
        "56/6f/b841c536a08957bbad08690eb96de434cb2f73d0aa23a11cb9a394aea290/"
        f"{PACKAGE}-{VERSION}-py3-none-win_amd64.whl",
        "b972a7f4f8fe1221b51aab8b4caf05b64a88e281e78455357b116eae0d44ddd2",
    ),
}
TARGET = Path(__file__).resolve().parent.parent / "third_party" / "openvino"


def install(wheel: bytes, target: Path) -> None:
    """Put the plugin and its libraries, without the Python code, in `target`."""
    staging = target.with_name(target.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        for name in archive.namelist():
            path = PurePosixPath(name)
            if path.parent.name.endswith(".dist-info") and path.name == "METADATA":
                (staging / "METADATA").write_bytes(archive.read(name))
            elif path.parent == PurePosixPath(PACKAGE) and path.suffix != ".py":
                (staging / path.name).write_bytes(archive.read(name))
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", type=Path, default=TARGET,
                    help="folder to install into (default: third_party/openvino)")
    ap.add_argument("--force", action="store_true",
                    help="replace the folder if it exists")
    a = ap.parse_args()

    system, machine = platform.system(), platform.machine().lower()
    if system not in WHEELS or machine not in ("x86_64", "amd64"):
        raise SystemExit(f"No OpenVINO plugin for {system} {machine}")
    target = a.target.resolve()
    if target.exists() and not a.force:
        print(f"{target} already present; pass --force to replace it.")
        return 0

    path, sha256 = WHEELS[system]
    url = f"https://files.pythonhosted.org/packages/{path}"
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as response:
        wheel = response.read()
    print(f"  {len(wheel) / 1e6:.1f} MB")
    got = hashlib.sha256(wheel).hexdigest()
    if got != sha256:
        raise SystemExit(f"SHA-256 mismatch: got {got}, expected {sha256}")
    install(wheel, target)
    print(f"Installed {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
