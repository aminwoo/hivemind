"""The plugin folder must hold the wheel's libraries and none of its Python code."""
import importlib.util
import io
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools/fetch_openvino.py"
spec = importlib.util.spec_from_file_location("fetch_openvino", SCRIPT)
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def _wheel(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_install_replaces_the_folder_with_the_libraries(tmp_path):
    target = tmp_path / "openvino"
    target.mkdir()
    (target / "old.so").write_bytes(b"old")

    fetch.install(_wheel({
        f"{fetch.PACKAGE}/__init__.py": b"",
        f"{fetch.PACKAGE}/libplugin.so": b"plugin",
        f"{fetch.PACKAGE}/libopenvino.so.2651": b"openvino",
        f"{fetch.PACKAGE}-{fetch.VERSION}.dist-info/METADATA": b"License: MIT",
        f"{fetch.PACKAGE}-{fetch.VERSION}.dist-info/RECORD": b"",
    }), target)

    assert {p.name for p in target.iterdir()} == {
        "libplugin.so", "libopenvino.so.2651", "METADATA"}
    assert (target / "libplugin.so").read_bytes() == b"plugin"
    assert list(tmp_path.iterdir()) == [target]
