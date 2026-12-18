"""Package only the three files needed by the CPU evaluator."""

import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FILES = ("model.py", "gru_config.json", "gru_weights.npz")
MAX_ZIP = 1024**2
MAX_UNPACKED = 50 * 1024**2


def check_archive(path: Path):
    if path.stat().st_size > MAX_ZIP:
        raise ValueError("Compressed ZIP exceeds 1 MiB")
    with zipfile.ZipFile(path) as zf:
        if sorted(zf.namelist()) != sorted(FILES):
            raise ValueError(f"Expected exactly {FILES} at the archive root")
        if sum(info.file_size for info in zf.infolist()) > MAX_UNPACKED:
            raise ValueError("Uncompressed submission exceeds 50 MiB")


def create_submission(source=ROOT / "submission", output=ROOT / "submission.zip"):
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in FILES:
                zf.write(source / name, name)
        check_archive(path)
        path.replace(output)
    print(f"Saved {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    create_submission()
