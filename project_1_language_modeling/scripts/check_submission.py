"""Check a trusted local submission archive and run its extracted GRU."""

import argparse
import importlib.util
import random
import sys
import time
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.create_submission import ROOT, check_archive


def validate_submission(zip_path: Path):
    check_archive(zip_path)
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(directory)
        spec = importlib.util.spec_from_file_location(
            "submitted_model", directory / "model.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.Model(submission_dir=directory)
        gru = getattr(getattr(model, "gru_model", None), "gru", None)
        if not isinstance(gru, nn.GRU):
            raise TypeError("The submitted GRU was not loaded")
        rng = random.Random(42)
        contexts = [[], [72, 101, 108, 108, 111], list(range(256))]
        contexts.extend(
            [rng.randrange(256) for _ in range(rng.randrange(513))] for _ in range(1021)
        )
        start = time.perf_counter()
        calls = []
        hook = gru.register_forward_hook(lambda *_: calls.append(True))
        result = model.predict(contexts)
        hook.remove()
        if not calls:
            raise ValueError("Prediction did not use the GRU")
        if not isinstance(result, list) or not all(
            isinstance(row, list) for row in result
        ):
            raise TypeError("Expected a list of logit lists")
        scores = np.asarray(result)
        if scores.shape != (len(contexts), 256) or not np.isfinite(scores).all():
            raise ValueError("Expected 256 finite scores per context")
        elapsed = time.perf_counter() - start
        print(f"GRU passed, {len(contexts)} contexts in {elapsed:.2f}s")
        if elapsed > 5:
            print("Warning: batch took over 5 seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "zip_file", type=Path, nargs="?", default=ROOT / "submission.zip"
    )
    validate_submission(parser.parse_args().zip_file)
