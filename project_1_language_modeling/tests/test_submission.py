"""Small offline fixtures. No competition weights or corpus needed."""

import json
import shutil
import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from datasets import Dataset
from scripts import train_tiny_gru
from scripts.check_submission import validate_submission
from scripts.create_submission import FILES, ROOT, create_submission
from scripts.make_split import make_split
from scripts.score_local import bpb_sum_from_logits_numpy
from submission.model import Model


class SubmissionTest(unittest.TestCase):
    def test_split_train_and_package(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "igc_full"
            docs = [f"{i} Ísland og íslenska " * 3 for i in range(100)]
            Dataset.from_dict({"text": docs}).save_to_disk(str(data))
            make_split(len(docs), root / "splits")
            sets = [
                json.loads((root / "splits" / f"{part}_idx.json").read_text())
                for part in ("train", "val", "test")
            ]
            self.assertEqual(sorted(i for part in sets for i in part), list(range(100)))
            self.assertEqual(
                train_tiny_gru.load_docs(data, 7),
                [docs[i].encode() for i in sets[0][:7]],
            )
            out = root / "submission"
            args = [
                "train",
                "--device",
                "cpu",
                "--data",
                str(data),
                "--out-dir",
                str(out),
                "--ckpt-path",
                str(root / "checkpoint.pt"),
                "--epochs",
                "1",
                "--samples-per-epoch",
                "8",
                "--batch-size",
                "4",
                "--seq-len",
                "12",
                "--embed-dim",
                "8",
                "--hidden-dim",
                "16",
            ]
            with patch.object(sys, "argv", args):
                train_tiny_gru.main()
            shutil.copy(ROOT / "submission/model.py", out)
            (out / "extra.pt").touch()
            archive = root / "submission.zip"
            create_submission(out, archive)
            with zipfile.ZipFile(archive) as zf:
                self.assertCountEqual(zf.namelist(), FILES)
            validate_submission(archive)
            logits = Model(out).predict([[], [0, 255]])
            self.assertTrue(np.isfinite(bpb_sum_from_logits_numpy(logits, [10, 20])))
            self.assertAlmostEqual(
                bpb_sum_from_logits_numpy([[0] * 256], [1]), 8, places=5
            )

    def test_missing_weights_and_fallback_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "submission.zip"
            (root / "model.py").write_text(
                "class Model:\n    def __init__(self,submission_dir): pass\n"
            )
            (root / "gru_config.json").write_text(
                (ROOT / "submission/gru_config.json").read_text()
            )
            with self.assertRaises(FileNotFoundError):
                create_submission(root, archive)
            with self.assertRaises(FileNotFoundError):
                Model(root)
            (root / "gru_weights.npz").touch()
            create_submission(root, archive)
            with self.assertRaises(TypeError):
                validate_submission(archive)
