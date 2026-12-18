"""Download and shuffle the IGC-2024 training documents."""

import zipfile
from pathlib import Path

from datasets import Dataset, Features, List, Value, load_dataset
from huggingface_hub import snapshot_download

DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 999


def collect_igc_to_flat_ds() -> Dataset:
    """
    Download and prepare the IGC-2024 dataset.

    Downloads from: https://huggingface.co/datasets/arnastofnun/IGC-2024
    """
    snapshot = DATA / "igc_snapshot"
    extracted = DATA / "igc_extracted"
    snapshot_download(
        repo_id="arnastofnun/IGC-2024", repo_type="dataset", local_dir=snapshot
    )
    for archive in sorted(snapshot.rglob("*.zip")):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extracted)
    # Define the schema (IGC features need explicit definition)
    features = Features(
        {
            "document": Value("string"),
            "uuid": Value("string"),
            "metadata": {
                "author": Value("string"),
                "fetch_timestamp": Value("string"),
                "xml_id": Value("string"),
                "publish_timestamp": Value("string"),
                "title": {"offset": Value("int64"), "length": Value("int64")},
                "paragraphs": List(
                    {"offset": Value("int64"), "length": Value("int64")}
                ),
                "sentences": List({"offset": Value("int64"), "length": Value("int64")}),
                "source": Value("string"),
            },
        }
    )

    # Load all JSONL files
    print("Loading JSONL files...")
    ds = load_dataset(
        "json",
        data_files=[str(p) for p in sorted(extracted.rglob("*.jsonl"))],
        split="train",
        features=features,
    )

    # Rename 'document' to 'text' for consistency
    ds = ds.rename_column("document", "text")

    return ds


if __name__ == "__main__":
    dataset = collect_igc_to_flat_ds()
    dataset.shuffle(seed=SEED).save_to_disk(str(DATA / "igc_full"))
