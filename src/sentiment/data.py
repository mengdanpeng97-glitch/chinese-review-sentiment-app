from __future__ import annotations
import gzip, hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_RELPATH = Path("data/processed/online_shopping_10_cats_product_ready.csv.gz")
EXPECTED_GZIP_SHA256 = "dc020b68b011d88aad1198a7a2b4137415d10b1c08d3d93767d0f12ccba26aaa"
EXPECTED_UNCOMPRESSED_SHA256 = "71043b9a30dc17a4ffd378b75c3a575e193a47e27cb98c2eb2f08e6fbb04c7a9"
EXPECTED_COLUMNS = ["source_record", "category", "label", "review", "split"]
EXPECTED_TOTAL = 52524
EXPECTED_SPLITS = {"train": 42019, "val": 5252, "test": 5253}
EXPECTED_POSITIVES = {"train": 21257, "val": 2658, "test": 2657}
EXPECTED_CATEGORIES = ["书籍", "平板", "手机", "水果", "洗发水", "热水器", "蒙牛", "衣服", "计算机"]
# Note: expected category order is not semantically meaningful; compare as sets.

class DataContractError(RuntimeError):
    pass

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def load_dataset(root: Path | str = ROOT, verify_fingerprints: bool = True, allow_test: bool = False):
    """Load the frozen dataset and enforce its contract.

    Stage-2 training calls this with allow_test=False. The file is read to verify
    the frozen artifact, but test rows are removed before any model-specific
    preprocessing and are never returned or evaluated in Stage 2.
    """
    root = Path(root)
    path = root / DATA_RELPATH
    raw_file = path.read_bytes()
    content = gzip.decompress(raw_file)
    gzip_sha = sha256_bytes(raw_file); csv_sha = sha256_bytes(content)
    if verify_fingerprints:
        if gzip_sha != EXPECTED_GZIP_SHA256:
            raise DataContractError(f"gzip SHA-256 mismatch: {gzip_sha}")
        if csv_sha != EXPECTED_UNCOMPRESSED_SHA256:
            raise DataContractError(f"uncompressed CSV SHA-256 mismatch: {csv_sha}")
    df = pd.read_csv(path, encoding="utf-8")
    if list(df.columns) != EXPECTED_COLUMNS:
        raise DataContractError(f"unexpected columns: {list(df.columns)}")
    if len(df) != EXPECTED_TOTAL or df.isna().any().any():
        raise DataContractError("row count or missing-value contract failed")
    if df["source_record"].duplicated().any() or df["review"].astype(str).str.strip().eq("").any():
        raise DataContractError("source_record uniqueness or non-empty review contract failed")
    if set(df["label"].unique()) != {0, 1} or set(df["split"].unique()) != {"train", "val", "test"}:
        raise DataContractError("label or split domain contract failed")
    if set(df["category"].unique()) != set(EXPECTED_CATEGORIES):
        raise DataContractError("category contract failed")
    split_counts = df["split"].value_counts().to_dict()
    split_pos = df.groupby("split")["label"].sum().to_dict()
    if split_counts != EXPECTED_SPLITS or split_pos != EXPECTED_POSITIVES:
        raise DataContractError(f"split distribution mismatch: {split_counts}, {split_pos}")
    metadata = {
        "path": str(DATA_RELPATH).replace("\\", "/"), "rows_total_verified": int(len(df)),
        "gzip_sha256": gzip_sha, "uncompressed_csv_sha256": csv_sha,
        "split_counts_verified": {k: int(v) for k, v in split_counts.items()},
        "stage2_test_rows_returned": False,
    }
    if allow_test:
        return df.copy(), metadata
    train = df[df["split"] == "train"].copy().reset_index(drop=True)
    val = df[df["split"] == "val"].copy().reset_index(drop=True)
    metadata["rows_returned"] = {"train": int(len(train)), "val": int(len(val))}
    return train, val, metadata
