"""Download the MIT-BIH Arrhythmia Database from PhysioNet (about 100 MB)."""
from __future__ import annotations

from pathlib import Path

from .. import config


def have_records(raw_dir: Path = config.RAW_DIR, records=config.ALL_RECORDS) -> bool:
    """True if every needed record (.hea/.dat/.atr) is already on disk."""
    return all((Path(raw_dir) / f"{r}{ext}").exists() for r in records for ext in (".hea", ".dat", ".atr"))


def download_mitdb(raw_dir: Path = config.RAW_DIR, force: bool = False) -> Path:
    import wfdb

    raw_dir = Path(raw_dir)
    if have_records(raw_dir) and not force:
        print(f"MIT-BIH already present in {raw_dir}")
        return raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MIT-BIH (mitdb) to {raw_dir} ...")
    wfdb.dl_database("mitdb", dl_dir=str(raw_dir))
    if not have_records(raw_dir):
        raise RuntimeError(f"Download finished but some records are missing in {raw_dir}")
    return raw_dir
