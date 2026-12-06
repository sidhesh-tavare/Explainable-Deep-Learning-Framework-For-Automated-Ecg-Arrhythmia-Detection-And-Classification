import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgxai import config  # noqa: E402


@pytest.fixture(scope="session")
def beats():
    """The real processed dataset; tests that need it are skipped until prepare_data.py has run."""
    if not config.BEATS_NPZ.exists():
        pytest.skip(f"{config.BEATS_NPZ} not found; run scripts/prepare_data.py")
    from ecgxai.data.preprocess import load_dataset

    return load_dataset()


@pytest.fixture
def toy():
    """Small synthetic dataset with a few records per DS set, for split tests."""
    rng = np.random.RandomState(0)
    recs, ys = [], []
    for r in config.DS1 + config.DS2:
        n = 60
        y = rng.choice(4, size=n, p=[0.7, 0.1, 0.15, 0.05])
        y[:4] = [0, 1, 2, 3]                     # every class in every record
        recs.append(np.full(n, r)); ys.append(y)
    record, y = np.concatenate(recs), np.concatenate(ys).astype(np.int8)
    n = len(y)
    return {"X": rng.randn(n, config.WIN_LEN).astype("float32"), "rr": rng.rand(n, 3).astype("float32") + 0.5,
            "rr_sec": rng.rand(n, 3).astype("float32"), "y": y, "record": record.astype(np.int16),
            "sample": np.arange(n, dtype=np.int32)}
