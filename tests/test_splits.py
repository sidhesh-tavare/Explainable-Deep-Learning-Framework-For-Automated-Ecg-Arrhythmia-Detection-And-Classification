import numpy as np

from ecgxai import config
from ecgxai.data.splits import ds1_ds2_split, random_split


def test_ds_split_beats_mode_keeps_ds2_for_test_only(toy):
    s = ds1_ds2_split(toy["record"], toy["y"], val_mode="beats")
    assert set(np.unique(toy["record"][s["test"]])) == set(config.DS2)
    trva = np.concatenate([s["train"], s["val"]])
    assert set(np.unique(toy["record"][trva])) == set(config.DS1)
    assert len(np.intersect1d(s["train"], s["val"])) == 0


def test_ds_split_is_patient_independent(toy):
    s = ds1_ds2_split(toy["record"], toy["y"], val_mode="records")
    tr, va, te = (set(np.unique(toy["record"][s[k]])) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert te == set(config.DS2)
    assert tr | va == set(config.DS1)
    assert len(s["val_records"]) == 4


def test_ds_split_is_deterministic(toy):
    a = ds1_ds2_split(toy["record"], toy["y"], val_mode="records")["val_records"]
    b = ds1_ds2_split(toy["record"], toy["y"], val_mode="records")["val_records"]
    assert a == b


def test_cv_folds_partition_ds1_records(toy):
    from ecgxai.data.splits import ds1_cv_folds

    folds = ds1_cv_folds(toy["record"], toy["y"], k=3)
    flat = sorted(r for f in folds for r in f)
    assert flat == sorted(config.DS1) and len(folds) == 3 and all(folds)
    assert folds == ds1_cv_folds(toy["record"], toy["y"], k=3)     # deterministic


def test_real_cv_folds_each_have_s_and_v(beats):
    from ecgxai.data.splits import ds1_cv_folds

    for f in ds1_cv_folds(beats["record"], beats["y"], k=3):
        counts = np.bincount(beats["y"][np.isin(beats["record"], f)], minlength=4)
        assert counts[1] > 50 and counts[2] > 200, (f, counts)


def test_random_split_covers_everything_once(toy):
    s = random_split(toy["y"], seed=42)
    all_idx = np.concatenate([s["train"], s["val"], s["test"]])
    assert len(all_idx) == len(toy["y"]) == len(np.unique(all_idx))


def test_real_ds_split_has_every_class(beats):
    for mode in ("beats", "records"):
        s = ds1_ds2_split(beats["record"], beats["y"], val_mode=mode)
        for k in ("train", "val", "test"):
            assert np.all(np.bincount(beats["y"][s[k]], minlength=4) > 0), (mode, k)
