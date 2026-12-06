"""Train / validation / test splits.

random : intra-patient. Stratified 80/20 train/test over all beats, then 20% of the
         training part as validation. Beats of one patient appear in all three sets,
         so results are optimistic (report them as "intra-patient").
ds     : inter-patient (de Chazal DS1/DS2). Train on DS1 records, test on DS2 records.
         Validation = a few whole DS1 records, chosen deterministically so that every
         class is present in roughly the target share. DS2 is never used for any choice.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.model_selection import train_test_split

from .. import config


def random_split(y, seed=config.SEED, test_size=0.2, val_size=0.2):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    tr, va = train_test_split(tr, test_size=val_size, stratify=y[tr], random_state=seed)
    return {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te), "val_records": []}


def choose_val_records(record, y, candidates=config.DS1, n_val=4, target=0.2,
                       n_classes=len(config.CLASSES)):
    """Pick the `n_val` candidate records whose class shares are closest to `target`.

    Exhaustive over all C(22, 4) = 7,315 combinations, so the result is fully
    deterministic (no seed). Every class must be present in both val and train.
    """
    cand = np.array(sorted(candidates))
    per_rec = np.stack([np.bincount(y[record == r], minlength=n_classes) for r in cand])
    total = per_rec.sum(axis=0)
    best, best_cost = None, np.inf
    for combo in combinations(range(len(cand)), n_val):
        val_counts = per_rec[list(combo)].sum(axis=0)
        if np.any(val_counts == 0) or np.any(total - val_counts == 0):
            continue
        share = val_counts / np.maximum(total, 1)
        cost = np.abs(share - target).sum()
        if cost < best_cost:
            best, best_cost = combo, cost
    if best is None:
        raise RuntimeError("No validation-record combination contains every class")
    return [int(r) for r in cand[list(best)]]


def ds1_ds2_split(record, y, val_records=None, n_val=4, val_mode="beats", seed=config.SEED, val_size=0.2):
    """Train on DS1, test on DS2. Two ways to get a validation set from DS1:

    val_mode="beats"   (default since 2026-11-11): a stratified 20% of DS1 *beats*. The validation
                       patients are also training patients, so validation is optimistic, but it has
                       every class in a representative mix. DS2 is still never used for any choice.
    val_mode="records": 4 whole DS1 records (choose_val_records). Patient-independent, but with only
                       22 DS1 records it gave an unrepresentative val set (records 112/205/207/223:
                       most val S beats came from 207/223 and looked like V), so epoch choice was noise.
    """
    record = np.asarray(record)
    ds1 = np.isin(record, config.DS1)
    ds2 = np.isin(record, config.DS2)
    if val_mode == "cv":     # the CV folds are handled in experiment.run; here: all of DS1 trains, no val
        return {"train": np.where(ds1)[0], "val": np.array([], dtype=int), "test": np.where(ds2)[0],
                "val_records": []}
    if val_mode == "beats":
        idx1 = np.where(ds1)[0]
        tr, va = train_test_split(idx1, test_size=val_size, stratify=y[idx1], random_state=seed)
        return {"train": np.sort(tr), "val": np.sort(va), "test": np.where(ds2)[0], "val_records": []}
    if val_mode != "records":
        raise ValueError(f"Unknown val_mode '{val_mode}' (use 'beats' or 'records')")
    if val_records is None:
        val_records = choose_val_records(record[ds1], y[ds1], n_val=n_val)
    val = np.isin(record, val_records)
    return {
        "train": np.where(ds1 & ~val)[0],
        "val": np.where(ds1 & val)[0],
        "test": np.where(ds2)[0],
        "val_records": list(val_records),
    }


def ds1_cv_folds(record, y, k=3, records=config.DS1):
    """Split the DS1 records into k folds of WHOLE records (patient-independent cross-validation).

    Deterministic greedy balancing of the N, S and V *shares*: each record is described by its share of
    all DS1 N, S and V beats; records are taken in order of decreasing largest share, and each goes to the
    fold whose summed shares after adding it has the smallest maximum (ties: record number order).
    F cannot be balanced: ~90% of DS1 F beats are in record 208, so only one fold has real F.
    Returns a list of k lists of record numbers.
    """
    record, y = np.asarray(record), np.asarray(y)
    stats = {r: np.bincount(y[record == r], minlength=len(config.CLASSES))[:3].astype(float) for r in records}
    total = np.maximum(sum(stats.values()), 1)
    share = {r: stats[r] / total for r in records}               # (N, S, V) shares of this record
    order = sorted(records, key=lambda r: (-share[r].max(), r))
    folds, tot = [[] for _ in range(k)], np.zeros((k, 3))
    for r in order:
        f = min(range(k), key=lambda i: ((tot[i] + share[r]).max(), tot[i].sum(), i))
        folds[f].append(int(r))
        tot[f] += share[r]
    return [sorted(f) for f in folds]


def make_split(name, data, seed=config.SEED, val_records=None, val_mode="beats"):
    if name == "random":
        return random_split(data["y"], seed=seed)
    if name == "ds":
        return ds1_ds2_split(data["record"], data["y"], val_records=val_records, val_mode=val_mode, seed=seed)
    raise ValueError(f"Unknown split '{name}' (use 'random' or 'ds')")


PROTOCOL = {"random": "intra-patient", "ds": "inter-patient"}
