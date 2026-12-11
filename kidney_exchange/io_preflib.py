"""Loader for the PrefLib kidney-exchange benchmark (dataset 00036).

Each instance is a pair of files:

* ``*.wmd`` - weighted match data: header lines start with ``#``; then one arc
  per line ``source,target,weight`` (1-indexed vertex ids).
* ``*.dat`` - one CSV row per vertex: Pair, Patient ABO, Donor ABO, Wife-P?,
  %Pra (probability of a positive crossmatch), Out-Deg, Altruist.

Arcs from a pair *to* an altruist carry weight 0 in the original format (they
encode "the chain may end here"); they are not real transplants and are dropped.
Parsed instances are cached as compressed ``.npz`` next to the source file.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .model import ABO_INDEX, Pool


def _abo_codes(series: pd.Series) -> np.ndarray:
    return series.astype(str).str.strip().map(lambda s: ABO_INDEX.get(s, -1)).to_numpy(np.int8)


def load_preflib(wmd_path: str | Path, use_cache: bool = True) -> Pool:
    wmd_path = Path(wmd_path)
    dat_path = wmd_path.with_suffix(".dat")
    cache = wmd_path.with_suffix(".npz")
    title = ""
    with open(wmd_path) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            if line.startswith("# TITLE:"):
                title = line.split(":", 1)[1].strip()

    if use_cache and cache.exists() and cache.stat().st_mtime >= wmd_path.stat().st_mtime:
        z = np.load(cache)
        return Pool(
            A=z["A"], B=z["B"], patient_abo=z["patient_abo"], donor_abo=z["donor_abo"],
            ndd_abo=z["ndd_abo"], cpra=z["cpra"], name=wmd_path.stem,
            meta={"source": "PrefLib 00036", "title": title},
        )

    dat = pd.read_csv(dat_path)
    dat.columns = [c.strip() for c in dat.columns]
    is_ndd = dat["Altruist"].astype(int).to_numpy().astype(bool)
    ids = dat["Pair"].astype(int).to_numpy()  # 1-indexed
    pair_ids = ids[~is_ndd]
    ndd_ids = ids[is_ndd]
    n, m = pair_ids.size, ndd_ids.size
    # map original 1-indexed id -> (kind, local index)
    lookup_pair = np.full(ids.max() + 1, -1, np.int64)
    lookup_ndd = np.full(ids.max() + 1, -1, np.int64)
    lookup_pair[pair_ids] = np.arange(n)
    lookup_ndd[ndd_ids] = np.arange(m)

    edges = pd.read_csv(wmd_path, comment="#", header=None, names=["s", "t", "w"]).to_numpy()
    s = edges[:, 0].astype(np.int64)
    t = edges[:, 1].astype(np.int64)
    w = edges[:, 2]
    keep = w > 0  # drop dummy pair->altruist arcs
    s, t = s[keep], t[keep]

    A = np.zeros((n, n), dtype=bool)
    B = np.zeros((m, n), dtype=bool)
    sp, tp = lookup_pair[s], lookup_pair[t]
    sa = lookup_ndd[s]
    mask_pp = (sp >= 0) & (tp >= 0)
    A[sp[mask_pp], tp[mask_pp]] = True
    mask_ap = (sa >= 0) & (tp >= 0)
    B[sa[mask_ap], tp[mask_ap]] = True

    pairs = dat[~is_ndd]
    ndds = dat[is_ndd]
    patient_abo = _abo_codes(pairs["Patient"])
    donor_abo = _abo_codes(pairs["Donor"])
    ndd_abo = _abo_codes(ndds["Donor"]) if m else np.zeros(0, np.int8)
    cpra = pairs["%Pra"].astype(float).to_numpy()
    if use_cache:
        np.savez_compressed(cache, A=A, B=B, patient_abo=patient_abo, donor_abo=donor_abo, ndd_abo=ndd_abo, cpra=cpra)
    return Pool(A=A, B=B, patient_abo=patient_abo, donor_abo=donor_abo, ndd_abo=ndd_abo, cpra=cpra,
                name=wmd_path.stem, meta={"source": "PrefLib 00036", "title": title})


_TITLE = re.compile(r"(\d+) with (\d+)")


def index_preflib(folder: str | Path) -> pd.DataFrame:
    """Table of all instances in a folder: file, pairs, ndds (parsed from the TITLE header)."""
    rows = []
    for p in sorted(Path(folder).glob("*.wmd")):
        with open(p) as fh:
            for line in fh:
                if line.startswith("# TITLE:"):
                    mt = _TITLE.search(line)
                    if mt:
                        rows.append({"file": str(p), "pairs": int(mt.group(1)), "ndds": int(mt.group(2))})
                    break
    return pd.DataFrame(rows)
