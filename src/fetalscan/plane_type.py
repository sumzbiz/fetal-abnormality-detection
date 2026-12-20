"""The plane-type task: which standard axial brain plane a scan shows.

Labels come from FETAL_PLANES_DB (its brain images labelled "Other" are left out). Rows come from
the plane-check preprocessing cache, so the patient-level split is the plane check's.
"""

from __future__ import annotations

import pandas as pd

from fetalscan.datasets_cache import open_cache

# (folder, display name, label in FETAL_PLANES_DB)
PLANES = [
    ("trans_thalamic", "Trans-thalamic", "Trans-thalamic"),
    ("trans_ventricular", "Trans-ventricular", "Trans-ventricular"),
    ("trans_cerebellar", "Trans-cerebellar", "Trans-cerebellum"),
]


def plane_frame() -> pd.DataFrame:
    """Rows of the plane-check cache that show one of the three planes, with labels 0..2.

    The index is the row number in the cache, as ``CachedImages`` and ``run_batches`` expect.
    """
    _, frame = open_cache("plane_check")
    code = {fpdb: i for i, (_, _, fpdb) in enumerate(PLANES)}
    frame = frame[frame["brain_plane"].isin(code)].copy()
    frame["plane_label"] = frame["brain_plane"].map(code).astype(int)
    return frame
