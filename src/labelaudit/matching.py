"""Match MRI scans to clinical visits by date."""

from __future__ import annotations

import pandas as pd


def match_nearest(left: pd.DataFrame, right: pd.DataFrame, on: str, left_date: str,
                  right_date: str, max_gap_days: int) -> pd.DataFrame:
    """For each row of ``left`` attach the nearest-in-time row of ``right``.

    Rows are paired within the same ``on`` key. A pair is kept only when the
    absolute date gap is at most ``max_gap_days``; left rows without such a
    partner are dropped. Ties are broken by the earlier right-hand date.

    Returns:
        The merged rows with an added ``gap_days`` column (absolute gap).
    """
    left = left.reset_index(drop=True).assign(_left_row=lambda d: range(len(d)))
    pairs = left.merge(right, on=on, how="inner", suffixes=("", "_right"))
    pairs["gap_days"] = (pairs[right_date] - pairs[left_date]).abs().dt.days
    pairs = pairs[pairs["gap_days"] <= max_gap_days]
    pairs = pairs.sort_values(["_left_row", "gap_days", right_date])
    best = pairs.drop_duplicates("_left_row", keep="first")
    return best.drop(columns="_left_row").reset_index(drop=True)
