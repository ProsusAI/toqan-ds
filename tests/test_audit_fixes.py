# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0
"""Regression tests for the v0.1.2 pre-release audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from toqan_ds import dfs_v3
from toqan_ds.world import evenly_spaced_positions


@pytest.mark.parametrize("n", [0, 1, 99, 100, 101, 150, 199, 200, 12_345])
def test_evenly_spaced_positions_cover_the_whole_range(n):
    pos = evenly_spaced_positions(n, 100)
    assert len(pos) == min(n, 100)
    assert len(np.unique(pos)) == len(pos)
    if n:
        assert pos[0] == 0 and pos[-1] < n
        assert np.max(np.diff(np.append(pos, n))) <= -(-n // min(n, 100))


def test_pre_cutoff_sample_reads_recent_rows():
    """199 eligible rows sampled to 100 must reach the end of the eligible range, not stop at row 100."""
    frame = pd.DataFrame({"ts": pd.date_range("2024-01-01", periods=250, freq="D"), "v": np.arange(250)})
    cutoff = frame["ts"].iloc[199]
    timed = dfs_v3._sample_pre_cutoff(frame, "ts", cutoff, max_rows=100)
    assert len(timed) == 100 and timed["v"].max() >= 197 and timed["ts"].max() < cutoff
    static = dfs_v3._sample_pre_cutoff(frame.iloc[:199], None, None, max_rows=100)
    assert len(static) == 100 and static["v"].max() >= 197
