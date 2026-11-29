import numpy as np
from analyzer import G3, COLUMNS, make_group_masks, count_groups, compute_failure_rates
import pytest

def make_table(g3_values):
    table = np.zeros((len(g3_values), len(COLUMNS)))
    table[:, G3] = g3_values
    return table


def test_group_counts_with_boundary():
    table = make_table([0, 5, 9, 10, 15])
    counts = count_groups(make_group_masks(table))
    assert counts == {"zero_grade": 1, "nonzero_failure": 2, "passed": 2}


def test_failure_rates():
    counts = {"zero_grade": 1, "nonzero_failure": 2, "passed": 2}
    rates = compute_failure_rates(counts, total_students=5)
    assert rates["Scenario A (Includes Zeros)"] == 60.0
    assert rates["Scenario B (Excludes Zeros)"] == 50.0

table = make_table([0, np.nan, 9, 10, np.nan])
def test_make_group_mask():
    with pytest.raises(ValueError,match=r"Found \d+ missing final grades G3"):
        make_group_masks(table=table)
