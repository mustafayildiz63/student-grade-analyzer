import numpy as np
import numpy.typing as npt

from data import load_data

# Single source of truth for column order
COLUMNS = ["G1", "G2", "G3", "studytime", "failures", "absences"]
IDX = {name: i for i, name in enumerate(COLUMNS)}
G1, G3 = IDX["G1"], IDX["G3"]
STUDYTIME, FAILURES, ABSENCES = IDX["studytime"], IDX["failures"], IDX["absences"]

PASS_MARK = 10
LOW = np.array([0, 0, 0, 1, 0, 0])
HIGH = np.array([20, 20, 20, 4, 4, 365])  # domain limits, not fitted to the data

GROUP_LABELS = {
    "zero_grade": "Zero Grade Group",
    "nonzero_failure": "Nonzero Failure Group",
    "passed": "Passed Group",
}



def validate_scores(
    scores: npt.NDArray[np.float64],
    n_columns: int,
    low: float | npt.NDArray = 0.0,
    high: float | npt.NDArray = 20.0,
) -> None:
    """Validate numeric data using configurable column limits."""
    if scores.ndim != 2:
        raise ValueError(f"Expected 2D array, got {scores.ndim}D.")

    if not np.issubdtype(scores.dtype, np.floating):
        raise ValueError(f"Expected floating dtype, got {scores.dtype}.")

    if scores.shape[1] != n_columns:
        raise ValueError(f"Expected {n_columns} columns, got {scores.shape[1]}.")

    lower = np.asarray(low, dtype=np.float64)
    upper = np.asarray(high, dtype=np.float64)

    if lower.shape not in ((), (n_columns,)) or upper.shape not in ((), (n_columns,)):
        raise ValueError("Invalid shape for validation bounds.")

    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or not np.all(lower <= upper):
        raise ValueError("Invalid validation bounds.")

    valid = np.isnan(scores) | (np.isfinite(scores) & (scores >= lower) & (scores <= upper))

    if not np.all(valid):
        count = np.count_nonzero(~valid)
        raise ValueError(f"Found {count} invalid values.")


def make_group_masks(table: npt.NDArray[np.float64]) -> dict[str, npt.NDArray[np.bool_]]:
    """Split students into three disjoint groups by final grade (G3)."""

    g3 = table[:, G3]
    nan_values=np.isnan(g3).sum()

    if  nan_values > 0:
        raise ValueError(f"Found {nan_values} missing final grades G3")
    return {
        "zero_grade": g3 == 0,
        "nonzero_failure": (g3 > 0) & (g3 < PASS_MARK),
        "passed": g3 >= PASS_MARK,
    }



def count_groups(masks: dict[str, npt.NDArray[np.bool_]]) -> dict[str, int]:
    return {name: int(mask.sum()) for name, mask in masks.items()}


def compute_failure_rates(counts: dict[str, int], total_students: int) -> dict[str, float]:
    """Failure rate in percent, with and without zero-grade students."""
    failed = counts["zero_grade"] + counts["nonzero_failure"]
    non_zero_students = total_students - counts["zero_grade"]
    return {
        "Scenario A (Includes Zeros)": failed / total_students * 100,
        "Scenario B (Excludes Zeros)": (
            counts["nonzero_failure"] / non_zero_students * 100
            if non_zero_students > 0
            else float("nan")
        ),
    }


def compute_group_means(
    table: npt.NDArray[np.float64],
    masks: dict[str, npt.NDArray[np.bool_]],
) -> dict[str, dict[str, float]]:
    """Mean of key columns per group (NaN for an empty group)."""
    features = {"G1": G1, "Studytime": STUDYTIME, "Failures": FAILURES, "Absences": ABSENCES}
    return {
        name: {
            label: float(table[mask, col].mean()) if mask.any() else float("nan")
            for label, col in features.items()
        }
        for name, mask in masks.items()
    }


def print_report(
    total_students: int,
    counts: dict[str, int],
    rates: dict[str, float],
    means: dict[str, dict[str, float]],
) -> None:
    print(f"Total students: {total_students}")
    for name, count in counts.items():
        print(f"{GROUP_LABELS[name]:<25}: {count}")

    print("\n" + "=" * 20 + " Scenario Analysis " + "=" * 20)
    for name, rate in rates.items():
        print(f"{name} Failure Rate : {rate:.2f}%")

    print("\n" + "=" * 20 + " Group Mean Comparisons " + "=" * 20)
    for name, group_means in means.items():
        print(f"[{GROUP_LABELS[name]}]")
        for label, value in group_means.items():
            print(f"  {label:<10} Mean : {value:.2f}")
        print("-" * 30)


def main() -> None:
    """Load, validate, and analyze student data."""
    data = load_data()
    table = data[COLUMNS].to_numpy(dtype=np.float64)

    validate_scores(scores=table, n_columns=len(COLUMNS), low=LOW, high=HIGH)
    print("Validation passed!\n" + "=" * 50)

    total_students = table.shape[0]
    masks = make_group_masks(table)
    counts = count_groups(masks)
    assert sum(counts.values()) == total_students  # groups are complete and disjoint

    rates = compute_failure_rates(counts, total_students)
    means = compute_group_means(table, masks)
    print_report(total_students, counts, rates, means)


if __name__ == "__main__":
    main()