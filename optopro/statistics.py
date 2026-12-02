"""Per-channel tests: whether a response differs from 0, or between two sets of values,
for every channel at once, corrected for testing them all."""

import numpy as np
import pandas as pd
import scipy.stats
from statsmodels.stats.multitest import multipletests


class StatisticsTable(pd.DataFrame):
    """A table of per-channel tests, as statistics() returns it: a pandas DataFrame,
    shown in Jupyter with the significant rows (q < 0.05) in bold."""

    ALPHA = 0.05

    @property
    def _constructor(self):
        return StatisticsTable

    def _repr_html_(self):
        def bold(row):
            significant = "q (FDR)" in row and row["q (FDR)"] < self.ALPHA
            return ["font-weight: bold" if significant else ""] * len(row)

        def small(v):  # p and q: three decimals, tiny ones in scientific notation
            return "" if pd.isna(v) else f"{v:.3f}" if v >= 0.001 else f"{v:.1e}"

        floats = [c for c in self.columns if pd.api.types.is_float_dtype(self[c])]
        return (
            pd.DataFrame(self)
            .style.apply(bold, axis=1)
            .format(precision=3, subset=floats, na_rep="")
            .format(small, subset=[c for c in ("p", "q (FDR)") if c in self.columns])
            .to_html()
        )


def channel_tests(
    first: pd.DataFrame,
    second: pd.DataFrame | None = None,
    paired: bool = False,
    names: tuple = ("first", "second"),
    min_n=2,
) -> pd.DataFrame:
    """A t-test per channel (column) of the rows' values, e.g. subjects or blocks:

        arguments                     test                           scipy.stats
        second None                   one-sample, first against 0    ttest_1samp
        second, paired=True           paired: rows matched by their  ttest_rel
                                      index (e.g. subject), only
                                      rows both have
        second (paired=False)         unpaired, Welch: first and     ttest_ind(...,
                                      second as independent sets      equal_var=False)


    p is corrected across the channels for the false-discovery rate (Benjamini-Hochberg,
    statsmodels' multipletests): q. A channel with fewer than min_n values (one number,
    or one per side) is listed without a test. Sorted by p, smallest first.

    names: what to call first and second in the column names.
    """
    least_first, least_second = (min_n, min_n) if np.isscalar(min_n) else min_n
    a_name, b_name = distinct(*names)
    channels = list(dict.fromkeys(list(first) + ([] if second is None else list(second))))
    rows = {}
    for c in channels:
        a = first[c].dropna() if c in first else pd.Series(dtype=float)
        if second is None:
            test = scipy.stats.ttest_1samp(a, 0) if len(a) >= least_first else None
            rows[c] = {"n": len(a), "mean": a.mean(), "sd": a.std(ddof=1), **_result(test)}
            continue
        b = second[c].dropna() if c in second else pd.Series(dtype=float)
        if paired:
            both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
            difference = both["a"] - both["b"]
            test = scipy.stats.ttest_rel(both["a"], both["b"]) if len(both) >= least_first else None
            rows[c] = {
                "n": len(both),
                f"mean {a_name}": both["a"].mean(),
                f"mean {b_name}": both["b"].mean(),
                "mean difference": difference.mean(),
                "sd difference": difference.std(ddof=1),
                **_result(test),
            }
        else:
            test = (
                scipy.stats.ttest_ind(a, b, equal_var=False)
                if len(a) >= least_first and len(b) >= least_second
                else None
            )
            rows[c] = {
                f"n {a_name}": len(a),
                f"n {b_name}": len(b),
                f"mean {a_name}": a.mean(),
                f"mean {b_name}": b.mean(),
                "difference": a.mean() - b.mean(),
                **_result(test),
            }
    table = _with_q(pd.DataFrame.from_dict(rows, orient="index"))
    table.index.name = first.columns.name or "channel"  # e.g. "region"
    return StatisticsTable(
        table.sort_values("p", na_position="last").astype(
            {c: int for c in table if c == "n" or c.startswith("n ")}
        )
    )


def estimate_tests(
    estimate: pd.Series,
    se: pd.Series,
    df: pd.Series,
    sides: tuple[pd.Series, pd.Series] | None = None,
    names: tuple = ("first", "second"),
) -> pd.DataFrame:
    """A t-test per channel of an estimate against its standard error, e.g. a GLM's
    contrast: t = estimate / se, p from the t-distribution with df degrees of freedom,
    two-sided, q corrected across the channels (Benjamini-Hochberg). Sorted by p.

    sides: the two values the estimate is the difference of, listed under `names`.
    """
    t = estimate / se
    names = distinct(*names)
    columns = (
        {"mean": estimate}
        if sides is None
        else {f"mean {names[0]}": sides[0], f"mean {names[1]}": sides[1], "difference": estimate}
    )
    table = _with_q(
        pd.DataFrame(
            {
                **columns,
                "se": se,
                "t": t,
                "p": 2 * scipy.stats.t.sf(np.abs(t.astype(float)), df.astype(float)),
            },
            index=estimate.index,
        )
    )
    table.index.name = estimate.index.name or "channel"
    return StatisticsTable(table.sort_values("p", na_position="last"))


def distinct(first: str, second: str) -> tuple[str, str]:
    """The two sides' labels, told apart where they are the same (two groups of one
    name, two pipelines with the same steps): "patients (first)", "patients (second)".
    The same label twice would leave a table with one side's columns only."""
    if first == second:
        return f"{first} (first)", f"{second} (second)"
    return first, second


def _with_q(table: pd.DataFrame) -> pd.DataFrame:
    """The table with its "p" corrected across the rows tested: "q (FDR)"."""
    tested = table["p"].notna()
    table["q (FDR)"] = np.nan
    if tested.any():
        table.loc[tested, "q (FDR)"] = multipletests(
            table.loc[tested, "p"].astype(float), method="fdr_bh"
        )[1]
    return table


def _result(test) -> dict:
    """A scipy t-test's statistic and p, or NaN where no test was run."""
    return (
        {"t": np.nan, "p": np.nan}
        if test is None
        else {"t": float(test.statistic), "p": float(test.pvalue)}
    )


def correlation_tests(
    first: pd.DataFrame, second: pd.DataFrame, method: str = "spearman", min_n: int = 5
) -> pd.DataFrame:
    """A correlation per channel (column) between two tables of the same rows (e.g.
    subjects) and columns: Spearman's rank correlation by default
    (scipy.stats.spearmanr), or method="pearson" (scipy.stats.pearsonr). Only rows
    with both values count; a channel with fewer than min_n is listed without a test
    (with 3 or 4 points, r is easily ±1, and p meaningless).
    p is corrected across the channels for the false-discovery rate (Benjamini-
    Hochberg): q. Sorted by p, smallest first."""
    test = {"spearman": scipy.stats.spearmanr, "pearson": scipy.stats.pearsonr}.get(method)
    if test is None:
        raise ValueError(f'method: "spearman" or "pearson", not {method!r}')
    rows = {}
    for c in first:
        both = pd.concat([first[c], second[c]], axis=1, keys=["a", "b"]).dropna()
        result = test(both["a"], both["b"]) if len(both) >= min_n else None
        rows[c] = {
            "n": len(both),
            "r": np.nan if result is None else float(result.statistic),
            "p": np.nan if result is None else float(result.pvalue),
        }
    table = _with_q(pd.DataFrame.from_dict(rows, orient="index"))
    table.index.name = "channel"
    return StatisticsTable(table.sort_values("p", na_position="last").astype({"n": int}))
