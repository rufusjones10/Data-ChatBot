import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

ALPHA = 0.05


def _label(value, cuts, names):
    for c, n in zip(cuts, names):
        if value < c:
            return n
    return names[-1]


def _is_num(s):
    return pd.api.types.is_numeric_dtype(s) and s.nunique() > 10


def _fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _verdict(p):
    return ("statistically significant" if p < ALPHA
            else "NOT statistically significant") + " at the 5% level"


def _size_note(n):
    return ("The sample is large, so even tiny differences can come out significant. "
            "Judge the effect size, not just the p-value.") if n >= 500 else None


def run_stat_test(df, col_a, col_b):
    """Returns (figure, table, facts, headline)."""
    for c in (col_a, col_b):
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found.")
    if col_a == col_b:
        raise ValueError("Pick two different columns to compare.")

    a_num, b_num = _is_num(df[col_a]), _is_num(df[col_b])
    if a_num and b_num:
        return _correlation(df, col_a, col_b)
    if a_num != b_num:
        num, cat = (col_a, col_b) if a_num else (col_b, col_a)
        return _group_test(df, num, cat)
    return _chi_square(df, col_a, col_b)


# ---------- number vs number ----------
def _correlation(df, a, b):
    d = df[[a, b]].dropna()
    n = len(d)
    if n < 8:
        raise ValueError("Not enough rows for a correlation test.")

    r, p = stats.pearsonr(d[a], d[b])
    rho, p_s = stats.spearmanr(d[a], d[b])
    strength = _label(abs(r), [0.1, 0.3, 0.5], ["negligible", "weak", "moderate", "strong"])
    direction = "positive" if r > 0 else "negative"

    slope, intercept = np.polyfit(d[a], d[b], 1)
    xs = np.array([d[a].min(), d[a].max()])
    fig = px.scatter(d, x=a, y=b, opacity=0.6, title=f"{a} vs {b} (r = {r:.2f})")
    fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines",
                             name="trend", line=dict(color="red")))

    table = pd.DataFrame([
        {"test": "Pearson correlation", "statistic": round(r, 3), "p-value": _fmt_p(p),
         "effect size": f"r = {r:.2f} ({strength})"},
        {"test": "Spearman rank correlation", "statistic": round(rho, 3),
         "p-value": _fmt_p(p_s), "effect size": f"rho = {rho:.2f}"},
    ])

    headline = f"Pearson correlation: r = {r:.2f} ({strength}, {direction}), p {_fmt_p(p)}"
    facts = [
        f"Test: Pearson correlation between '{a}' and '{b}' on {n} rows.",
        f"r = {r:.2f}, a {strength} {direction} relationship, p-value {_fmt_p(p)}.",
        f"The result is {_verdict(p)}.",
        f"Spearman rank correlation (robust to outliers): rho = {rho:.2f}, p {_fmt_p(p_s)}.",
        "Correlation does not show that one causes the other.",
    ]
    note = _size_note(n)
    if note:
        facts.append(note)
    return fig, table, facts, headline


# ---------- number across groups ----------
def _group_test(df, num, cat):
    d = df[[num, cat]].dropna().copy()
    d[cat] = d[cat].astype(str)
    counts = d[cat].value_counts()
    if len(counts) > 15:
        raise ValueError(f"'{cat}' has too many categories to compare.")
    keep = counts[counts >= 5].index.tolist()
    if len(keep) < 2:
        raise ValueError(f"'{cat}' needs at least 2 groups with 5+ rows each.")
    d = d[d[cat].isin(keep)]
    n = len(d)

    summary = d.groupby(cat)[num].agg(["count", "mean", "std"]).round(2).reset_index()
    summary.columns = [cat, "n", "mean", "std"]
    summary = summary.sort_values("mean", ascending=False).reset_index(drop=True)

    fig = px.box(d, x=cat, y=num, points="outliers",
                 title=f"{num} by {cat}")

    groups = {g: d.loc[d[cat] == g, num].values for g in keep}
    hi, lo = summary.iloc[0], summary.iloc[-1]

    if len(keep) == 2:
        g1, g2 = keep[0], keep[1]
        x, y = groups[g1], groups[g2]
        t, p = stats.ttest_ind(x, y, equal_var=False)
        u, p_np = stats.mannwhitneyu(x, y, alternative="two-sided")
        nx, ny = len(x), len(y)
        pooled = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
        dd = (x.mean() - y.mean()) / pooled if pooled else 0.0
        size = _label(abs(dd), [0.2, 0.5, 0.8], ["negligible", "small", "medium", "large"])

        headline = (f"Welch t-test: t = {t:.2f}, p {_fmt_p(p)}, "
                    f"Cohen's d = {abs(dd):.2f} ({size})")
        facts = [
            f"Test: Welch t-test comparing '{num}' between '{g1}' and '{g2}' on {n} rows.",
            f"Average '{num}': {g1} = {x.mean():.1f} (n={nx}), {g2} = {y.mean():.1f} (n={ny}); "
            f"gap = {abs(x.mean() - y.mean()):.1f} in favour of '{hi[cat]}'.",
            f"t = {t:.2f}, p-value {_fmt_p(p)}. The result is {_verdict(p)}.",
            f"Effect size (Cohen's d) = {abs(dd):.2f}, which is {size}.",
            f"Non-parametric check (Mann-Whitney): p {_fmt_p(p_np)}, "
            f"{'agrees' if (p_np < ALPHA) == (p < ALPHA) else 'disagrees'} with the t-test.",
        ]
    else:
        arrays = list(groups.values())
        f_stat, p = stats.f_oneway(*arrays)
        h, p_np = stats.kruskal(*arrays)
        allv = np.concatenate(arrays)
        grand = allv.mean()
        ssb = sum(len(a) * (a.mean() - grand) ** 2 for a in arrays)
        sst = ((allv - grand) ** 2).sum()
        eta2 = ssb / sst if sst else 0.0
        size = _label(eta2, [0.01, 0.06, 0.14], ["negligible", "small", "medium", "large"])

        headline = (f"ANOVA: F = {f_stat:.2f}, p {_fmt_p(p)}, "
                    f"eta² = {eta2:.3f} ({size})")
        facts = [
            f"Test: one-way ANOVA comparing '{num}' across {len(keep)} groups of '{cat}' on {n} rows.",
            f"Highest average: '{hi[cat]}' = {hi['mean']:.1f}; lowest: '{lo[cat]}' = {lo['mean']:.1f}; "
            f"spread = {hi['mean'] - lo['mean']:.1f}.",
            f"F = {f_stat:.2f}, p-value {_fmt_p(p)}. The result is {_verdict(p)}.",
            f"Effect size (eta squared) = {eta2:.3f}, so '{cat}' explains about "
            f"{eta2:.0%} of the variation in '{num}' ({size}).",
            f"Non-parametric check (Kruskal-Wallis): p {_fmt_p(p_np)}, "
            f"{'agrees' if (p_np < ALPHA) == (p < ALPHA) else 'disagrees'} with ANOVA.",
            "ANOVA says whether at least one group differs, not which specific groups differ.",
        ]

    note = _size_note(n)
    if note:
        facts.append(note)
    return fig, summary, facts, headline


# ---------- category vs category ----------
def _chi_square(df, a, b):
    d = df[[a, b]].dropna().astype(str)
    if d[a].nunique() > 15 or d[b].nunique() > 15:
        raise ValueError("One of these columns has too many categories for a chi-square test.")
    if d[a].nunique() < 2 or d[b].nunique() < 2:
        raise ValueError("Each column needs at least 2 categories.")

    ct = pd.crosstab(d[a], d[b])
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    n = int(ct.values.sum())
    v = float(np.sqrt(chi2 / (n * min(ct.shape[0] - 1, ct.shape[1] - 1))))
    size = _label(v, [0.1, 0.3, 0.5], ["negligible", "small", "medium", "large"])
    low = float((exp < 5).mean())

    exp_df = pd.DataFrame(exp, index=ct.index, columns=ct.columns)
    resid = ((ct - exp_df) / np.sqrt(exp_df)).stack()
    top = resid.abs().idxmax()
    obs_v, exp_v = ct.loc[top], exp_df.loc[top]

    fig = px.imshow(ct, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x=b, y=a, color="Rows"),
                    title=f"{a} vs {b} (counts)")
    table = (pd.crosstab(d[a], d[b], normalize="index") * 100).round(1).reset_index()

    headline = (f"Chi-square: χ² = {chi2:.2f}, p {_fmt_p(p)}, "
                f"Cramér's V = {v:.2f} ({size})")
    facts = [
        f"Test: chi-square test of association between '{a}' and '{b}' on {n} rows.",
        f"χ² = {chi2:.2f}, degrees of freedom = {dof}, p-value {_fmt_p(p)}. "
        f"The result is {_verdict(p)}.",
        f"Effect size (Cramér's V) = {v:.2f}, which is {size}.",
        f"Biggest departure from independence: '{a}' = {top[0]} with '{b}' = {top[1]} "
        f"(observed {obs_v:.0f} rows, expected about {exp_v:.0f}).",
        "The table shows row percentages: each row sums to 100%.",
        "An association does not show that one causes the other.",
    ]
    if low > 0.2:
        facts.append(f"{low:.0%} of cells have fewer than 5 expected rows, "
                     "so treat this result with caution.")
    note = _size_note(n)
    if note:
        facts.append(note)
    return fig, table, facts, headline