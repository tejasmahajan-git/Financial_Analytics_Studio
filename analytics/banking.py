"""Parser for Bloomberg-style 'financial highlights' worksheets."""
import re

import pandas as pd

_FY = re.compile(r"^\s*FY\s*\d{4}", re.I)
_SKIP = re.compile(r"months ending|^source\b", re.I)


def _header_row(df):
    for i in range(min(len(df), 20)):
        if sum(bool(_FY.match(str(v))) for v in df.iloc[i]) >= 3:
            return i
    return 3  # layout of the bundled IDFC workbook


def banking_dashboard(df):
    """Long-form table: Metric, Field, Period, Value, Estimate.

    Expects metric names in column 0, the Bloomberg field mnemonic in column 1, period labels
    in a header row (auto-detected) and values to the right. Repeated labels such as 'Margin %'
    are prefixed with the metric they belong to.
    """
    if len(df) < 5 or df.shape[1] < 4:
        raise ValueError("Expected a Bloomberg financial-highlights layout with period labels in a header row and values below.")
    hdr = _header_row(df)
    periods = {j: str(df.iloc[hdr, j]).strip() for j in range(2, df.shape[1])
               if pd.notna(df.iloc[hdr, j]) and str(df.iloc[hdr, j]).strip()}
    if not periods:
        raise ValueError("Could not find period labels (e.g. 'FY 2024') in the worksheet.")

    labels = {}
    for i in range(hdr + 1, len(df)):
        name = str(df.iloc[i, 0]).strip()
        if name and name.lower() != "nan" and not _SKIP.search(name):
            labels[i] = name
    counts = pd.Series(list(labels.values())).value_counts()

    rows, parent = [], None
    for i, name in labels.items():
        if counts[name] > 1:
            metric = f"{parent} · {name}" if parent else name
        else:
            metric, parent = name, name
        field = df.iloc[i, 1] if df.shape[1] > 1 else None
        field = "" if pd.isna(field) else str(field)
        for j, period in periods.items():
            val = pd.to_numeric(df.iloc[i, j], errors="coerce")
            if pd.notna(val):
                rows.append({"Metric": metric, "Field": field, "Period": period, "Value": float(val),
                             "Estimate": period.lower().endswith("est")})
    if not rows:
        raise ValueError("No numeric financial metric rows found. Check that the correct worksheet and header rows were selected.")
    out = pd.DataFrame(rows)
    out["Period"] = pd.Categorical(out["Period"], categories=list(dict.fromkeys(periods.values())), ordered=True)
    return out
