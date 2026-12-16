"""File loading and small data helpers shared by the app."""
import pandas as pd


def sheet_names(file):
    """Worksheet names of an uploaded Excel file."""
    if hasattr(file, "seek"):
        file.seek(0)
    return pd.ExcelFile(file).sheet_names


def load_file(file, sheet_name=0, header=True):
    """Read an uploaded CSV/XLSX file.

    header=False keeps the sheet exactly as laid out (needed for Bloomberg-style extracts).
    """
    name = getattr(file, "name", str(file)).lower()
    hdr = 0 if header else None
    if hasattr(file, "seek"):
        file.seek(0)
    if name.endswith(".csv"):
        for enc in ("utf-8-sig", "latin-1"):
            try:
                if hasattr(file, "seek"):
                    file.seek(0)
                df = pd.read_csv(file, header=hdr, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
    else:
        df = pd.read_excel(file, sheet_name=sheet_name, header=hdr)
    if header:
        df.columns = [str(c) for c in df.columns]
    return df


def numeric_columns(df):
    return df.select_dtypes(include="number").columns.tolist()


def guess_date_column(df):
    """Index of the most likely date column (0 if nothing obvious)."""
    cols = list(df.columns)
    for i, c in enumerate(cols):
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return i
    for i, c in enumerate(cols):
        if any(k in str(c).lower() for k in ("date", "time", "period")):
            return i
    return 0


def guess_price_column(df, exclude=None):
    """Index (within columns other than `exclude`) of the likely price column."""
    cols = [c for c in df.columns if c != exclude]
    for key in ("adj", "close", "price", "last"):
        for i, c in enumerate(cols):
            if key in str(c).lower():
                return i
    return 0


def sort_by_time(df, col):
    """Sort rows chronologically by `col` (parsed as dates unless already numeric)."""
    s = df[col]
    if pd.api.types.is_numeric_dtype(s):
        key = s
    else:
        parsed = pd.to_datetime(s, errors="coerce")
        key = parsed if parsed.notna().mean() > 0.8 else s
    return df.assign(_sort_key=key).sort_values("_sort_key", kind="stable").drop(columns="_sort_key")


def arrow_safe(df):
    """Make mixed-type object columns displayable (Streamlit serialises via Arrow)."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object and pd.api.types.infer_dtype(out[c], skipna=True).startswith("mixed"):
            out[c] = out[c].astype(str)
    out.columns = [str(c) for c in out.columns]
    return out
