import io
import pandas as pd

MAX_ROWS_FOR_PREVIEW = 20

def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    if not raw:
        raise ValueError("The uploaded CSV is empty.")
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            frame = pd.read_csv(io.BytesIO(raw), encoding=encoding, low_memory=False)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError:
            raise ValueError("The CSV does not contain any data.")
        except Exception as exc:
            raise ValueError(f"Could not read this CSV: {exc}")
    else:
        raise ValueError(f"Could not decode the CSV file: {last_error}")
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("The CSV has headers but no data rows.")
    # Clean common currency/number formatting without changing ordinary text columns.
    for col in frame.columns:
        if frame[col].dtype == object:
            cleaned = frame[col].astype(str).str.strip()
            candidate = cleaned.str.replace(r"[$€£₹,\s]", "", regex=True)
            numeric = pd.to_numeric(candidate, errors="coerce")
            nonempty = frame[col].notna().sum()
            if nonempty and numeric.notna().sum() / nonempty >= 0.85:
                frame[col] = numeric
    frame.columns = [str(c).strip() or f"Column_{i+1}" for i, c in enumerate(frame.columns)]
    return frame

def preview_records(df):
    safe = df.head(MAX_ROWS_FOR_PREVIEW).copy()
    safe = safe.astype(object).where(pd.notna(safe), None)
    return {"columns": [str(c) for c in safe.columns],
            "rows": [[_safe(v) for v in row] for row in safe.values.tolist()]}

def _safe(value):
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (int, float, bool, str)):
        return value
    return str(value)
