import re

import numpy as np
import pandas as pd


ROLE_HINTS = {
    "identifier": ("id", "uuid", "key", "identifier", "code", "reference"),
    "revenue": ("revenue", "sales", "turnover", "gross amount", "net sales"),
    "profit": ("profit", "earnings", "net income", "loss"),
    "quantity": ("quantity", "qty", "units sold", "items sold", "volume"),
    "salary": ("salary", "compensation", "wage", "pay", "remuneration", "stipend"),
    "monetary": ("amount", "cost", "price", "expense", "budget", "balance", "payment"),
    "geography": ("region", "country", "city", "state", "province", "location", "territory", "market"),
    "customer": ("customer", "client", "buyer", "subscriber", "consumer"),
    "employee": ("employee", "staff", "worker", "personnel", "headcount"),
    "department": ("department", "division", "team", "business unit"),
    "product": ("product", "item", "sku", "goods", "service"),
    "channel": ("channel", "platform", "source", "medium"),
    "attrition": ("attrition", "turnover", "resignation", "terminated", "left company"),
    "feedback": ("feedback", "review", "rating", "sentiment", "satisfaction", "comment"),
    "healthcare": ("patient", "diagnosis", "treatment", "clinical", "medical", "hospital", "condition", "glucose", "bmi", "blood pressure", "heart rate"),
    "inventory": ("inventory", "stock", "warehouse", "supplier", "reorder"),
    "finance": ("account", "transaction", "invoice", "debit", "credit", "portfolio", "fiscal"),
    "date": ("date", "time", "timestamp", "joined", "hire", "created", "updated"),
}


def _normalized(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _has_hint(name, hints):
    normalized = f" {_normalized(name)} "
    return any(f" {_normalized(hint)} " in normalized for hint in hints)


def _is_identifier(name, series, unique):
    ratio = unique / max(series.notna().sum(), 1)
    if _has_hint(name, ROLE_HINTS["identifier"]):
        return ratio >= 0.5
    return False


def _looks_categorical(name):
    return _has_hint(name, (
        "category", "segment", "class", "type", "status", "region", "country",
        "city", "state", "department", "channel", "team", "priority", "gender",
    ))


def _date_values(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce", format="mixed")


def _classify_domain(roles, profiles, df):
    names = [_normalized(item["name"]) for item in profiles]
    sample_terms = set()
    for column in df.columns:
        if not pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_datetime64_any_dtype(df[column]):
            for value in df[column].dropna().head(5).astype(str):
                sample_terms.update(_normalized(value).split())
    scores = {
        "Sales & Revenue": 0,
        "Human Resources": 0,
        "Finance": 0,
        "Inventory": 0,
        "Customer Feedback": 0,
        "Healthcare": 0,
    }

    def contains(*terms):
        return sum(any(term in name.split() for term in terms) for name in names)

    scores["Sales & Revenue"] += (
        3 * bool(roles["revenue"])
        + 2 * bool(roles["profit"])
        + bool(roles["quantity"])
        + bool(roles["product"])
        + bool(roles["channel"])
        + bool(roles["geography"])
        + contains("order", "sale", "sales")
        + bool(roles["channel"] and sample_terms & {"online", "retail", "wholesale", "ecommerce", "marketplace"})
    )
    scores["Human Resources"] += (
        3 * bool(roles["salary"])
        + 2 * bool(roles["employee"])
        + bool(roles["department"])
        + bool(roles["attrition"])
        + contains("tenure", "hire", "hired", "employee")
        + bool(roles["attrition"] and sample_terms & {"resigned", "terminated", "departed", "attrited"})
    )
    scores["Finance"] += (
        2 * bool(roles["monetary"])
        + 2 * bool(roles["finance"])
        + bool(roles["profit"])
        + contains("account", "transaction", "invoice", "balance", "expense", "budget")
        + bool(roles["finance"] and sample_terms & {"debit", "credit", "loan", "invoice"})
    )
    scores["Inventory"] += (
        2 * bool(roles["inventory"])
        + 2 * bool(roles["quantity"])
        + bool(roles["product"])
        + contains("stock", "warehouse", "supplier", "reorder")
        + bool(roles["inventory"] and sample_terms & {"available", "reserved", "reorder"})
    )
    scores["Customer Feedback"] += (
        3 * bool(roles["feedback"])
        + 2 * bool(roles["customer"])
        + contains("review", "rating", "sentiment", "satisfaction", "feedback")
        + bool(roles["feedback"] and sample_terms & {"positive", "negative", "neutral", "satisfied", "dissatisfied"})
    )
    scores["Healthcare"] += (
        2 * bool(roles["healthcare"])
        + bool(roles["customer"])
        + contains("patient", "diagnosis", "treatment", "clinical", "medical", "hospital", "glucose", "bmi", "blood", "heart")
        + bool(roles["healthcare"] and sample_terms & {"diagnosis", "treatment", "prescription"})
    )

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best, second = ranked[0], ranked[1]
    if best[1] < 4 or best[1] - second[1] < 2:
        return "General-purpose dataset", 0.0, scores
    confidence = min(0.99, round(0.55 + (best[1] - second[1]) * 0.08 + best[1] * 0.035, 2))
    return best[0], confidence, scores


def profile_dataset(df):
    profiles = []
    numeric, dates, categories, text, booleans, ids = [], [], [], [], [], []
    roles = {key: [] for key in ROLE_HINTS}
    roles.update({"category": [], "business_category": [], "metric": []})

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        null_pct = float(series.isna().mean() * 100)
        unique = int(non_null.nunique())
        name = str(col)
        kind = "text"
        parsed_dates = None

        if pd.api.types.is_bool_dtype(series):
            kind = "boolean"
        elif pd.api.types.is_numeric_dtype(series):
            explicit_id = _has_hint(name, ("id", "uuid", "key", "identifier"))
            if explicit_id and _is_identifier(name, series, unique):
                kind = "id"
            elif _looks_categorical(name) and unique <= 50:
                kind = "category"
            elif _is_identifier(name, series, unique):
                kind = "id"
            else:
                kind = "numeric"
        elif len(non_null):
            parsed_dates = _date_values(non_null.head(500))
            if len(parsed_dates) and parsed_dates.notna().mean() >= 0.8 and unique > 1:
                kind = "date"
                df[col] = _date_values(series)
            elif _is_identifier(name, series, unique):
                kind = "id"
            elif unique <= min(50, max(10, int(len(non_null) * 0.2))) and (
                unique <= 1 or unique / max(len(non_null), 1) <= 0.5 or _looks_categorical(name)
            ):
                kind = "category"

        if kind == "numeric":
            numeric.append(col)
        elif kind == "date":
            dates.append(col)
        elif kind == "category":
            categories.append(col)
        elif kind == "text":
            text.append(col)
        elif kind == "boolean":
            booleans.append(col)
        elif kind == "id":
            ids.append(col)

        for role, hints in ROLE_HINTS.items():
            if role == "identifier" and kind != "id":
                continue
            if role in ("revenue", "profit", "quantity", "salary", "monetary") and kind != "numeric":
                continue
            if role in ("geography", "customer", "employee", "department", "product", "channel",
                        "attrition") and kind not in (
                            "category", "text", "boolean", "id"
                        ):
                continue
            if role in ("feedback", "healthcare", "inventory", "finance") and kind == "date":
                continue
            if role == "date" and kind != "date":
                continue
            if _has_hint(name, hints):
                roles[role].append(col)
            elif role == "attrition" and "status" in _normalized(name):
                values = {_normalized(value) for value in non_null.astype(str).head(100)}
                if values & {"left", "departed", "terminated", "resigned", "quit", "attrited"}:
                    roles[role].append(col)

        if kind == "category" and col not in roles["category"]:
            roles["category"].append(col)
        if kind in ("category", "text") and _has_hint(name, ("category", "segment", "class", "product type")):
            roles["business_category"].append(col)
        if kind == "numeric" and not _has_hint(name, ROLE_HINTS["identifier"]):
            roles["metric"].append(col)

        profiles.append({
            "name": name,
            "type": kind,
            "null_count": int(series.isna().sum()),
            "null_pct": round(null_pct, 1),
            "unique": unique,
            "chartable": null_pct <= 50 and kind not in ("text", "id"),
        })

    domain, confidence, domain_scores = _classify_domain(roles, profiles, df)
    return {
        "profiles": profiles,
        "numeric": numeric,
        "dates": dates,
        "categories": categories,
        "text": text,
        "booleans": booleans,
        "ids": ids,
        "roles": roles,
        "domain": domain,
        "classification_confidence": confidence,
        "domain_scores": domain_scores,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }


def compact_profile(df, profile):
    stats = {}
    metric_columns = profile["roles"].get("metric") or profile["numeric"]
    for col in metric_columns[:12]:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series):
            stats[str(col)] = {
                "count": int(series.count()),
                "sum": _num(series.sum()),
                "mean": _num(series.mean()),
                "median": _num(series.median()),
                "min": _num(series.min()),
                "max": _num(series.max()),
                "std": _num(series.std()),
            }

    distributions = {}
    for col in profile["categories"][:8]:
        distributions[str(col)] = {
            str(key): int(value)
            for key, value in df[col].value_counts().head(8).items()
        }

    date_ranges = {}
    for col in profile["dates"][:5]:
        series = _date_values(df[col]).dropna()
        if len(series):
            date_ranges[str(col)] = {"min": str(series.min()), "max": str(series.max())}

    top_grouped_results = {}
    priority_roles = ("geography", "product", "channel", "department", "category")
    metrics = profile["roles"].get("revenue") or profile["roles"].get("salary") or profile["roles"].get("metric", [])
    for role in priority_roles:
        for group_col in profile["roles"].get(role, [])[:2]:
            metric_col = next((col for col in metrics if col in df.columns), None)
            if metric_col:
                grouped = df.groupby(group_col, dropna=True)[metric_col].sum().nlargest(5)
                top_grouped_results[str(group_col)] = [
                    {"group": str(key), "value": _num(value)}
                    for key, value in grouped.items()
                ]

    sample = df.head(5).copy()
    sample = sample.astype(object).where(pd.notna(sample), None)
    sample_records = []
    for row in sample.to_dict(orient="records"):
        sample_records.append({
            str(key): _sample_value(value)
            for key, value in list(row.items())[:20]
        })

    return {
        "dataset_type": profile["domain"],
        "classification_confidence": profile["classification_confidence"],
        "rows": profile["rows"],
        "columns": profile["columns"],
        "missing": profile["missing"],
        "duplicates": profile["duplicates"],
        "column_types": [
            {"name": item["name"], "type": item["type"], "missing_pct": item["null_pct"]}
            for item in profile["profiles"][:50]
        ],
        "semantic_roles": {
            key: [str(value) for value in values]
            for key, values in profile["roles"].items() if values
        },
        "numeric_stats": stats,
        "category_distributions": distributions,
        "date_ranges": date_ranges,
        "top_grouped_results": top_grouped_results,
        "sample_records": sample_records,
    }


def _sample_value(value):
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _num(value):
    value = float(value)
    return round(value, 3) if np.isfinite(value) else None
