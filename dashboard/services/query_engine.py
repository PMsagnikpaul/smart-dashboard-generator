import calendar
import re

import numpy as np
import pandas as pd

from .data_analyzer import profile_dataset


AGGREGATIONS = {"sum", "mean", "count", "min", "max"}
MONTHS = {name.lower(): number for number, name in enumerate(calendar.month_name) if name}
MONTHS.update({name.lower(): number for number, name in enumerate(calendar.month_abbr) if name})


def ask_dataframe(df, question, profile=None):
    question = str(question).strip()
    if not question:
        raise ValueError("Enter a question about your data.")
    if profile is None:
        profile = profile_dataset(df.copy())
    return _answer_question(df, question, profile)


def _answer_question(df, question, profile):
    normalized_question = question.lower()
    work = df.copy()
    applied = []
    date_columns = profile.get("dates", [])
    category_columns = profile.get("categories", [])
    roles = profile.get("roles", {})

    if _asks_missing(normalized_question):
        table = []
        for column in df.columns:
            missing = int(df[column].isna().sum())
            table.append({
                "Column": str(column),
                "Missing values": missing,
                "Missing percent": _fmt(missing / max(len(df), 1) * 100) + "%",
            })
        table.sort(key=lambda row: row["Missing values"], reverse=True)
        chart = {
            "type": "bar",
            "title": "Missing values by column",
            "labels": [row["Column"] for row in table[:12]],
            "values": [row["Missing values"] for row in table[:12]],
            "x_label": "Column",
            "y_label": "Missing values",
        }
        return _result(
            question,
            f"{sum(row['Missing values'] for row in table):,} missing values were found across {len(df.columns)} columns.",
            applied,
            table,
            chart,
            None,
            "Counts include null/empty values parsed as missing by the CSV reader.",
            len(work),
        )

    if _asks_statistics(normalized_question):
        numeric_columns = [
            column for column in profile.get("numeric", [])
            if pd.api.types.is_numeric_dtype(df[column])
        ]
        if not numeric_columns:
            raise ValueError("This dataset has no numeric columns to summarize.")
        rows = []
        for column in numeric_columns[:20]:
            values = pd.to_numeric(df[column], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append({
                "Column": str(column),
                "Count": len(values),
                "Sum": _fmt(values.sum()),
                "Average": _fmt(values.mean()),
                "Minimum": _fmt(values.min()),
                "Maximum": _fmt(values.max()),
            })
        return _result(
            question,
            f"Calculated numerical statistics for {len(rows)} numeric columns.",
            applied,
            rows,
            None,
            None,
            "Statistics are calculated locally from non-missing numeric values.",
            len(df),
        )

    has_date_intent = any(term in normalized_question for term in (
        "last month", "previous month", "this month", "latest month",
        "monthly", "by month", "over time", "in january", "in february",
        "in march", "in april", "in may", "in june", "in july", "in august",
        "in september", "in october", "in november", "in december",
    )) or bool(re.search(r"\b(?:19|20)\d{2}\b", normalized_question))
    if has_date_intent and not date_columns:
        raise ValueError("No date column was found in this dataset, so date-based questions cannot be answered.")

    _apply_date_filters(work, normalized_question, date_columns, applied)
    if applied:
        work = _filter_dates(df, normalized_question, date_columns)

    value_filters = _find_category_filters(work, normalized_question, category_columns)
    compare_requested = any(term in normalized_question for term in ("compare", "versus", " vs ", "between"))
    compared_column = None
    compared_values = []
    if compare_requested:
        by_column = {}
        for column, value in value_filters:
            by_column.setdefault(column, []).append(value)
        compared_column = next((column for column, values in by_column.items() if len(values) >= 2), None)
        if compared_column:
            compared_values = by_column[compared_column]
            work = work[work[compared_column].astype(str).str.lower().isin(
                {value.lower() for value in compared_values}
            )]
            applied.append(f"{compared_column} in {', '.join(compared_values)}")
    for column, value in value_filters:
        if column == compared_column:
            continue
        work = work[work[column].astype(str).str.lower() == value.lower()]
        applied.append(f"{column} = {value}")

    metric = _resolve_metric(normalized_question, df, roles)
    group = _resolve_group(normalized_question, category_columns, roles) or compared_column

    aggregation = _resolve_aggregation(normalized_question)
    rank = _rank_direction(normalized_question)
    if group and metric and rank and aggregation in ("min", "max") and not any(
        term in normalized_question for term in ("maximum value", "minimum value", "highest individual", "lowest individual")
    ):
        aggregation = "sum"
    wants_trend = _asks_trend(normalized_question)
    explicit_group = _asks_grouping(normalized_question, group)

    if wants_trend:
        if not date_columns:
            raise ValueError("This dataset has no detected date/time column, so a monthly trend is unavailable.")
        if metric is None:
            raise ValueError("Name a numeric metric to show its monthly trend.")
        return _trend_result(work, question, date_columns[0], metric, aggregation, applied)

    if group and (explicit_group or rank or any(word in normalized_question for word in ("compare", "distribution", "breakdown"))):
        if metric is None:
            return _group_result(work, question, group, "count", "count", rank, applied)
        return _group_result(work, question, group, metric, aggregation, rank, applied)

    if metric:
        return _aggregate_result(work, question, metric, aggregation, applied)

    if group:
        return _group_result(work, question, group, "count", "count", rank, applied)

    if _asks_preview(normalized_question):
        preview = work.head(20)
        return _result(
            question,
            f"Showing {min(len(work), 20):,} rows from {len(work):,} matching records.",
            applied,
            _records(preview),
            None,
            None,
            "The table is limited to the first 20 matching records.",
            len(work),
        )

    raise ValueError(
        "I couldn't map that question to a supported field or operation. "
        "Try a column name with a total, average, minimum, maximum, category comparison, trend, or missing-value question."
    )


def _asks_statistics(question):
    return any(term in question for term in (
        "key numerical statistics", "numerical statistics", "numeric statistics",
        "descriptive statistics", "summary statistics", "statistics of all",
    ))


def _asks_missing(question):
    return any(term in question for term in ("missing", "null", "empty value", "blank value", "data quality"))


def _asks_preview(question):
    return any(term in question for term in ("show rows", "preview", "list records", "show records"))


def _asks_trend(question):
    return any(term in question for term in ("trend", "over time", "monthly", "by month", "each month", "per month"))


def _asks_grouping(question, group):
    if group is None:
        return False
    return any(term in question for term in (" by ", " per ", " each ", "group", "breakdown", "distribution", "compare", "versus", " vs "))


def _resolve_metric(question, df, roles):
    normalized = _normalize(question)
    for column in df.columns:
        name = _normalize(column)
        if name and f" {name} " in f" {normalized} " and pd.api.types.is_numeric_dtype(df[column]):
            return column

    # Resolve explicit business intent before generic metric fallbacks.
    # "products sold" means quantity/units, not revenue.
    quantity_intent = any(term in question for term in (
        "product", "products", "item", "items", "units", "quantity", "qty"
    )) and any(term in question for term in ("sold", "sell", "quantity", "units", "how many", "most", "maximum", "highest"))
    if quantity_intent:
        candidate = _first(roles, "quantity")
        if candidate is not None:
            return candidate

    aliases = {
        "revenue": ("revenue", "sales", "turnover"),
        "profit": ("profit", "earnings", "net income"),
        "quantity": ("quantity", "units sold", "qty", "units", "products sold", "items sold"),
        "salary": ("salary", "compensation", "wage", "pay"),
        "monetary": ("amount", "cost", "price", "expense", "balance", "payment"),
    }
    for role, terms in aliases.items():
        if any(term in question for term in terms):
            candidate = _first(roles, role)
            if candidate is not None:
                return candidate

    explicit_role_terms = {
        "salary": ("salary", "compensation", "wage", "pay"),
        "profit": ("profit", "earnings", "net income"),
        "revenue": ("revenue", "sales", "turnover"),
        "quantity": ("quantity", "units sold", "qty", "units", "products sold", "items sold"),
    }
    for role, terms in explicit_role_terms.items():
        if any(term in question for term in terms) and _first(roles, role) is None:
            # Do not silently substitute an unrelated numeric column (e.g. revenue for salary).
            raise ValueError(f"I couldn't find a numeric {role}-like column in this dataset.")

    metric_intent = any(term in question for term in (
        "total", "sum", "average", "mean", "avg", "minimum", "maximum",
        "highest", "lowest", "maximum", "statistics", "trend", "over time",
    ))
    if not metric_intent:
        return None
    for role in ("revenue", "profit", "salary", "monetary", "quantity", "metric"):
        candidate = _first(roles, role)
        if candidate is not None:
            if role == "metric":
                mentioned = [
                    column for column in roles.get("metric", [])
                    if _normalize(column) in normalized
                ]
                if mentioned:
                    return mentioned[0]
                continue
            return candidate
    return None


def _resolve_group(question, category_columns, roles):
    normalized = _normalize(question)
    mentioned = [
        column for column in category_columns
        if _normalize(column) and f" {_normalize(column)} " in f" {normalized} "
    ]
    if mentioned:
        return mentioned[0]
    if any(term in question for term in ("region", "country", "city", "state", "location")):
        return _first(roles, "geography")
    if any(term in question for term in ("department", "team")):
        return _first(roles, "department")
    if any(term in question for term in ("channel", "platform")):
        return _first(roles, "channel")
    if any(term in question for term in ("category", "categories", "segment", "class")):
        return _first(roles, "business_category") or _first(roles, "category")
    if any(term in question for term in ("product", "item")):
        return _first(roles, "product")
    if any(term in question for term in ("compare", "by ", " per ", "each ")):
        for role in ("geography", "business_category", "department", "channel", "product"):
            candidate = _first(roles, role)
            if candidate:
                return candidate
        return category_columns[0] if category_columns else None
    return None


def _resolve_aggregation(question):
    if any(term in question for term in ("average", "mean", "avg")):
        return "mean"
    if any(term in question for term in ("minimum", "lowest", "least", "smallest")):
        return "min"
    if any(term in question for term in ("maximum", "highest", "most", "largest", "top")):
        return "max"
    if any(term in question for term in ("count", "how many", "number of")):
        return "count"
    return "sum"


def _rank_direction(question):
    if any(term in question for term in ("lowest", "least", "smallest", "bottom")):
        return "asc"
    if any(term in question for term in ("highest", "maximum", "most", "largest", "top", "best", "rank")):
        return "desc"
    return None


def _find_category_filters(df, question, category_columns):
    matches = []
    for column in category_columns:
        values = sorted(
            (str(value) for value in df[column].dropna().unique()),
            key=len,
            reverse=True,
        )
        for value in values:
            if len(value) < 2:
                continue
            if re.search(rf"(?<!\w){re.escape(value)}(?!\w)", question, flags=re.IGNORECASE):
                matches.append((column, value))
    matches.sort(key=lambda item: len(item[1]), reverse=True)
    selected = []
    used_columns = {}
    compare_requested = any(term in question for term in ("compare", "versus", " vs ", "between"))
    for match in matches:
        max_per_column = 2 if compare_requested else 1
        if used_columns.get(match[0], 0) < max_per_column:
            selected.append(match)
            used_columns[match[0]] = used_columns.get(match[0], 0) + 1
    return selected


def _apply_date_filters(df, question, date_columns, applied):
    if not date_columns:
        return
    relative_month = any(term in question for term in ("last month", "previous month", "this month", "latest month"))
    date_phrase = any(term in question for term in (" in ", " during ", " after ", " before ", " from ", " between "))
    if not relative_month and not date_phrase:
        return
    years = re.findall(r"\b(?:19|20)\d{2}\b", question)
    month_hits = [(month, number) for month, number in MONTHS.items() if re.search(rf"\b{month}\b", question)]
    if relative_month or years or month_hits or re.search(r"\b\d{4}-\d{2}-\d{2}\b", question):
        label = "latest available month" if relative_month else "requested period"
        applied.append(f"Date filter on {date_columns[0]} ({label})")


def _filter_dates(df, question, date_columns):
    if not date_columns:
        return df
    column = date_columns[0]
    dates = pd.to_datetime(df[column], errors="coerce")
    mask = dates.notna()
    if any(term in question for term in ("last month", "previous month", "this month", "latest month")):
        valid_dates = dates.dropna()
        if not valid_dates.empty:
            latest_period = valid_dates.max().to_period("M")
            target_period = latest_period - 1 if any(term in question for term in ("last month", "previous month")) else latest_period
            mask &= dates.dt.to_period("M") == target_period
    year_hits = [int(value) for value in re.findall(r"\b(?:19|20)\d{2}\b", question)]
    month_hits = sorted({number for month, number in MONTHS.items() if re.search(rf"\b{month}\b", question)})
    if year_hits:
        mask &= dates.dt.year.isin(year_hits)
    if month_hits:
        month_range = any(term in question for term in (" from ", " between ", " through ", " until ", " to "))
        if month_range and len(month_hits) >= 2:
            mask &= dates.dt.month.between(month_hits[0], month_hits[-1])
        else:
            mask &= dates.dt.month.isin(month_hits)

    iso_dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", question)
    if len(iso_dates) >= 2:
        start, end = pd.to_datetime(iso_dates[0]), pd.to_datetime(iso_dates[1])
        mask &= dates.between(min(start, end), max(start, end))
    elif iso_dates and "after" in question:
        mask &= dates >= pd.to_datetime(iso_dates[0])
    elif iso_dates and "before" in question:
        mask &= dates <= pd.to_datetime(iso_dates[0])
    return df[mask]


def _group_result(df, question, group, metric, aggregation, rank, applied):
    if group not in df.columns:
        raise ValueError("The requested grouping field was not found in this dataset.")
    if metric == "count":
        result = df.groupby(group, dropna=True).size().rename("result").reset_index()
        aggregation = "count"
    else:
        if metric is None or metric not in df.columns:
            raise ValueError("Name a supported metric to compare across categories.")
        if not pd.api.types.is_numeric_dtype(df[metric]):
            raise ValueError(f"{metric} is not numeric, so this aggregation cannot be calculated.")
        if aggregation == "count":
            result = df.groupby(group, dropna=True)[metric].count().rename("result").reset_index()
        else:
            result = df.groupby(group, dropna=True)[metric].agg(aggregation).rename("result").reset_index()
    result = result.sort_values("result", ascending=(rank == "asc") if rank else False)
    limit = min(20, max(1, _requested_limit(question)))
    result = result.head(limit)
    if result.empty:
        sentence = f"No matching records were found for the requested grouping by {group}."
        chart = None
    else:
        top = result.iloc[0]
        metric_label = None if metric == "count" else metric
        operation_label = "number of records" if metric == "count" else f"{aggregation} of {metric_label or 'records'}"
        sentence = f"{top[group]} has the {'lowest' if rank == 'asc' else 'highest'} {operation_label} ({_fmt(top['result'])})."
        chart = {
            "type": "bar",
            "title": f"{aggregation.title()} of {metric_label or 'records'} by {group}",
            "labels": [str(value) for value in result[group]],
            "values": [_safe_num(value) for value in result["result"]],
            "x_label": str(group),
            "y_label": str(metric_label or "Records"),
        }
    return _result(
        question, sentence, applied, _records(result), chart,
        {"column": group, "aggregation": aggregation, "metric": None if metric == "count" else metric},
        f"Grouped by {group}; aggregation uses {len(df):,} matching records.",
        len(df),
    )


def _aggregate_result(df, question, metric, aggregation, applied):
    if metric not in df.columns:
        raise ValueError("The requested metric was not found in this dataset.")
    series = df[metric]
    if aggregation != "count" and not pd.api.types.is_numeric_dtype(series):
        raise ValueError(f"{metric} is not numeric, so {aggregation} cannot be calculated.")
    if aggregation == "count":
        value = series.count()
    elif aggregation == "sum":
        value = pd.to_numeric(series, errors="coerce").sum(min_count=1)
    else:
        values = pd.to_numeric(series, errors="coerce").dropna()
        if values.empty:
            raise ValueError(f"No numeric values are available in {metric}.")
        value = getattr(values, aggregation)()
    sentence = f"The {aggregation} of {metric} is {_fmt(value)} across {len(df):,} matching records."
    table = [{"Metric": f"{aggregation.title()} of {metric}", "Value": _fmt(value), "Records": len(df)}]
    return _result(
        question, sentence, applied, table, None,
        {"column": None, "aggregation": aggregation, "metric": metric},
        f"Calculated directly from {metric} in {len(df):,} matching rows.",
        len(df),
    )


def _trend_result(df, question, date_column, metric, aggregation, applied):
    if aggregation == "count":
        raise ValueError("Monthly trends require a numeric sum, average, minimum, or maximum metric.")
    if not pd.api.types.is_numeric_dtype(df[metric]):
        raise ValueError(f"{metric} is not numeric, so a monthly trend cannot be calculated.")
    temp = df[[date_column, metric]].copy()
    temp[date_column] = pd.to_datetime(temp[date_column], errors="coerce")
    temp[metric] = pd.to_numeric(temp[metric], errors="coerce")
    temp = temp.dropna().set_index(date_column).resample("MS")[metric].agg(aggregation).dropna().tail(24).reset_index()
    table = _records(temp)
    chart = {
        "type": "line",
        "title": f"{metric} by month",
        "labels": [str(value)[:10] for value in temp[date_column]],
        "values": [_safe_num(value) for value in temp[metric]],
        "x_label": date_column,
        "y_label": metric,
    }
    sentence = f"Showing the monthly {aggregation} of {metric} across {len(temp):,} periods."
    return _result(
        question, sentence, applied, table, chart,
        {"column": date_column, "aggregation": aggregation, "metric": metric},
        "Dates are grouped into calendar months; empty months are omitted.",
        len(df),
    )


def _result(question, answer, applied, table, chart, grouping_metric, note, record_count):
    grouping_metric = grouping_metric or {"column": None, "aggregation": None, "metric": None}
    grouping = grouping_metric.get("column")
    metric = grouping_metric.get("metric")
    aggregation = grouping_metric.get("aggregation")
    return {
        "question": question,
        "answer": answer,
        "applied": applied,
        "grouping": grouping,
        "metric": {"column": metric, "aggregation": aggregation},
        "table": table,
        "chart": chart,
        "note": note,
        "records": record_count,
    }


def _records(frame):
    safe = frame.head(20).copy()
    return [{str(key): _fmt(value) for key, value in row.items()} for row in safe.to_dict(orient="records")]


def _requested_limit(question):
    match = re.search(r"\btop\s+(\d{1,2})\b", question)
    return int(match.group(1)) if match else 10


def _first(roles, key):
    values = roles.get(key, [])
    return values[0] if values else None


def _normalize(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _safe_num(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else 0
    except (TypeError, ValueError):
        return 0


def _fmt(value):
    try:
        if pd.isna(value):
            return "—"
        if isinstance(value, (int, np.integer)):
            return f"{value:,}"
        if isinstance(value, (float, np.floating)):
            return f"{value:,.2f}"
        if hasattr(value, "isoformat"):
            return str(value)[:19]
        return str(value)
    except (TypeError, ValueError):
        return str(value)
