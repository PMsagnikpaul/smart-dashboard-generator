import numpy as np
import pandas as pd


PALETTE = ["#2563EB", "#06B6D4", "#8B5CF6", "#F59E0B", "#10B981", "#F43F5E", "#64748B", "#84CC16"]


def generate_charts(df, profile):
    charts = []
    roles = profile.get("roles", {})
    chartable = {item["name"] for item in profile["profiles"] if item["chartable"]}
    metrics = _ordered_metrics(profile, chartable)
    if not metrics:
        metrics = [col for col in profile.get("numeric", []) if col in chartable]
    categories = [col for col in profile.get("categories", []) if col in chartable]
    dates = [col for col in profile.get("dates", []) if col in chartable]
    primary_metric = metrics[0] if metrics else None
    aggregation = _metric_aggregation(profile, primary_metric) if primary_metric else "sum"

    if dates and primary_metric:
        date_col = dates[0]
        temp = df[[date_col, primary_metric]].dropna().copy()
        temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
        temp = temp.dropna(subset=[date_col])
        if len(temp):
            temp["_period"] = temp[date_col].dt.to_period("M").astype(str)
            grouped = temp.groupby("_period", as_index=False)[primary_metric].agg(aggregation).sort_values("_period").tail(24)
            charts.append(_chart(
                "line", f"{aggregation.title()} {primary_metric} over time", date_col, primary_metric,
                grouped["_period"].tolist(), _nums(grouped[primary_metric].tolist())
            ))

    group_columns = []
    for role in ("geography", "business_category", "channel", "department", "product"):
        column = _first(roles, role)
        if column and column in categories and column not in group_columns:
            group_columns.append(column)
    for column in categories:
        if column not in group_columns:
            group_columns.append(column)

    if primary_metric:
        for group_col in group_columns[:3]:
            grouped = df.groupby(group_col, dropna=True)[primary_metric].agg(aggregation).sort_values(ascending=False).head(8)
            if len(grouped):
                charts.append(_chart(
                    "bar", f"{aggregation.title()} {primary_metric} by {group_col}", group_col, primary_metric,
                    [str(value) for value in grouped.index], _nums(grouped.tolist())
                ))

    department = _first(roles, "department")
    if profile.get("domain") == "Human Resources" and department and department in categories:
        counts = df[department].value_counts().head(8)
        if len(counts):
            charts.append(_chart(
                "doughnut", f"Employee distribution by {department}", department, "Employees",
                [str(value) for value in counts.index], [int(value) for value in counts.values]
            ))

    if categories and (not primary_metric or len(charts) < 2):
        column = group_columns[0] if group_columns else categories[0]
        counts = df[column].value_counts().head(8)
        if len(counts):
            charts.append(_chart(
                "doughnut", f"{column} distribution", column, "Records",
                [str(value) for value in counts.index], [int(value) for value in counts.values]
            ))

    if len(metrics) >= 2:
        x, y = metrics[:2]
        temp = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna().head(250)
        if len(temp):
            charts.append({
                "type": "scatter",
                "title": f"{y} vs {x}",
                "x_label": str(x),
                "y_label": str(y),
                "points": [{"x": float(a), "y": float(b)} for a, b in temp.values],
            })
    return charts[:5]


def _ordered_metrics(profile, chartable):
    roles = profile.get("roles", {})
    result = []
    for role in ("revenue", "profit", "salary", "monetary", "quantity"):
        result.extend(col for col in roles.get(role, []) if col in chartable and col not in result)
    result.extend(col for col in roles.get("metric", []) if col in chartable and col not in result)
    return result


def _first(roles, role):
    values = roles.get(role, [])
    return values[0] if values else None


def _metric_aggregation(profile, column):
    roles = profile.get("roles", {})
    additive_roles = ("revenue", "profit", "quantity", "monetary")
    if any(column in roles.get(role, []) for role in additive_roles):
        return "sum"
    return "mean"


def _chart(kind, title, xlabel, ylabel, labels, values):
    return {
        "type": kind,
        "title": title,
        "x_label": str(xlabel),
        "y_label": str(ylabel),
        "labels": labels,
        "values": values,
        "colors": PALETTE[:len(labels)],
    }


def _nums(values):
    return [float(value) if np.isfinite(float(value)) else 0 for value in values]
