import numpy as np
import pandas as pd


def generate_kpis(df, profile):
    kpis = [
        {"label": "Total records", "value": _fmt(len(df)), "subtitle": "Rows in this dataset", "icon": "bi-table"}
    ]
    roles = profile.get("roles", {})
    domain = profile.get("domain", "General-purpose dataset")

    revenue = _numeric_series(df, _first(roles, "revenue"))
    profit = _numeric_series(df, _first(roles, "profit"))
    quantity = _numeric_series(df, _first(roles, "quantity"))
    salary = _numeric_series(df, _first(roles, "salary"))

    if domain == "Sales & Revenue":
        if revenue is not None:
            kpis.append(_kpi("Total Revenue", revenue.sum(), "Sum of detected revenue", "bi-currency-exchange"))
        if profit is not None:
            kpis.append(_kpi("Total Profit", profit.sum(), "Sum of detected profit", "bi-graph-up-arrow"))
            if revenue is not None and revenue.sum() != 0:
                margin = profit.sum() / revenue.sum() * 100
                kpis.append(_kpi("Profit margin", margin, "Total profit divided by total revenue", "bi-percent", suffix="%"))
        if quantity is not None:
            kpis.append(_kpi("Total units sold", quantity.sum(), "Sum of detected quantity", "bi-box-seam"))
        if revenue is not None:
            order_id = _first(roles, "identifier")
            order_id = order_id if order_id and _name_suggests_order(order_id) else None
            average = revenue.sum() / df[order_id].nunique() if order_id and df[order_id].nunique() else revenue.mean()
            label = "Average order value" if order_id else "Average revenue per record"
            kpis.append(_kpi(label, average, "Revenue divided by distinct orders" if order_id else "Average detected revenue", "bi-receipt"))
            for role, label in (("geography", "region"), ("business_category", "category"), ("channel", "channel"), ("product", "product")):
                column = _first(roles, role)
                if column is None or column not in df.columns:
                    continue
                totals = df.groupby(column, dropna=True)[revenue.name].sum()
                if len(totals):
                    leader = totals.idxmax()
                    kpis.append({
                        "label": f"Highest revenue {label}",
                        "value": str(leader),
                        "subtitle": f"{_fmt(totals.loc[leader])} across {column}",
                        "icon": "bi-trophy",
                    })
    elif domain == "Human Resources":
        kpis[0] = {"label": "Total employees", "value": _fmt(len(df)), "subtitle": "Records in this dataset", "icon": "bi-people"}
        if salary is not None and len(salary):
            kpis.append(_kpi("Average salary", salary.mean(), "Average detected compensation", "bi-cash-stack"))
            kpis.append(_kpi("Highest salary", salary.max(), "Highest detected compensation", "bi-trophy"))
        department = _first(roles, "department")
        if department:
            kpis.append({
                "label": "Departments",
                "value": _fmt(df[department].nunique()),
                "subtitle": f"Distinct values in {department}",
                "icon": "bi-diagram-3",
            })
        attrition = _attrition_rate(df, roles)
        if attrition is not None:
            kpis.append(_kpi("Employee attrition", attrition, "Estimated from attrition status values", "bi-person-dash", suffix="%"))
    else:
        priority = roles.get("monetary", []) + roles.get("quantity", []) + roles.get("metric", [])
        seen = set()
        for column in priority:
            if column in seen or column not in df.columns:
                continue
            seen.add(column)
            series = _numeric_series(df, column)
            if series is None or not len(series):
                continue
            if column in roles.get("monetary", []):
                kpis.append(_kpi(f"Total {column}", series.sum(), f"Sum of {column}", "bi-calculator"))
            else:
                kpis.append(_kpi(f"Average {column}", series.mean(), f"Mean of {column}", "bi-graph-up"))
            if len(kpis) >= 5:
                break

    if domain != "Human Resources" and len(kpis) == 1 and profile.get("numeric"):
        column = profile["numeric"][0]
        series = _numeric_series(df, column)
        if series is not None and len(series):
            kpis.append(_kpi(f"Average {column}", series.mean(), f"Mean of {column}", "bi-graph-up"))
            kpis.append(_kpi(f"Minimum {column}", series.min(), f"Lowest {column}", "bi-arrow-down"))
            kpis.append(_kpi(f"Maximum {column}", series.max(), f"Highest {column}", "bi-arrow-up"))

    dates = profile.get("dates", [])
    if dates:
        date_values = pd.to_datetime(df[dates[0]], errors="coerce").dropna()
        if len(date_values):
            kpis.append({
                "label": "Date coverage",
                "value": f"{date_values.min():%B %Y} - {date_values.max():%B %Y}",
                "subtitle": f"Based on {dates[0]}",
                "icon": "bi-calendar3",
            })
    return kpis


def _first(roles, key):
    values = roles.get(key, [])
    return values[0] if values else None


def _numeric_series(df, column):
    if column is None or column not in df.columns:
        return None
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    series.name = column
    return series


def _name_suggests_order(column):
    name = str(column).lower()
    return any(token in name for token in ("order", "invoice", "transaction", "sale"))


def _attrition_rate(df, roles):
    column = _first(roles, "attrition")
    if not column:
        return None
    values = df[column].dropna().astype(str).str.strip().str.lower()
    positive = values.isin({"yes", "true", "1", "left", "terminated", "attrited", "resigned"})
    return float(positive.mean() * 100) if len(values) else None


def _kpi(label, value, subtitle, icon, suffix=""):
    return {"label": label, "value": f"{_fmt(value)}{suffix}", "subtitle": subtitle, "icon": icon}


def _fmt(value):
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "—"
        return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return str(value)
