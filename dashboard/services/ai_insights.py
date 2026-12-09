import json
import logging

from django.conf import settings


logger = logging.getLogger(__name__)
REQUIRED_FIELDS = (
    "dataset_type", "headline", "overview", "key_insights", "anomalies",
    "recommendations", "suggested_questions",
)


def generate_insights(context, kpis):
    fallback = fallback_insights(context, kpis)
    if not settings.GEMINI_API_KEY:
        return fallback
    try:
        from google import genai

        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        prompt_context = _prompt_context(context)
        prompt = f"""
You are a careful business data analyst. Use only the computed data below.
Do not invent values, currency, unsupported trends, or causal claims.
Return a JSON object with exactly these fields:
dataset_type (string), headline (string), overview (string),
key_insights (array of 1-5 strings), anomalies (array of strings),
recommendations (array of 1-5 strings), suggested_questions (array of 1-5 strings).
Computed dataset profile, calculated KPI values, statistics, grouped results,
and up to five sample records:
{json.dumps({"profile": prompt_context, "kpis": kpis}, default=str, ensure_ascii=True)}
"""
        response = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        data = json.loads((response.text or "").strip())
        if not _valid_response(data):
            logger.warning("Gemini returned an invalid business-summary structure; using built-in analysis.")
            return fallback
        data["dataset_type"] = context.get("dataset_type", data["dataset_type"])
        data["source"] = "Gemini AI"
        return data
    except Exception as exc:
        logger.warning("Gemini business summary failed; using built-in analysis (%s).", type(exc).__name__)
        return fallback


def _valid_response(data):
    if not isinstance(data, dict) or set(data) != set(REQUIRED_FIELDS):
        return False
    if not all(isinstance(data[key], str) and data[key].strip() for key in ("dataset_type", "headline", "overview")):
        return False
    for key in ("key_insights", "anomalies", "recommendations", "suggested_questions"):
        if not isinstance(data[key], list) or not all(isinstance(value, str) for value in data[key]):
            return False
    if not all(data[key] for key in ("key_insights", "recommendations", "suggested_questions")):
        return False
    return all(len(data[key]) <= 10 for key in ("key_insights", "anomalies", "recommendations", "suggested_questions"))


def _prompt_context(context):
    compact = dict(context)
    compact["column_types"] = compact.get("column_types", [])[:40]
    compact["sample_records"] = compact.get("sample_records", [])[:5]
    compact["numeric_stats"] = dict(list(compact.get("numeric_stats", {}).items())[:10])
    compact["category_distributions"] = dict(list(compact.get("category_distributions", {}).items())[:6])
    compact["top_grouped_results"] = dict(list(compact.get("top_grouped_results", {}).items())[:8])
    while len(json.dumps(compact, default=str, ensure_ascii=True)) > 12000:
        if compact["sample_records"]:
            compact["sample_records"].pop()
        elif compact["top_grouped_results"]:
            compact["top_grouped_results"].pop(next(reversed(compact["top_grouped_results"])))
        elif compact["category_distributions"]:
            compact["category_distributions"].pop(next(reversed(compact["category_distributions"])))
        elif compact["numeric_stats"]:
            compact["numeric_stats"].pop(next(reversed(compact["numeric_stats"])))
        elif compact["column_types"]:
            compact["column_types"].pop()
        else:
            break
    return compact


def fallback_insights(context, kpis):
    numeric = context.get("numeric_stats", {})
    categories = context.get("category_distributions", {})
    dataset_type = context.get("dataset_type", "General-purpose dataset")
    insights = [
        f"The dataset contains {context.get('rows', 0):,} records across {context.get('columns', 0)} columns."
    ]
    for column, stats in list(numeric.items())[:2]:
        insights.append(
            f"{column} ranges from {stats.get('min')} to {stats.get('max')}, with an average of {stats.get('mean')}."
        )
    for column, values in list(categories.items())[:2]:
        if values:
            top = max(values, key=values.get)
            insights.append(f"{top} is the most frequent value in {column} ({values[top]:,} records).")
    for kpi in kpis[:4]:
        if kpi.get("label") not in ("Total records", "Total employees"):
            insights.append(f"{kpi.get('label')}: {kpi.get('value')}.")

    missing_columns = [
        column.get("name")
        for column in context.get("column_types", [])
        if column.get("missing_pct", 0) > 20
    ]
    return {
        "dataset_type": dataset_type,
        "headline": f"{dataset_type} overview",
        "overview": "Built-in analysis calculated this summary from dataset statistics and selected sample records.",
        "key_insights": insights[:5],
        "anomalies": [
            f"Review missing values in: {', '.join(missing_columns[:5])}."
        ] if missing_columns else [],
        "recommendations": [
            "Use the charts and Ask Your Data to explore the strongest patterns.",
            "Check data quality before using the results for business decisions.",
        ],
        "suggested_questions": [
            "What are the key numerical statistics?",
            "Show the top categories",
            "Which values are missing?",
            "Compare the main categories",
        ],
        "source": "Built-in analysis",
    }
