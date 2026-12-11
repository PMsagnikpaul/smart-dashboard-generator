import json
import logging
import uuid

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_POST

from .services.csv_processor import read_csv_bytes, preview_records
from .services.data_analyzer import profile_dataset, compact_profile
from .services.kpi_generator import generate_kpis
from .services.chart_generator import generate_charts
from .services.ai_insights import generate_insights
from .services.gemini_qa import answer_with_gemini
from .services.dataset_store import (
    cleanup_expired_datasets,
    delete_dataset,
    load_dataset,
    save_dataset,
)

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@ensure_csrf_cookie
def index(request):
    return render(request, "dashboard/index.html")


@require_POST
def upload_csv(request):
    uploaded = request.FILES.get("file")
    if not uploaded:
        return JsonResponse({"error": "Choose a CSV file first."}, status=400)
    if not uploaded.name.lower().endswith(".csv"):
        return JsonResponse({"error": "Please upload a .csv file."}, status=400)
    if uploaded.size > MAX_UPLOAD_BYTES:
        return JsonResponse({"error": "File is larger than the 10 MB prototype limit."}, status=400)

    try:
        raw_bytes = uploaded.read()
        df = read_csv_bytes(raw_bytes)
        profile = profile_dataset(df)
        context = compact_profile(df, profile)
        kpis = generate_kpis(df, profile)
        charts = generate_charts(df, profile)
        insights = generate_insights(context, kpis)

        dataset_id = str(uuid.uuid4())
        save_dataset(dataset_id, raw_bytes)
        cleanup_expired_datasets()

        payload = {
            "success": True,
            "dataset_id": dataset_id,
            "dataset": {
                "filename": uploaded.name,
                "rows": profile["rows"],
                "columns": profile["columns"],
                "missing": profile["missing"],
                "duplicates": profile["duplicates"],
                "size": uploaded.size,
                "domain": profile["domain"],
            },
            "profiles": profile["profiles"],
            "kpis": kpis,
            "charts": charts,
            "insights": insights,
            "preview": preview_records(df),
        }
        return JsonResponse(payload)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception:
        logger.exception("CSV analysis failed.")
        return JsonResponse(
            {"error": "Unable to analyze this CSV. Check that it is a valid, readable CSV file."},
            status=400,
        )


@require_POST
def ask_data(request):
    try:
        body = json.loads(request.body or "{}")
        dataset_id = body.get("dataset_id")
        question = str(body.get("question", "")).strip()

        if not question:
            return JsonResponse({"error": "Enter a question about your data."}, status=400)
        if len(question) > 500:
            return JsonResponse({"error": "Please keep questions under 500 characters."}, status=400)

        df = load_dataset(dataset_id)
        if df is None:
            return JsonResponse(
                {"error": "This dataset could not be found or has expired. Please upload the CSV again."},
                status=404,
            )

        profile = profile_dataset(df)
        result = answer_with_gemini(df, question, profile)
        result["question"] = question
        return JsonResponse({"success": True, "result": result})
    except json.JSONDecodeError:
        return JsonResponse({"error": "The request was invalid. Please try asking again."}, status=400)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception:
        logger.exception("Unexpected error while answering a dataset question.")
        return JsonResponse(
            {"error": "I couldn't process that question. Try naming a column and asking for a total, average, ranking, comparison or trend."},
            status=400,
        )


@require_POST
def reset_data(request):
    try:
        body = json.loads(request.body or "{}")
        delete_dataset(body.get("dataset_id"))
    except (json.JSONDecodeError, TypeError):
        pass
    return JsonResponse({"success": True})
