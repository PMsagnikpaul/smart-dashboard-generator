# Smart Dashboard Generator

A local CSV analytics dashboard built with Django, Pandas, Bootstrap 5, vanilla JavaScript and Chart.js.

## Run locally (Windows / VS Code PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python manage.py check
python manage.py runserver
```

Open http://127.0.0.1:8000/.

If PowerShell blocks activation, you can skip activation and use your existing Python environment:
```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
python manage.py check
python manage.py runserver
```

No database, authentication, Docker, migrations, admin site, or ORM are used.

## Environment variables

Open `.env` and set your own Gemini key if you want AI-generated business summaries:

```env
DJANGO_SECRET_KEY=replace-with-a-long-random-secret
DEBUG=True
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.8-flash
```

The dashboard's initial business summary works without a Gemini key and is clearly labelled **Built-in analysis**. Gemini-powered Ask Your Data requires a valid Gemini API key and an available model. Keep `.env` private and never commit it or share it in a ZIP.

## How uploaded datasets are stored

Uploaded CSV files are saved locally in the ignored `uploads/` folder using random UUID filenames. This is intentional for the no-database machine-test requirement. The files remain available across Django development-server autoreloads and restarts, so an open dashboard can continue asking questions after a code reload. The reset button deletes the corresponding upload. Files older than 24 hours are cleaned up when a new CSV is uploaded.

This is a single-machine prototype, not a multi-user production storage design.

## Features

- CSV upload with drag/drop and file validation.
- Automatic type profiling and heuristic dataset classification.
- Semantic column roles, dynamic KPIs, and Chart.js visualizations.
- Gemini business summary using only compact dataset profiles, calculated KPIs, selected statistics, grouped results, and a few sample records.
- Built-in summary fallback if Gemini is unavailable.
- Gemini-powered Ask Your Data: Gemini interprets dataset-specific natural-language questions and creates a constrained JSON query plan.
- The backend validates the plan and executes safe, whitelisted Pandas operations against the full locally stored CSV; no generated Python or SQL is executed.
- Gemini then writes a concise explanation based on verified calculation results. Tables and charts remain calculated by Pandas.
- Supports aggregations, grouping, rankings, filters, date trends, missing values, category frequencies, correlations, record previews and bounded qualitative analysis of text columns.
- If Gemini is unavailable, Ask Your Data returns a clear diagnostic instead of showing a potentially unrelated rule-based answer. The dashboard summary retains its separate built-in fallback.
- Light/dark theme, responsive Bootstrap layout, and sample Sales/HR datasets.

## Notes and limits

- Maximum upload size: 10 MB.
- CSV data is not sent in full to Gemini.
- Ask Your Data sends a compact schema/profile, limited sample rows and the question to Gemini. It does not send the complete CSV. Gemini plans the query; Pandas performs the actual calculation. Qualitative text answers are based on a limited sample and are labelled accordingly.
- Classification and semantic roles are heuristic. Ambiguous datasets intentionally fall back to a general-purpose profile.


## Gemini-powered Ask Your Data

Ask Your Data uses Gemini to interpret each question into a constrained JSON query plan. The backend validates all referenced columns, aggregations, filters and grouping fields, then executes the approved plan against the complete locally stored CSV using Pandas. Gemini receives only a bounded dataset profile and a small sample, not the full CSV. A second Gemini request explains the verified calculation.

If Gemini is not configured or the API request fails, the Q&A endpoint now shows an actionable error instead of returning a potentially unrelated rule-based answer. The dashboard summary still has its separate built-in fallback.

Use a currently supported model in `.env`, for example `GEMINI_MODEL=gemini-3.8-flash`. After editing `.env`, stop and restart `python manage.py runserver`. Never commit `.env` or uploaded CSV files.
