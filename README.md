# Smart Dashboard Generator

A local CSV analytics dashboard built with Django, Pandas, Bootstrap 5, vanilla JavaScript and Chart.js.

## How uploaded datasets are stored

Uploaded CSV files are saved locally in the ignored `uploads/` folder using random UUID filenames. This is intentional for the no-database machine-test requirement. The files remain available across Django development-server autoreloads and restarts, so an open dashboard can continue asking questions after a code reload. The reset button deletes the corresponding upload. Files older than 24 hours are cleaned up when a new CSV is uploaded.

This is a single-machine prototype, not a multi-user production storage design.

## Features

- CSV upload with drag/drop and file validation.
- Automatic type profiling and heuristic dataset classification.
- Semantic column roles, dynamic KPIs, and Chart.js visualizations.
- Gemini business summary using only compact dataset profiles, calculated KPIs, selected statistics, grouped results, and a few sample records.
- Built-in summary fallback if Gemini is unavailable.
- Natural-language questions executed locally with validated Pandas operations (no generated Python or SQL execution).
- Structured question results with applied filters, result tables, and charts.
- Date filtering, latest/previous month questions, grouping, rankings, aggregations, and missing-value analysis.
- Light/dark theme, responsive Bootstrap layout, and sample Sales/HR datasets.

## Notes and limits

- Maximum upload size: 10 MB.
- CSV data is not sent in full to Gemini.
- Ask Your Data calculations are performed locally for accuracy and safety. Gemini is used for the optional business summary; the local query engine handles supported question patterns.
- Classification and semantic roles are heuristic. Ambiguous datasets intentionally fall back to a general-purpose profile.
