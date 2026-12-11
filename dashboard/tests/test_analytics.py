import json
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, override_settings
from django.urls import reverse

from dashboard.services.ai_insights import fallback_insights
from dashboard.services.chart_generator import generate_charts
from dashboard.services.data_analyzer import compact_profile, profile_dataset
from dashboard.services.kpi_generator import generate_kpis
from dashboard.services.query_engine import ask_dataframe
from dashboard.services.gemini_qa import answer_with_gemini, _validate_plan, _execute_plan


def sales_frame():
    rows = 500
    dates = pd.date_range("2026-01-01", "2026-11-30", periods=rows)
    return pd.DataFrame({
        "Order_ID": range(1001, 1001 + rows),
        "Order_Date": dates,
        "Product": [f"Product {index % 5}" for index in range(rows)],
        "Category": ["Electronics" if index < 260 else "Furniture" for index in range(rows)],
        "Region": ["East" if index < 260 else "West" for index in range(rows)],
        "Revenue": [1641.33278] * rows,
        "Profit": [360.23944] * rows,
        "Quantity": [8 if index < 438 else 7 for index in range(rows)],
        "Channel": ["Online" if index < 260 else "Retail" for index in range(rows)],
    })


class AnalyticsProfileTests(SimpleTestCase):
    def test_sales_metrics_and_semantic_classification_are_calculated(self):
        frame = sales_frame()
        profile = profile_dataset(frame)
        kpis = generate_kpis(frame, profile)
        values = {item["label"]: item["value"] for item in kpis}

        self.assertEqual((profile["rows"], profile["columns"]), (500, 9))
        self.assertEqual(profile["domain"], "Sales & Revenue")
        self.assertEqual(values["Total Revenue"], "820,666.39")
        self.assertEqual(values["Total Profit"], "180,119.72")
        self.assertEqual(values["Profit margin"], "21.95%")
        self.assertEqual(values["Total units sold"], "3,938")
        self.assertEqual(values["Highest revenue region"], "East")
        self.assertEqual(values["Highest revenue category"], "Electronics")
        self.assertEqual(values["Highest revenue channel"], "Online")
        self.assertEqual(values["Date coverage"], "January 2026 - November 2026")

    def test_hr_dataset_uses_compensation_and_employee_roles(self):
        frame = pd.DataFrame({
            "Employee_ID": ["E1", "E2", "E3"],
            "Department": ["Sales", "Engineering", "Sales"],
            "Salary": [50000, 70000, 60000],
            "Attrition": ["No", "Yes", "No"],
        })
        profile = profile_dataset(frame)
        kpis = {item["label"]: item["value"] for item in generate_kpis(frame, profile)}

        self.assertEqual(profile["domain"], "Human Resources")
        self.assertEqual(kpis["Total employees"], "3")
        self.assertEqual(kpis["Average salary"], "60,000")
        self.assertEqual(kpis["Highest salary"], "70,000")
        self.assertEqual(kpis["Employee attrition"], "33.33%")

    def test_no_date_and_no_numeric_columns_remain_usable(self):
        frame = pd.DataFrame({"team": ["A", "B", "A"], "note": ["x", "y", "z"]})
        profile = profile_dataset(frame)

        self.assertEqual(profile["domain"], "General-purpose dataset")
        self.assertEqual(profile["dates"], [])
        self.assertEqual(profile["numeric"], [])
        self.assertEqual(len(generate_kpis(frame, profile)), 1)
        self.assertTrue(generate_charts(frame, profile))

    def test_missing_values_are_profiled_and_summary_is_built_in(self):
        frame = pd.DataFrame({"amount": [10.0, None, 30.0], "group": ["A", None, "B"]})
        profile = profile_dataset(frame)
        context = compact_profile(frame, profile)
        summary = fallback_insights(context, generate_kpis(frame, profile))

        self.assertEqual(profile["missing"], 2)
        self.assertEqual(summary["source"], "Built-in analysis")
        self.assertTrue(summary["anomalies"])
        self.assertEqual(context["sample_records"][1]["amount"], None)

    def test_unrelated_csv_structure_falls_back_to_general_purpose(self):
        frame = pd.DataFrame({
            "session_day": ["2026-01-01", "2026-01-02"],
            "activity": ["walk", "cycle"],
            "heart_rate": [90, 120],
            "duration_minutes": [30, 45],
        })
        profile = profile_dataset(frame)
        self.assertEqual(profile["domain"], "General-purpose dataset")
        self.assertEqual(profile["dates"], ["session_day"])
        self.assertIn("heart_rate", profile["numeric"])

    def test_domain_classification_uses_multiple_semantic_signals(self):
        examples = (
            (pd.DataFrame({"Account_ID": ["A1", "A2"], "Transaction_Amount": [100, 200], "Transaction_Type": ["debit", "credit"]}), "Finance"),
            (pd.DataFrame({"SKU": ["S1", "S2"], "Stock_Level": [12, 4], "Warehouse": ["North", "South"]}), "Inventory"),
            (pd.DataFrame({"Review_ID": ["R1", "R2"], "Rating": [4, 2], "Review_Text": ["good", "poor"]}), "Customer Feedback"),
            (pd.DataFrame({"Patient_ID": ["P1", "P2"], "Diagnosis": ["A", "B"], "Age": [40, 55]}), "Healthcare"),
        )
        for frame, expected_domain in examples:
            with self.subTest(domain=expected_domain):
                self.assertEqual(profile_dataset(frame)["domain"], expected_domain)

    def test_numeric_codes_with_categorical_names_are_not_metrics(self):
        frame = pd.DataFrame({"Region_Code": [1, 2, 1], "Score": [10, 20, 30]})
        profile = profile_dataset(frame)
        self.assertIn("Region_Code", profile["categories"])
        self.assertNotIn("Region_Code", profile["numeric"])


class AskDataTests(SimpleTestCase):
    def setUp(self):
        self.frame = sales_frame()
        self.profile = profile_dataset(self.frame)

    def test_category_ranking_and_comparison(self):
        answer = ask_dataframe(self.frame, "Which region has the highest revenue?", self.profile)
        comparison = ask_dataframe(self.frame, "Compare East and West revenue", self.profile)

        self.assertIn("East has the highest", answer["answer"])
        self.assertEqual(answer["grouping"], "Region")
        self.assertEqual(answer["metric"]["aggregation"], "sum")
        self.assertEqual(len(comparison["table"]), 2)

    def test_date_filter_and_monthly_trend(self):
        filtered = ask_dataframe(self.frame, "What is total revenue in January 2026?", self.profile)
        trend = ask_dataframe(self.frame, "Show monthly revenue trend", self.profile)

        self.assertIn("Date filter", filtered["applied"][0])
        self.assertLess(filtered["records"], len(self.frame))
        self.assertEqual(trend["chart"]["type"], "line")
        self.assertTrue(trend["table"])

    def test_numeric_aggregations_and_inclusive_month_range(self):
        mean = ask_dataframe(self.frame, "What is the average revenue?", self.profile)
        minimum = ask_dataframe(self.frame, "What is the minimum profit?", self.profile)
        maximum = ask_dataframe(self.frame, "What is the maximum profit?", self.profile)
        date_range = ask_dataframe(self.frame, "Total revenue from January through March 2026", self.profile)

        self.assertIn("1,641.33", mean["answer"])
        self.assertIn("360.24", minimum["answer"])
        self.assertIn("360.24", maximum["answer"])
        self.assertEqual(date_range["records"], int(self.frame["Order_Date"].dt.month.isin([1, 2, 3]).sum()))

    def test_default_suggestion_questions_are_supported(self):
        top_categories = ask_dataframe(self.frame, "Show the top categories", self.profile)
        compare_categories = ask_dataframe(self.frame, "Compare the main categories", self.profile)
        self.assertEqual(top_categories["grouping"], "Category")
        self.assertEqual(compare_categories["metric"]["aggregation"], "count")
        self.assertTrue(top_categories["table"])

    def test_product_ranking_uses_quantity_and_groups_by_region(self):
        answer = ask_dataframe(
            self.frame,
            "Which region sold the maximum products?",
            self.profile,
        )
        self.assertEqual(answer["grouping"], "Region")
        self.assertEqual(answer["metric"]["column"], "Quantity")
        self.assertEqual(answer["metric"]["aggregation"], "sum")
        self.assertEqual(answer["table"][0]["Region"], "East")

    def test_last_month_uses_latest_month_in_uploaded_data(self):
        answer = ask_dataframe(self.frame, "Show only last month's sales", self.profile)
        self.assertTrue(any("latest available month" in item for item in answer["applied"]))
        self.assertLess(answer["records"], len(self.frame))

    def test_missing_requested_semantic_metric_does_not_use_unrelated_column(self):
        with self.assertRaisesRegex(ValueError, "salary-like column"):
            ask_dataframe(self.frame, "Which department has the highest average salary?", self.profile)

    def test_missing_analysis_and_unsupported_field(self):
        result = ask_dataframe(self.frame, "Which values are missing?", self.profile)
        self.assertIn("Missing values", result["table"][0])
        with self.assertRaisesRegex(ValueError, "couldn't map"):
            ask_dataframe(self.frame, "Show the intergalactic score", self.profile)


class GeminiQuestionEngineTests(SimpleTestCase):
    def setUp(self):
        self.frame = sales_frame()
        self.profile = profile_dataset(self.frame)

    def test_gemini_query_plan_is_validated_and_executed_with_pandas(self):
        plan = {
            "intent": "group_aggregate",
            "metric": "Quantity",
            "aggregation": "sum",
            "group_by": ["Region"],
            "date_column": None,
            "date_granularity": None,
            "filters": [],
            "sort_direction": "desc",
            "sort_by": "metric",
            "limit": 10,
            "columns": [],
            "message": "",
        }
        validated = _validate_plan(plan, self.frame, self.profile)
        result = _execute_plan(self.frame, "Which region sold the most products?", validated, self.profile)

        self.assertEqual(result["grouping"], "Region")
        self.assertEqual(result["metric"]["column"], "Quantity")
        self.assertEqual(result["table"][0]["Region"], "East")
        self.assertEqual(result["table"][0]["Result"], 2080)

    def test_gemini_plan_rejects_unknown_columns(self):
        plan = {
            "intent": "aggregate", "metric": "ImaginaryMetric", "aggregation": "sum",
            "group_by": [], "date_column": None, "filters": [], "columns": [],
        }
        with self.assertRaisesRegex(ValueError, "does not exist"):
            _validate_plan(plan, self.frame, self.profile)

    @override_settings(GEMINI_API_KEY="test-key", GEMINI_MODEL="test-model")
    @patch("google.genai.Client")
    def test_question_uses_gemini_plan_and_gemini_answer(self, mock_client_class):
        plan = {
            "intent": "group_aggregate",
            "metric": "Quantity",
            "aggregation": "sum",
            "group_by": ["Region"],
            "date_column": None,
            "date_granularity": "month",
            "filters": [],
            "sort_direction": "desc",
            "sort_by": "metric",
            "limit": 10,
            "columns": [],
            "message": "",
        }
        mock_client = mock_client_class.return_value
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(text=json.dumps(plan)),
            SimpleNamespace(text=json.dumps({
                "answer": "East leads the regions with the highest total quantity sold.",
                "note": "This ranking uses the Quantity column summed across all matching records."
            })),
        ]

        result = answer_with_gemini(self.frame, "Which region sold the most products?", self.profile)

        self.assertEqual(result["engine"], "Gemini + Pandas")
        self.assertIn("East leads", result["answer"])
        self.assertEqual(mock_client.models.generate_content.call_count, 2)

    def test_top_product_by_profit_is_calculated_for_each_region(self):
        frame = pd.DataFrame({
            "Region": ["East", "East", "West", "West", "East", "West"],
            "Product": ["A", "B", "A", "B", "A", "A"],
            "Profit": [10, 25, 15, 30, 20, 5],
        })
        profile = profile_dataset(frame)
        plan = {
            "intent": "group_aggregate", "metric": "Profit", "aggregation": "sum",
            "group_by": ["Region", "Product"], "date_column": None,
            "filters": [], "sort_direction": "desc", "sort_by": "metric",
            "top_per_group": True, "limit": 1, "columns": [],
        }
        validated = _validate_plan(plan, frame, profile)
        result = _execute_plan(frame, "Which product has the highest profit in each region?", validated, profile)
        self.assertEqual(result["table"], [
            {"Region": "East", "Product": "A", "Result": 30},
            {"Region": "West", "Product": "B", "Result": 30},
        ])

    @override_settings(GEMINI_API_KEY="")
    def test_no_api_key_does_not_return_a_misleading_local_answer(self):
        with self.assertRaisesRegex(ValueError, "Gemini API key is not loaded"):
            answer_with_gemini(self.frame, "Which region has the highest revenue?", self.profile)


@override_settings(GEMINI_API_KEY="")
class DashboardApiTests(SimpleTestCase):
    def test_csv_upload_and_question_work_without_gemini(self):
        csv_bytes = sales_frame().to_csv(index=False).encode("utf-8")
        upload = SimpleUploadedFile("sales.csv", csv_bytes, content_type="text/csv")
        response = self.client.post(reverse("upload_csv"), {"file": upload})

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["dataset"]["rows"], 500)
        self.assertEqual(payload["dataset"]["columns"], 9)
        self.assertEqual(payload["insights"]["source"], "Built-in analysis")

        # The uploaded CSV is persisted to a local file, not only a process-global dict.
        from dashboard.services.dataset_store import load_dataset
        persisted = load_dataset(payload["dataset_id"])
        self.assertIsNotNone(persisted)
        self.assertEqual(len(persisted), 500)

        answer = self.client.post(
            reverse("ask_data"),
            data=json.dumps({"dataset_id": payload["dataset_id"], "question": "Which region has the highest revenue?"}),
            content_type="application/json",
        )
        self.assertEqual(answer.status_code, 200)
        self.assertIn("East has the highest", answer.json()["result"]["answer"])
