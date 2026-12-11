"""Forecast EBITDA must continue from the reported EBITDA, not restart from gross profit minus SG&A.

Expected values are worked out by hand in the comments, not with the code under test.
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from modules.financial_data_processor import (
    calculate_growth_and_forecasts,
    extract_historical_metrics_from_api_data,
)

# Reported EBITDA is below gross profit minus SG&A, as for any company with R&D or other
# operating costs: 1000 revenue, 600 cost, 100 SG&A, 250 EBITDA.
#   gross profit 400 (40.0%), SG&A 10.0%, EBITDA 25.0%
#   other operating items = 400 - 100 - 250 = 50, i.e. 5.0% of revenue
INCOME = pd.DataFrame(
    [
        {
            "date": "2025-12-31",
            "year": 2025,
            "revenue": 1000.0,
            "costOfRevenue": 600.0,
            "sellingGeneralAndAdministrativeExpenses": 100.0,
            "ebitda": 250.0,
        },
        {
            "date": "2024-12-31",
            "year": 2024,
            "revenue": 900.0,
            "costOfRevenue": 540.0,
            "sellingGeneralAndAdministrativeExpenses": 90.0,
            "ebitda": 225.0,
        },
    ]
)

CONFIG = {
    "revenue_base_year": "2025A",
    "revenue_growth_assumptions": {"2026E": 0.10, "2027E": 0.10},
    "margin_improvement": {"Contribution Margin": 0.01, "EBITDA Margin": 0.01},
    "sga_margin_change": -0.005,
}


def _row(df, metric):
    return df.loc[df["metrics"] == metric].iloc[0]


def test_forecast_ebitda_margin_continues_from_reported_ebitda():
    df = calculate_growth_and_forecasts(extract_historical_metrics_from_api_data({"income_statement": INCOME}), CONFIG)
    margin = _row(df, "EBITDA Margin")
    ebitda = _row(df, "EBITDA")

    assert margin["2025A"] == "25.0%"
    # 2026E: gross margin 41.0% - SG&A 9.5% - other 5.0% = 26.5% on revenue 1100 -> 291.5
    # 2027E: gross margin 42.0% - SG&A 9.0% - other 5.0% = 28.0% on revenue 1210 -> 338.8
    assert margin["2026E"] == "26.5%"
    assert margin["2027E"] == "28.0%"
    assert ebitda["2026E"] == pytest.approx(291.5)
    assert ebitda["2027E"] == pytest.approx(338.8)


def test_no_jump_between_last_actual_and_first_forecast():
    df = calculate_growth_and_forecasts(extract_historical_metrics_from_api_data({"income_statement": INCOME}), CONFIG)
    margin = _row(df, "EBITDA Margin")
    step = float(margin["2026E"].rstrip("%")) - float(margin["2025A"].rstrip("%"))
    # Gross margin +1.0 pt and SG&A margin -0.5 pt give +1.5 pt, not the +6.5 pt
    # (25.0% -> 31.5%) that dropping the 5% of other operating items produces.
    assert step == pytest.approx(1.5)


def test_ebitda_equal_to_gross_profit_minus_sga_forecasts_as_before():
    # When reported EBITDA already equals gross profit minus SG&A there are no other items,
    # so the forecast is the same as before this change.
    income = INCOME.assign(ebitda=[300.0, 270.0])
    df = calculate_growth_and_forecasts(extract_historical_metrics_from_api_data({"income_statement": income}), CONFIG)
    margin = _row(df, "EBITDA Margin")

    # 2025A: 300 / 1000 = 30.0%; 2026E: 41.0% - 9.5% = 31.5%; 2027E: 42.0% - 9.0% = 33.0%
    assert [margin["2025A"], margin["2026E"], margin["2027E"]] == ["30.0%", "31.5%", "33.0%"]


def test_missing_reported_ebitda_falls_back_to_gross_profit_minus_sga():
    income = INCOME.drop(columns=["ebitda"])
    df = calculate_growth_and_forecasts(extract_historical_metrics_from_api_data({"income_statement": income}), CONFIG)
    # No reported EBITDA to bridge from: 41.0% - 9.5% = 31.5%
    assert _row(df, "EBITDA Margin")["2026E"] == "31.5%"
