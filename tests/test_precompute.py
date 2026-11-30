import os
import json
import pandas as pd

from src.models.load_artifacts import ModelArtifactsBundle, REGIONS
from src.models.explainers import AnomalySHAPExplainer
from src.models.precompute import (
    load_precomputed_data,
    load_precomputed_forecasts,
    load_precomputed_anomaly,
    load_precomputed_drift,
    precompute_region,
    DEFAULT_PRECOMPUTED_DIR,
)


def test_precomputed_manifest_index():
    # asserts manifest index exists and lists all 6 regions
    manifest_path = os.path.join(DEFAULT_PRECOMPUTED_DIR, "manifest.json")
    assert os.path.exists(manifest_path), "manifest.json must be present in precomputed directory"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["file_count"] == len(REGIONS)
    assert set(manifest["regions"]) == set(REGIONS)
    assert "generated_at" in manifest
    assert "model_version" in manifest


def test_precomputed_artifacts_integrity_all_regions():
    # asserts all 6 regions have valid precomputed json files with monotonicity
    for region in REGIONS:
        data = load_precomputed_data(region)
        assert data is not None, f"precomputed data missing for {region}"
        assert data["region"] == region

        # verify 72h forecasts
        forecasts = load_precomputed_forecasts(region)
        assert forecasts is not None, f"forecasts missing for {region}"
        assert len(forecasts) == 72, f"expected 72 forecast hours, got {len(forecasts)}"

        for fc in forecasts:
            assert isinstance(fc["target_timestamp_utc"], pd.Timestamp)
            assert fc["region"] == region
            # quantile monotonicity check
            assert fc["forecast_p10"] <= fc["forecast_p50"] <= fc["forecast_p90"], (
                f"quantile monotonicity breached at {fc['target_timestamp_utc']}: "
                f"p10={fc['forecast_p10']}, p50={fc['forecast_p50']}, p90={fc['forecast_p90']}"
            )

        # verify nominal anomaly snapshot
        anomaly = load_precomputed_anomaly(region)
        assert anomaly is not None, f"anomaly snapshot missing for {region}"
        assert "actual_demand_mw" in anomaly
        assert "predicted_p50_mw" in anomaly
        assert "anomaly_score" in anomaly
        assert "is_structural" in anomaly
        assert "top_shap_features" in anomaly
        assert len(anomaly["top_shap_features"]) == 3

        # verify drift metrics summary
        drift = load_precomputed_drift(region)
        assert drift is not None, f"drift metrics missing for {region}"
        assert "drift_alarm" in drift
        assert "drift_ratio" in drift
        assert "feature_metrics" in drift
        assert len(drift["feature_metrics"]) > 0


def test_precompute_single_region_runner(tmp_path):
    # verifies on-demand execution of precompute_region into temporary path
    bundle = ModelArtifactsBundle()
    explainer = AnomalySHAPExplainer(bundle)
    payload = precompute_region("NER", bundle, explainer)

    assert payload["region"] == "NER"
    assert payload["data_source"] == "baseline_fallback"
    assert len(payload["forecasts"]) == 72
    assert "nominal_anomaly" in payload
    assert isinstance(payload["nominal_anomaly"]["isolation_outlier"], bool)
    assert len(payload["nominal_anomaly"]["anomaly_shap_features"]) == 3
    assert "drift_summary" in payload
    assert payload["drift_summary"]["window_source"] == "baseline_fallback"

    # write to temp path and test loader with custom output_dir
    temp_dir = str(tmp_path)
    file_path = os.path.join(temp_dir, "NER.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    loaded_fc = load_precomputed_forecasts("NER", output_dir=temp_dir)
    assert loaded_fc is not None
    assert len(loaded_fc) == 72


def test_precomputed_all_india_conserves_regional_forecast_sum():
    from src.models.infer_and_detect import SUB_REGIONS

    ai_fc = load_precomputed_forecasts("ALL_INDIA")
    sub_fcs = {reg: load_precomputed_forecasts(reg) for reg in SUB_REGIONS}
    assert ai_fc is not None and len(ai_fc) == 72
    for h in range(72):
        sub_sum = sum(sub_fcs[reg][h]["forecast_p50"] for reg in SUB_REGIONS)
        assert abs(ai_fc[h]["forecast_p50"] - sub_sum) <= 0.10


def test_precomputed_loader_nonexistent_region():
    # asserts graceful None return for invalid or nonexistent region
    assert load_precomputed_data("NONEXISTENT_GRID") is None
    assert load_precomputed_forecasts("NONEXISTENT_GRID") is None
    assert load_precomputed_anomaly("NONEXISTENT_GRID") is None
    assert load_precomputed_drift("NONEXISTENT_GRID") is None


def test_precompute_region_guards_partial_post_warmup_drift(monkeypatch):
    import polars as pl
    from datetime import datetime, timezone, timedelta

    t0 = datetime(2026, 11, 19, 6, 0, tzinfo=timezone.utc)
    partial_live = pl.DataFrame([
        {
            "timestamp_utc": t0 + timedelta(hours=i),
            "region": "NER",
            "demand_mw": 2400.0 + (i % 24) * 30.0,
            "frequency_hz": 50.0,
            "temperature_2m": 22.0,
            "relative_humidity_2m": 70.0,
            "surface_solar_radiation": 150.0 if 6 <= ((t0 + timedelta(hours=i)).hour) <= 18 else 0.0,
            "wind_speed_100m": 3.5,
        }
        for i in range(171)
    ])
    monkeypatch.setattr(
        "src.models.infer_and_detect.fetch_live_or_baseline_history",
        lambda *args, **kwargs: (partial_live, "supabase_live"),
    )

    bundle = ModelArtifactsBundle()
    explainer = AnomalySHAPExplainer(bundle)
    payload = precompute_region("NER", bundle, explainer, use_live_weather=False)
    drift = payload["drift_summary"]
    assert drift["observation_hours"] == 168
    assert drift["window_source"] == "baseline_fallback"
    assert drift["feature_metrics"]["sin_hour_k1"]["score"] == 0.0
    assert drift["drift_alarm"] is False


def test_precompute_all_unified_operational_persistence_and_all_reports(tmp_path, monkeypatch):
    from src.models import precompute as pc
    from src.models import explainers as expl_mod
    from src.models import infer_and_detect as inf

    out_dir = tmp_path / "precomputed"
    reports_dir = tmp_path / "reports"
    captured = {"anomalies": [], "forecasts": [], "snapshots": [], "backfill": 0}

    monkeypatch.setattr(inf, "fetch_telemetry_window_from_db", lambda *a, **kw: None)
    monkeypatch.setattr(inf, "fetch_weather_forecast_map", lambda *a, **kw: {})
    monkeypatch.setattr(
        expl_mod,
        "persist_anomaly_events_to_supabase",
        lambda evs, db_url: captured["anomalies"].extend(evs) or len(evs),
    )
    monkeypatch.setattr(
        inf,
        "persist_forecasts_to_supabase",
        lambda fcs, db_url: captured["forecasts"].extend(fcs) or len(fcs),
    )
    monkeypatch.setattr(
        inf,
        "backfill_forecast_actuals",
        lambda db_url: captured.__setitem__("backfill", captured["backfill"] + 1) or 0,
    )
    monkeypatch.setattr(
        pc,
        "fetch_live_forecast_accuracy_from_db",
        lambda regions=None, db_url=None, **kw: {
            "ALL_INDIA": {
                "window_days": 7,
                "evaluated_points": 42,
                "mae_mw": 812.5,
                "mape_pct": 0.61,
                "interval_coverage_pct": 90.5,
            }
        },
    )
    monkeypatch.setattr(
        pc,
        "persist_precomputed_snapshots_to_supabase",
        lambda snaps, db_url: captured["snapshots"].extend(snaps) or len(snaps),
    )

    saved = pc.precompute_all(
        output_dir=str(out_dir),
        db_url="postgresql://mock:mock@localhost:5432/mock",
        use_live_weather=False,
        persist_operational=True,
        reports_dir=str(reports_dir),
    )
    assert set(saved.keys()) == set(REGIONS)
    assert len(captured["snapshots"]) == len(REGIONS)
    assert len(captured["forecasts"]) == len(REGIONS) * 72
    assert len(captured["anomalies"]) >= len(REGIONS)
    assert captured["backfill"] == 1
    ai_snap = next(s for s in captured["snapshots"] if s["region"] == "ALL_INDIA")
    assert ai_snap["forecast_accuracy"]["evaluated_points"] == 42

    # all 6 standalone HTML drift reports are written and kept in sync
    for reg in REGIONS:
        rep_name = "drift_report.html" if reg == "ALL_INDIA" else f"drift_report_{reg}.html"
        assert (reports_dir / rep_name).exists()

    # ALL_INDIA forecasts in model_forecasts match sum of sub-regions identically to snapshot
    by_reg_fcs = {reg: [f for f in captured["forecasts"] if f["region"] == reg] for reg in REGIONS}
    for h in range(72):
        sub_sum = sum(by_reg_fcs[r][h]["forecast_p50"] for r in inf.SUB_REGIONS)
        assert abs(by_reg_fcs["ALL_INDIA"][h]["forecast_p50"] - sub_sum) <= 1e-4


def test_fetch_live_forecast_accuracy_from_db_parses_metrics():
    from unittest.mock import MagicMock, patch
    from src.models.precompute import fetch_live_forecast_accuracy_from_db

    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.fetchall.return_value = [("NR", 24, 310.45, 0.712, 87.5)]

    with patch("psycopg2.connect", return_value=mock_conn):
        acc = fetch_live_forecast_accuracy_from_db(["NR"], db_url="postgresql://mock:mock@localhost:5432/mock")

    executed = [call.args[0] for call in mock_cursor.execute.call_args_list]
    assert any("SET LOCAL statement_timeout = 5000;" in sql for sql in executed)
    assert acc["NR"] == {
        "window_days": 7,
        "evaluated_points": 24,
        "mae_mw": 310.4,
        "mape_pct": 0.71,
        "interval_coverage_pct": 87.5,
    }
    mock_conn.close.assert_called_once()