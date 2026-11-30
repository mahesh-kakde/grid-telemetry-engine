import os
from datetime import datetime, timedelta, timezone
import pytest


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _read_repo_file(*parts: str) -> str:
    with open(os.path.join(ROOT_DIR, *parts), "r", encoding="utf-8") as f:
        return f.read()


def test_sql_schemas_and_container_ci_contracts():
    # verifies rls, constraints, aligned healthchecks, and clean runtime dependencies offline
    setup_sql = _read_repo_file("scripts", "setup_database.sql").lower()
    migrate_sql = _read_repo_file("scripts", "migrate_v2.sql").lower()
    cleanup_sql = _read_repo_file("scripts", "cleanup_retention.sql").lower()

    for table in ("regional_telemetry", "model_forecasts", "telemetry_anomalies", "precomputed_snapshots"):
        assert table in setup_sql
        assert f"alter table {table} enable row level security" in setup_sql
        assert f"{table} enable row level security" in migrate_sql

    for sql_text in (setup_sql, migrate_sql):
        assert "create role grid_reader nologin" in sql_text
        assert "grant select on regional_telemetry, precomputed_snapshots to grid_reader" in sql_text
        assert "grid_reader_select_telemetry" in sql_text
        assert "grid_reader_select_snapshots" in sql_text
        assert "grant select on model_forecasts" not in sql_text
        assert "grant select on telemetry_anomalies" not in sql_text

    assert "constraint uq_region_timestamp unique (region, timestamp_utc)" in setup_sql
    assert "constraint uq_forecast_vintage unique" in setup_sql
    assert "constraint uq_anomaly_region_time unique (region, timestamp_utc)" in setup_sql
    assert "delete from regional_telemetry" in cleanup_sql
    assert "delete from model_forecasts" in cleanup_sql
    assert "delete from telemetry_anomalies" in cleanup_sql

    req_txt = _read_repo_file("requirements.txt").lower()
    req_dev_txt = _read_repo_file("requirements-dev.txt").lower()
    req_pipe_txt = _read_repo_file("requirements-pipeline.txt").lower()
    dockerfile = _read_repo_file("Dockerfile")
    start_sh = _read_repo_file("start.sh")
    render_yaml = _read_repo_file("render.yaml")
    ingest_yml = _read_repo_file(".github", "workflows", "ingest.yml")

    assert "pytest" not in req_txt
    assert "pytest" in req_dev_txt
    for ui_pkg in ("streamlit", "fastapi", "uvicorn", "plotly"):
        assert ui_pkg not in req_pipe_txt
    for core_pkg in ("polars", "lightgbm", "shap", "scikit-learn", "psycopg2-binary"):
        assert core_pkg in req_pipe_txt
    assert "/_stcore/health" not in dockerfile
    assert "/health" in dockerfile
    assert "${PORT:-7860}" in start_sh
    assert "${PORT:-7860}/health" in dockerfile
    assert "healthCheckPath: /health" in render_yaml
    assert "python -m src.monitoring.drift_check" not in ingest_yml
    assert "python -m src.models.infer_and_detect" not in ingest_yml
    assert "python -m src.models.precompute --persist-operational" in ingest_yml
    assert "requirements-pipeline.txt" in ingest_yml
    test_yml = _read_repo_file(".github", "workflows", "test.yml")
    assert "ruff check --select E9,F,E711,E712,E722 src tests scripts" in test_yml
    assert "scripts/smoke_browser.py" in test_yml
    assert not os.path.exists(os.path.join(ROOT_DIR, "src", "ui", "static", "robots.txt"))


def test_precompute_dispatches_consolidated_drift_webhook(monkeypatch):
    from unittest.mock import MagicMock, patch
    from src.models.precompute import _dispatch_drift_alert_webhook

    mock_post = MagicMock()
    mock_post.return_value.status_code = 200
    snapshots = [
        {"region": "ALL_INDIA", "drift_summary": {"drift_alarm": False, "drift_ratio": 0.1, "drifted_features": 1, "recommended_quantile_alpha": [0.1, 0.9]}},
        {"region": "NR", "drift_summary": {"drift_alarm": True, "drift_ratio": 0.42, "drifted_features": 5, "recommended_quantile_alpha": [0.05, 0.95]}},
    ]

    with patch("requests.post", mock_post):
        _dispatch_drift_alert_webhook(snapshots, alert_webhook_url="https://hooks.example/alert")

    mock_post.assert_called_once()
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["json"]["event"] == "dataset_drift_alert"
    assert [r["region"] for r in call_kwargs["json"]["regions"]] == ["NR"]


def test_db_read_helpers_enforce_statement_timeout():
    from unittest.mock import MagicMock, patch
    from src.models.infer_and_detect import fetch_telemetry_window_from_db
    from src.models.precompute import (
        load_drift_report_html_from_supabase,
        load_snapshot_from_supabase,
    )

    mock_db_url = "postgresql://mock:mock@localhost:5432/mock"
    for fn in (
        lambda: load_snapshot_from_supabase("NR", db_url=mock_db_url),
        lambda: load_drift_report_html_from_supabase("NR", db_url=mock_db_url),
        lambda: fetch_telemetry_window_from_db("NR", hours=24, db_url=mock_db_url),
    ):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = None
        mock_cursor.fetchall.return_value = []
        with patch("psycopg2.connect", return_value=mock_conn):
            fn()
        executed = [call.args[0] for call in mock_cursor.execute.call_args_list]
        assert any("SET LOCAL statement_timeout = 5000;" in sql for sql in executed)
        mock_conn.close.assert_called_once()


def test_persist_telemetry_upsert_guards_against_noop_updates():
    from unittest.mock import MagicMock, patch
    from src.ingestion.schemas import GridRegion, RawGridRecord
    from src.ingestion.fetch_telemetry import persist_telemetry_to_supabase

    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    rec = RawGridRecord(
        timestamp_utc=datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc),
        region=GridRegion.NR,
        demand_mw=42000.0,
        frequency_hz=50.0,
    )
    with patch("psycopg2.connect", return_value=mock_conn), patch(
        "src.ingestion.fetch_telemetry.execute_values"
    ) as spy_exec:
        persist_telemetry_to_supabase([rec], [], "postgresql://mock:mock@localhost:5432/mock")

    sql_sent = spy_exec.call_args.args[1]
    assert "IS DISTINCT FROM" in sql_sent


@pytest.mark.skipif(
    not os.environ.get("TEST_POSTGRES_URL"),
    reason="requires live PostgreSQL container via TEST_POSTGRES_URL",
)
def test_live_postgres_migrations_upserts_snapshots_and_retention():
    import psycopg2
    from src.ingestion.schemas import GridRegion, RawGridRecord, RawWeatherRecord
    from src.ingestion.fetch_telemetry import persist_telemetry_to_supabase
    from src.ingestion.cleanup import prune_expired_records
    from src.models.explainers import persist_anomaly_events_to_supabase
    from src.models.infer_and_detect import (
        backfill_forecast_actuals,
        fetch_telemetry_window_from_db,
        persist_forecasts_to_supabase,
    )
    from src.models.precompute import (
        load_drift_report_html_from_supabase,
        load_snapshot_from_supabase,
        persist_precomputed_snapshots_to_supabase,
    )

    db_url = os.environ["TEST_POSTGRES_URL"]
    setup_sql = _read_repo_file("scripts", "setup_database.sql")
    migrate_sql = _read_repo_file("scripts", "migrate_v2.sql")

    conn = psycopg2.connect(db_url)
    try:
        with conn.cursor() as cur:
            # run schema + v2 migration twice to prove idempotency
            cur.execute(setup_sql)
            cur.execute(migrate_sql)
            cur.execute(migrate_sql)
            conn.commit()

            cur.execute(
                """
                SELECT relname, relrowsecurity
                FROM pg_class
                WHERE relname IN ('regional_telemetry', 'model_forecasts', 'telemetry_anomalies', 'precomputed_snapshots')
                  AND relkind = 'r';
                """
            )
            rls_map = dict(cur.fetchall())
            assert rls_map == {
                "regional_telemetry": True,
                "model_forecasts": True,
                "telemetry_anomalies": True,
                "precomputed_snapshots": True,
            }
    finally:
        conn.close()

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    stale_utc = now_utc - timedelta(days=120)

    # 1. telemetry upserts (conflict overwrite + retention test row)
    grid_recs = [
        RawGridRecord(timestamp_utc=now_utc, region=GridRegion.NR, demand_mw=42000.0, frequency_hz=50.0),
        RawGridRecord(timestamp_utc=stale_utc, region=GridRegion.NR, demand_mw=41000.0, frequency_hz=49.98),
    ]
    weather_recs = [
        RawWeatherRecord(
            timestamp_utc=now_utc,
            region=GridRegion.NR,
            temperature_2m=31.0,
            relative_humidity_2m=52.0,
            surface_solar_radiation=320.0,
            wind_speed_100m=4.2,
        )
    ]
    assert persist_telemetry_to_supabase(grid_recs, weather_recs, db_url) == 2
    assert persist_telemetry_to_supabase([grid_recs[0].model_copy(update={"demand_mw": 42500.0})], weather_recs, db_url) == 1

    window_df = fetch_telemetry_window_from_db("NR", hours=24, db_url=db_url)
    assert window_df is not None and len(window_df) == 2
    assert float(window_df["demand_mw"][-1]) == pytest.approx(42500.0)

    # 2. forecasts + realized demand backfill + anomalies upserts
    assert persist_forecasts_to_supabase(
        [
            {
                "forecast_generated_at": now_utc - timedelta(hours=1),
                "target_timestamp_utc": now_utc,
                "region": "NR",
                "forecast_p10": 41000.0,
                "forecast_p50": 42400.0,
                "forecast_p90": 43800.0,
                "actual_demand_mw": None,
                "model_version": "2.0.0",
            }
        ],
        db_url,
    ) == 1
    assert backfill_forecast_actuals(db_url) >= 1
    from src.models.precompute import fetch_live_forecast_accuracy_from_db

    live_acc = fetch_live_forecast_accuracy_from_db(["NR"], db_url=db_url)
    assert live_acc["NR"]["evaluated_points"] >= 1
    assert live_acc["NR"]["mae_mw"] == pytest.approx(100.0, abs=0.5)
    assert live_acc["NR"]["interval_coverage_pct"] == pytest.approx(100.0, abs=0.1)

    assert persist_anomaly_events_to_supabase(
        [
            {
                "timestamp_utc": now_utc,
                "region": "NR",
                "actual_demand_mw": 42500.0,
                "predicted_p10_mw": 41000.0,
                "predicted_p50_mw": 42400.0,
                "predicted_p90_mw": 43800.0,
                "anomaly_score": -0.02,
                "is_structural": False,
                "residual_breach": False,
                "top_shap_features": [{"feature": "demand_mw", "shap_value": 100.0, "actual_value": 42500.0}],
            }
        ],
        db_url,
    ) == 1

    # 3. precomputed snapshot upsert & round-trip load
    assert persist_precomputed_snapshots_to_supabase(
        [
            {
                "region": "NR",
                "model_version": "2.0.0",
                "generated_at": now_utc.isoformat(),
                "widened": False,
                "forecasts": [],
                "drift_report_html": "<html><body>Live DB Drift HTML</body></html>",
            }
        ],
        db_url,
    ) == 1
    loaded_snap = load_snapshot_from_supabase("NR", db_url=db_url)
    assert loaded_snap is not None and loaded_snap["snapshot_source"] == "supabase_live"
    assert "Live DB Drift HTML" in (load_drift_report_html_from_supabase("NR", db_url=db_url) or "")

    # 3b. verify grid_reader least-privilege role can select snapshots/telemetry via RLS and is blocked from writes/internal tables
    ro_conn = psycopg2.connect(db_url)
    try:
        with ro_conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE grid_reader;")
            cur.execute("SELECT payload FROM precomputed_snapshots WHERE region = 'NR';")
            assert cur.fetchone() is not None
            cur.execute("SELECT demand_mw FROM regional_telemetry WHERE region = 'NR';")
            assert len(cur.fetchall()) >= 1
            for denied_sql in (
                "DELETE FROM regional_telemetry;",
                "INSERT INTO precomputed_snapshots (region, model_version, generated_at, payload) VALUES ('XX', '2.0.0', now(), '{}'::jsonb);",
                "SELECT COUNT(*) FROM model_forecasts;",
                "SELECT COUNT(*) FROM telemetry_anomalies;",
            ):
                cur.execute("SAVEPOINT sp_grid_reader_deny;")
                with pytest.raises(psycopg2.Error):
                    cur.execute(denied_sql)
                cur.execute("ROLLBACK TO SAVEPOINT sp_grid_reader_deny;")
        ro_conn.rollback()
    finally:
        ro_conn.close()

    # 4. retention pruning: dry_run previews stale row; real run deletes stale row and keeps fresh row
    dry_res = prune_expired_records(db_url=db_url, retention_days=90, dry_run=True)
    assert dry_res["deleted_telemetry"] == 1
    live_res = prune_expired_records(db_url=db_url, retention_days=90, dry_run=False)
    assert live_res["deleted_telemetry"] == 1

    window_after = fetch_telemetry_window_from_db("NR", hours=24, db_url=db_url)
    assert window_after is not None and len(window_after) == 1