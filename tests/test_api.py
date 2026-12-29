from fastapi.testclient import TestClient


def test_rest_api_endpoints_and_cors():
    from src.api.main import app

    with TestClient(app) as client:
        res_health = client.get("/health")
        assert res_health.status_code == 200
        health_body = res_health.json()
        assert health_body["status"] == "healthy"
        assert health_body["model_version"] == "2.0.0"

        res_regions = client.get("/regions")
        assert res_regions.status_code == 200
        assert "ALL_INDIA" in res_regions.json()["regions"]

        res_fc = client.post("/forecast", json={"region": "ALL_INDIA", "lookback_hours": 168})
        assert res_fc.status_code == 200
        fc_body = res_fc.json()
        assert len(fc_body["forecasts"]) == 72

        res_bad = client.post("/forecast", json={"region": "INVALID_REGION", "lookback_hours": 168})
        assert res_bad.status_code == 400

        res_base = client.post(
            "/anomalies",
            json={"region": "ALL_INDIA", "actual_demand_mw": 118500.0},
        )
        assert res_base.status_code == 200
        base_body = res_base.json()
        assert base_body["isolation_outlier"] is False
        assert base_body["is_structural"] is False

        res_norm = client.post(
            "/anomalies",
            json={"region": "ALL_INDIA", "actual_demand_mw": 145000.0},
        )
        assert res_norm.status_code == 200
        norm_body = res_norm.json()
        assert isinstance(norm_body["isolation_outlier"], bool)

        res_shock = client.post(
            "/anomalies",
            json={"region": "ALL_INDIA", "actual_demand_mw": 310000.0},
        )
        assert res_shock.status_code == 200
        shock_body = res_shock.json()
        assert shock_body["residual_breach"] is True
        assert shock_body["isolation_outlier"] is True
        assert shock_body["is_structural"] is True
        assert len(shock_body["top_shap_features"]) == 3
        assert len(shock_body["anomaly_shap_features"]) == 3
        assert shock_body["anomaly_shap_features"] != norm_body["anomaly_shap_features"]
        assert {d["feature"] for d in shock_body["anomaly_shap_features"]} & {
            "demand_mw",
            "demand_delta_1h",
            "demand_delta_24h",
            "demand_zscore_24h",
        }

        res_drift = client.get("/drift?region=ALL_INDIA")
        assert res_drift.status_code == 200
        assert res_drift.json()["total_features"] == 12

        # untrusted origin must not receive permissive allow-credentials header
        res_cors = client.get("/health", headers={"Origin": "https://evil.example"})
        assert res_cors.headers.get("access-control-allow-credentials") is None
        assert res_cors.headers.get("access-control-allow-origin") != "*"

        res_404 = client.get("/nonexistent-api-route")
        assert res_404.status_code == 404
        assert "<title>404 Not Found | grid-telemetry-engine</title>" in res_404.text
        assert '<a href="/" class="btn-home">' in res_404.text
        assert "<main" in res_404.text

        for bad_json in (
            '{"region":"NR","actual_demand_mw":NaN}',
            '{"region":"NR","actual_demand_mw":Infinity}',
        ):
            res_nan = client.post(
                "/anomalies",
                content=bad_json,
                headers={"Content-Type": "application/json"},
            )
            assert res_nan.status_code == 422


def test_asgi_server_security_headers_routes_and_404(monkeypatch):
    monkeypatch.delenv("SUPABASE_DB_URL", raising=False)
    from src.server import app

    with TestClient(app) as client:
        for html_path in ("/", "/app"):
            for accept_encoding in ("identity", "gzip, deflate"):
                res_html = client.get(html_path, headers={"Accept-Encoding": accept_encoding})
                assert res_html.status_code == 200
                assert res_html.headers.get("x-content-type-options") == "nosniff"
                assert res_html.headers.get("x-frame-options") == "SAMEORIGIN"
                assert "max-age=" in res_html.headers.get("strict-transport-security", "")
                assert "frame-ancestors 'self'" in res_html.headers.get("content-security-policy", "")
                assert "https://*.clarity.ms" in res_html.headers.get("content-security-policy", "")
                assert "https://c.bing.com" in res_html.headers.get("content-security-policy", "")
                assert '<meta name="description"' in res_html.text
                assert 'id="gte-mobile-notice"' in res_html.text
                assert 'id="gte-consent-bar"' in res_html.text
                assert "100phhppsqj" in res_html.text
                assert "Best viewed on desktop or laptop" in res_html.text
                assert 'id="gte-mobile-notice-close"' in res_html.text
                assert "./assets-v2/static/js/" in res_html.text
                assert "no-store" in res_html.headers.get("cache-control", "")

        res_root = client.get("/")

        import re
        js_match = re.search(r"(\./assets-v2/static/js/[^\"]+)", res_root.text)
        assert js_match is not None
        asset_path = js_match.group(1).lstrip(".")
        res_asset = client.get(asset_path)
        assert res_asset.status_code == 200
        assert len(res_asset.content) > 100
        assert "max-age=86400" in res_asset.headers.get("cache-control", "")
        assert "immutable" not in res_asset.headers.get("cache-control", "").lower()

        # html spa fallback under /static/* must never be cached as an immutable/24h static asset
        res_static_fallback = client.get("/static/robots.txt")
        assert "no-store" in res_static_fallback.headers.get("cache-control", "")

        for health_path in ("/health", "/healthz"):
            res_health = client.get(health_path)
            assert res_health.status_code == 200
            health_json = res_health.json()
            assert health_json["status"] == "ok"
            assert health_json["artifacts_ready"] is True

        res_robots = client.get("/robots.txt")
        assert res_robots.status_code == 200
        assert "User-agent:" in res_robots.text

        assert client.get("/favicon.png").status_code == 200
        assert client.get("/favicon.ico").status_code == 200

        res_report = client.get("/reports/drift_report.html")
        assert res_report.status_code == 200
        assert "Statistical Drift Diagnostic Report" in res_report.text
        assert 'id="gte-consent-bar"' in res_report.text
        assert res_report.headers.get("x-snapshot-source") == "static_fallback"
        assert "no-store" in res_report.headers.get("cache-control", "")

        res_report_nr = client.get("/reports/drift_report.html?region=NR")
        assert res_report_nr.status_code == 200
        assert "NR — Northern Region" in res_report_nr.text

        res_report_invalid = client.get("/reports/drift_report.html?region=../src")
        assert res_report_invalid.status_code == 404

        res_404 = client.get("/nonexistent-route-audit-check")
        assert res_404.status_code == 404
        assert "<title>404 Not Found | grid-telemetry-engine</title>" in res_404.text
        assert "This Page Went Off the Grid" in res_404.text
        assert "Error 404" not in res_404.text
        assert ">Home</a>" in res_404.text
        assert "Return to Dashboard" not in res_404.text
        assert 'id="gte-consent-bar"' in res_404.text
        assert "<main" in res_404.text
        assert "<h1" in res_404.text

        for head_path in ("/", "/app"):
            res_head = client.head(head_path)
            assert res_head.status_code == 200
            assert "no-store" in res_head.headers.get("cache-control", "")


def test_security_middleware_blocks_raw_path_traversal():
    import asyncio
    from src.server import RouteAndSecurityMiddleware

    async def upstream(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    mw = RouteAndSecurityMiddleware(upstream)

    async def probe(path: str, raw_path: bytes) -> int:
        sent = []
        scope = {"type": "http", "method": "GET", "path": path, "raw_path": raw_path, "headers": []}

        async def recv():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            sent.append(msg)

        await mw(scope, recv, send)
        return int(sent[0]["status"])

    assert asyncio.run(probe("/static/../src/server.py", b"/static/../src/server.py")) == 404
    assert asyncio.run(probe("/assets-v2/static/..%2f..%2fetc/passwd", b"/assets-v2/static/..%2f..%2fetc/passwd")) == 404
    assert asyncio.run(probe("/static/%2e%2e/server.py", b"/static/%2e%2e/server.py")) == 404
    assert asyncio.run(probe("/static/js/app.js", b"/static/js/app.js")) == 200


def test_security_middleware_handles_upstream_gzip_html():
    import gzip
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.responses import Response
    from starlette.routing import Route
    from src.server import RouteAndSecurityMiddleware, SEO_TITLE

    async def gzipped_html_endpoint(request):
        body = gzip.compress(
            b'<html><head><title>Streamlit</title></head><body><script src="./static/js/app.js"></script></body></html>'
        )
        return Response(
            content=body,
            media_type="text/html; charset=utf-8",
            headers={"Content-Encoding": "gzip"},
        )

    wrapped = Starlette(
        routes=[Route("/app", gzipped_html_endpoint)],
        middleware=[Middleware(RouteAndSecurityMiddleware)],
    )
    with TestClient(wrapped) as client:
        res = client.get("/app", headers={"Accept-Encoding": "gzip, deflate"})
        assert res.status_code == 200
        assert res.headers.get("content-encoding") is None
        assert f"<title>{SEO_TITLE}</title>" in res.text
        assert "./assets-v2/static/js/app.js" in res.text


def test_server_drift_db_fallback_and_health_readiness(monkeypatch):
    from unittest.mock import MagicMock, patch
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.routing import Route
    from src import server

    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_cursor.fetchone.return_value = ("<html><body>DB NR Report</body></html>",)

    test_srv = Starlette(
        routes=[
            Route("/reports/drift_report.html", server.drift_report_html, methods=["GET", "HEAD"]),
            Route("/health", server.health_json, methods=["GET", "HEAD"]),
            Route("/healthz", server.health_json, methods=["GET", "HEAD"]),
        ],
        middleware=[Middleware(server.RouteAndSecurityMiddleware)],
    )

    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql://mock:mock@localhost:5432/mock")
    server._clear_drift_report_cache()
    with TestClient(test_srv) as client:
        with patch("psycopg2.connect", return_value=mock_conn) as mock_connect:
            res_db = client.get("/reports/drift_report.html?region=NR")
            assert res_db.status_code == 200
            assert "DB NR Report" in res_db.text
            assert res_db.headers.get("x-snapshot-source") == "supabase_live"
            assert "no-store" in res_db.headers.get("cache-control", "")
            mock_conn.close.assert_called_once()
            # repeated request within ttl must hit in-memory cache instead of opening a new db session
            res_db_cached = client.get("/reports/drift_report.html?region=NR")
            assert res_db_cached.status_code == 200
            assert "DB NR Report" in res_db_cached.text
            assert res_db_cached.headers.get("x-snapshot-source") == "supabase_live"
            assert mock_connect.call_count == 1

        with patch("psycopg2.connect", side_effect=RuntimeError("db down")):
            res_deep_fail = client.get("/health?deep=1")
            assert res_deep_fail.status_code == 503
            deep_body = res_deep_fail.json()
            assert deep_body["status"] == "degraded"
            assert deep_body["db_connected"] is False
            assert "no-store" in res_deep_fail.headers.get("cache-control", "")

        from datetime import datetime, timezone

        deep_conn = MagicMock()
        deep_cursor = MagicMock()
        deep_conn.cursor.return_value.__enter__.return_value = deep_cursor
        deep_cursor.fetchone.return_value = (6, datetime(2026, 11, 28, 12, 15, tzinfo=timezone.utc))
        with patch("psycopg2.connect", return_value=deep_conn):
            res_deep_ok = client.get("/health?deep=1")
            assert res_deep_ok.status_code == 200
            deep_ok_body = res_deep_ok.json()
            assert deep_ok_body["status"] == "ok"
            assert deep_ok_body["db_connected"] is True
            assert deep_ok_body["snapshot_count"] == 6
            assert deep_ok_body["latest_snapshot_utc"] == "2026-11-28T12:15:00+00:00"
            deep_conn.close.assert_called_once()

        with patch.object(server, "validate_artifacts_presence", return_value=False):
            res_unhealthy = client.get("/healthz")
            assert res_unhealthy.status_code == 503
            assert res_unhealthy.json()["status"] == "unhealthy"
            assert res_unhealthy.json()["artifacts_ready"] is False


def test_rest_api_auth_rate_limit_headers_and_widened_parity(monkeypatch):
    from unittest.mock import patch
    from src.api import main as api_main
    from src.models import infer_and_detect, precompute as precompute_mod

    monkeypatch.setenv("API_AUTH_TOKEN", "test-secret-token-123")
    monkeypatch.setenv("API_COMPUTE_RATE_LIMIT_RPM", "20")
    monkeypatch.setenv("API_RATE_LIMIT_RPM", "30")

    with TestClient(api_main.app) as client:
        # health probes stay open without credentials and still carry security headers
        for probe in ("/health", "/healthz"):
            res_probe = client.get(probe)
            assert res_probe.status_code == 200
            assert res_probe.json()["artifacts_ready"] is True
            assert res_probe.headers.get("x-content-type-options") == "nosniff"
            assert res_probe.headers.get("x-frame-options") == "SAMEORIGIN"
            assert "max-age=" in res_probe.headers.get("strict-transport-security", "")
            assert res_probe.headers.get("cache-control") == "no-store"

        # unauthenticated or invalid credentials are rejected cleanly with 401
        res_no_auth = client.get("/regions")
        assert res_no_auth.status_code == 401
        assert res_no_auth.headers.get("www-authenticate") == "Bearer"
        assert res_no_auth.headers.get("x-content-type-options") == "nosniff"

        res_bad_auth = client.post(
            "/forecast",
            json={"region": "ALL_INDIA", "lookback_hours": 168},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert res_bad_auth.status_code == 401

        # valid Bearer or X-API-Key succeeds
        bearer_headers = {"Authorization": "Bearer test-secret-token-123"}
        key_headers = {"X-API-Key": "test-secret-token-123"}
        assert client.get("/regions", headers=bearer_headers).status_code == 200
        assert client.get("/drift/report?region=NR", headers=key_headers).status_code == 200
        assert client.get("/drift/report?region=INVALID", headers=key_headers).status_code == 400

        # invalid extreme or negative demand fails pydantic validation cleanly
        res_neg = client.post(
            "/anomalies",
            json={"region": "ALL_INDIA", "actual_demand_mw": -50.0},
            headers=bearer_headers,
        )
        assert res_neg.status_code == 422

        # widened=True vs widened=False CQR parity on POST /anomalies matching predict_quantiles(..., widened=...)
        cal = api_main.app_state["bundle"].quantile_calibration["ALL_INDIA"]
        expected_half_delta = float(cal["cqr_margin_90"]) - float(cal["cqr_margin_80"])

        with patch.object(precompute_mod, "load_precomputed_data", return_value={"widened": False}):
            res_w_false = client.post(
                "/anomalies",
                json={"region": "ALL_INDIA", "actual_demand_mw": 150000.0},
                headers=bearer_headers,
            )
            assert res_w_false.status_code == 200
            body_false = res_w_false.json()
            assert body_false["widened"] is False

        with patch.object(precompute_mod, "load_precomputed_data", return_value={"widened": True}):
            res_w_true = client.post(
                "/anomalies",
                json={"region": "ALL_INDIA", "actual_demand_mw": 150000.0},
                headers=bearer_headers,
            )
            assert res_w_true.status_code == 200
            body_true = res_w_true.json()
            assert body_true["widened"] is True

        width_false = body_false["predicted_p90_mw"] - body_false["predicted_p10_mw"]
        width_true = body_true["predicted_p90_mw"] - body_true["predicted_p10_mw"]
        if expected_half_delta > 0:
            assert width_true > width_false
            assert body_true["predicted_p10_mw"] <= body_false["predicted_p10_mw"]
            assert body_true["predicted_p90_mw"] > body_false["predicted_p90_mw"]
            # parity check: widened margin delta equals cqr_margin_90 - cqr_margin_80 up to quantile sorting
            assert expected_half_delta - 0.1 <= (width_true - width_false) <= (2.0 * expected_half_delta) + 0.1

        # repeated uncached lookback_hours=169 or >240 coalesce onto in-memory live forecast TTL cache
        orig_gen = infer_and_detect.generate_72h_multi_step_forecast
        with patch.object(api_main, "generate_72h_multi_step_forecast", wraps=orig_gen) as spy_gen:
            res_169_a = client.post(
                "/forecast",
                json={"region": "NR", "lookback_hours": 169},
                headers=key_headers,
            )
            res_169_b = client.post(
                "/forecast",
                json={"region": "NR", "lookback_hours": 169},
                headers=key_headers,
            )
            assert res_169_a.status_code == 200
            assert res_169_b.status_code == 200
            assert spy_gen.call_count == 1

            # lookback values above 240 clamp to MAX_INFERENCE_LOOKBACK_HOURS (240) cleanly
            res_300 = client.post(
                "/forecast",
                json={"region": "NR", "lookback_hours": 300},
                headers=key_headers,
            )
            assert res_300.status_code == 200
            assert res_300.json()["effective_lookback_hours"] == 240
            assert client.post(
                "/forecast",
                json={"region": "NR", "lookback_hours": 480},
                headers=key_headers,
            ).status_code == 200
            assert spy_gen.call_count == 2

        # compute rate limit enforcement returns 429 + Retry-After + security headers
        api_main.rate_limiter.reset()
        monkeypatch.setenv("API_COMPUTE_RATE_LIMIT_RPM", "2")
        assert client.post(
            "/forecast", json={"region": "ALL_INDIA", "lookback_hours": 168}, headers=key_headers
        ).status_code == 200
        assert client.post(
            "/forecast", json={"region": "ALL_INDIA", "lookback_hours": 168}, headers=key_headers
        ).status_code == 200
        res_429 = client.post(
            "/forecast", json={"region": "ALL_INDIA", "lookback_hours": 168}, headers=key_headers
        )
        assert res_429.status_code == 429
        assert int(res_429.headers["retry-after"]) >= 1
        assert res_429.headers.get("x-content-type-options") == "nosniff"


def test_library_imports_do_not_configure_root_logging():
    import subprocess
    import sys

    code = (
        "import logging, src.ingestion.cleanup, src.ingestion.fetch_telemetry, "
        "src.models.load_artifacts, src.models.explainers, src.models.infer_and_detect, "
        "src.models.precompute, src.monitoring.drift_check, src.server, src.api.main; "
        "assert len(logging.getLogger().handlers) == 0, logging.getLogger().handlers"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_server_health_caches_artifact_checksum_verification():
    from unittest.mock import patch
    from starlette.applications import Starlette
    from starlette.routing import Route
    from src import server
    from src.models import load_artifacts

    server._clear_artifacts_health_cache()
    health_srv = Starlette(routes=[Route("/health", server.health_json, methods=["GET", "HEAD"])])
    with TestClient(health_srv) as client:
        with patch.object(
            load_artifacts, "_compute_file_sha256", wraps=load_artifacts._compute_file_sha256
        ) as spy_sha:
            assert client.get("/health").status_code == 200
            first_calls = spy_sha.call_count
            assert first_calls > 0
            assert client.get("/health").status_code == 200
            assert client.head("/health").status_code == 200
            assert spy_sha.call_count == first_calls


def test_rest_api_all_india_custom_lookback_reconciles_and_proxy_ip(monkeypatch):
    from src.api import main as api_main
    from src.models.infer_and_detect import SUB_REGIONS

    monkeypatch.delenv("API_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("GRID_API_KEY", raising=False)
    api_main.rate_limiter.reset()
    with api_main._LIVE_CACHE_LOCK:
        api_main._LIVE_FORECAST_CACHE.clear()

    with TestClient(api_main.app) as client:
        sub_p50_by_reg = {}
        for sub in SUB_REGIONS:
            res_sub = client.post("/forecast", json={"region": sub, "lookback_hours": 240})
            assert res_sub.status_code == 200
            sub_p50_by_reg[sub] = [f["forecast_p50"] for f in res_sub.json()["forecasts"]]

        res_ai = client.post("/forecast", json={"region": "ALL_INDIA", "lookback_hours": 240})
        assert res_ai.status_code == 200
        ai_fcs = res_ai.json()["forecasts"]
        assert len(ai_fcs) == 72
        for h in range(72):
            expected_sum = sum(sub_p50_by_reg[sub][h] for sub in SUB_REGIONS)
            assert abs(ai_fcs[h]["forecast_p50"] - expected_sum) <= 0.15

        # rate limiter keys by verified edge ip rather than spoofable cf-connecting-ip alone
        api_main.rate_limiter.reset()
        monkeypatch.setenv("API_RATE_LIMIT_RPM", "1")
        assert client.get(
            "/regions",
            headers={"CF-Connecting-IP": "1.2.3.4", "X-Forwarded-For": "9.9.9.9"},
        ).status_code == 200
        # spoofing a different CF-Connecting-IP without CF-Ray still shares the 9.9.9.9 bucket
        assert client.get(
            "/regions",
            headers={"CF-Connecting-IP": "5.6.7.8", "X-Forwarded-For": "9.9.9.9"},
        ).status_code == 429
        # genuine Cloudflare edge request (with CF-Ray) isolates distinct CF-Connecting-IP
        assert client.get(
            "/regions",
            headers={"CF-Ray": "abc123", "CF-Connecting-IP": "5.6.7.8", "X-Forwarded-For": "9.9.9.9"},
        ).status_code == 200