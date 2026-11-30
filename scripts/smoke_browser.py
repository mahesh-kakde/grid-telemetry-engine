"""Headless Playwright browser smoke check for desktop and mobile UI routes."""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

from playwright.sync_api import sync_playwright

BASE_URL = "http://127.0.0.1:7860"


def _wait_for_health(timeout_sec: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_sec
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=3.0) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if payload.get("status") == "ok" and payload.get("artifacts_ready"):
                        return
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Server did not become healthy within {timeout_sec}s: {last_err}")


def _check_static_endpoints() -> None:
    with urllib.request.urlopen(f"{BASE_URL}/robots.txt", timeout=5.0) as resp:
        assert resp.status == 200
        assert "User-agent:" in resp.read().decode("utf-8")

    with urllib.request.urlopen(f"{BASE_URL}/reports/drift_report.html?region=ALL_INDIA", timeout=5.0) as resp:
        assert resp.status == 200
        assert "Statistical Drift Diagnostic Report" in resp.read().decode("utf-8")


def _assert_no_horizontal_overflow(page, label: str) -> None:
    metrics = page.evaluate(
        "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth })"
    )
    if metrics["scrollWidth"] > metrics["innerWidth"] + 2:
        raise AssertionError(
            f"{label}: horizontal overflow detected "
            f"(scrollWidth={metrics['scrollWidth']}, innerWidth={metrics['innerWidth']})"
        )


def _run_desktop_checks(browser) -> None:
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    page = context.new_page()
    errors: list[str] = []
    bad_responses: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on(
        "response",
        lambda resp: bad_responses.append(f"{resp.status} {resp.url}") if resp.status >= 500 else None,
    )

    page.goto(BASE_URL, wait_until="domcontentloaded", timeout=30000)
    page.get_by_text("National Power Grid Telemetry").wait_for(state="visible", timeout=30000)
    page.get_by_text("Demand Forecast (All India)").wait_for(state="visible", timeout=30000)
    assert not page.locator("#gte-mobile-notice").is_visible()
    _assert_no_horizontal_overflow(page, "desktop-forecast")

    page.locator(".st-key-nav_control").get_by_text("Anomaly Check", exact=True).click()
    page.get_by_text("Gate 1: Isolation Forest").wait_for(state="visible", timeout=20000)
    assert page.locator('button.info-tip[type="button"][aria-label]').count() >= 3
    _assert_no_horizontal_overflow(page, "desktop-anomaly")

    page.locator(".st-key-nav_control").get_by_text("Info for Nerds", exact=True).click()
    page.get_by_text("System Stack Summary").wait_for(state="visible", timeout=20000)
    stack_table = page.locator("table.stack-table")
    stack_table.wait_for(state="visible", timeout=10000)
    box = stack_table.bounding_box()
    assert box is not None and box["width"] <= 1280
    _assert_no_horizontal_overflow(page, "desktop-nerds")

    if errors or bad_responses:
        raise AssertionError(f"Desktop smoke errors={errors} bad_responses={bad_responses}")
    context.close()


def _run_mobile_checks(browser) -> None:
    context = browser.new_context(
        viewport={"width": 390, "height": 844},
        has_touch=True,
        is_mobile=True,
    )
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))

    page.goto(BASE_URL, wait_until="domcontentloaded", timeout=30000)
    mobile_notice = page.locator("#gte-mobile-notice")
    mobile_notice.wait_for(state="visible", timeout=15000)
    assert "Best viewed on desktop or laptop" in mobile_notice.inner_text()
    page.locator("#gte-mobile-notice-close").tap()
    mobile_notice.wait_for(state="detached", timeout=10000)

    page.get_by_text("National Power Grid Telemetry").wait_for(state="visible", timeout=30000)
    _assert_no_horizontal_overflow(page, "mobile-forecast")

    first_tip = page.locator("button.info-tip").first
    first_tip.wait_for(state="visible", timeout=10000)
    first_tip.tap()
    _assert_no_horizontal_overflow(page, "mobile-tooltip-tap")

    page.locator(".st-key-nav_control").get_by_text("Info for Nerds", exact=True).click()
    page.get_by_text("System Stack Summary").wait_for(state="visible", timeout=20000)
    page.locator("table.stack-table").wait_for(state="visible", timeout=10000)
    _assert_no_horizontal_overflow(page, "mobile-nerds")

    if errors:
        raise AssertionError(f"Mobile smoke errors={errors}")
    context.close()


def main() -> int:
    env = os.environ.copy()
    env.setdefault("ARTIFACTS_PATH", "artifacts")
    env["SUPABASE_DB_URL"] = ""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.server:app",
            "--host",
            "127.0.0.1",
            "--port",
            "7860",
            "--workers",
            "1",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        _wait_for_health()
        _check_static_endpoints()
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                _run_desktop_checks(browser)
                _run_mobile_checks(browser)
            finally:
                browser.close()
        print("Browser smoke check passed on desktop (1280x800) and mobile (390x844).")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())