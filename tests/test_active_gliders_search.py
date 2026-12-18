"""get_active_gliders: the NGDAC search must time out, not hang the cron."""
import datetime as dt

import httpx
import pytest

from ioos_model_comparisons import platforms

T1 = dt.datetime(2026, 12, 18)
BBOX = [119.75, 190.25, -30.25, 27]


def _patch_get(monkeypatch, fn):
    calls = []

    def fake_get(url, **kw):
        calls.append(kw)
        return fn(url)

    monkeypatch.setattr(platforms.httpx, "get", fake_get)
    return calls


def test_search_timeout_returns_empty(monkeypatch):
    def hang(url):
        raise httpx.ReadTimeout("no answer")

    calls = _patch_get(monkeypatch, hang)
    df = platforms.get_active_gliders(BBOX, T1 - dt.timedelta(days=1), T1, timeout=7)
    assert df.empty
    assert calls == [{"timeout": 7, "follow_redirects": True}]


def test_search_no_matches_returns_empty(monkeypatch):
    # ERDDAP answers a search with no results with 404.
    _patch_get(monkeypatch, lambda url: httpx.Response(404, request=httpx.Request("GET", url)))
    assert platforms.get_active_gliders(BBOX, T1 - dt.timedelta(days=1), T1).empty


def test_search_server_error_returns_empty(monkeypatch):
    _patch_get(monkeypatch, lambda url: httpx.Response(503, request=httpx.Request("GET", url)))
    assert platforms.get_active_gliders(BBOX, T1 - dt.timedelta(days=1), T1).empty
