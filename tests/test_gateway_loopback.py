"""The gateway has no authentication of its own (the harness and the auditor's checker call it without credentials),
so it answers loopback clients only, whatever address it is bound to; `python -m svh.gateway` binds 127.0.0.1."""
import pytest
from fastapi.testclient import TestClient

from svh.gateway.__main__ import main as _main  # noqa: F401  (importable entrypoint)
from svh.gateway.app import create_app


@pytest.mark.parametrize("peer", ["127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1"])
def test_loopback_clients_are_served(peer):
    r = TestClient(create_app(), client=(peer, 50000)).get("/healthz")
    assert r.status_code == 200 and r.json()["ok"] is True


@pytest.mark.parametrize("peer", ["10.0.0.5", "192.168.1.20", "2001:db8::1", "testclient", ""])
def test_other_clients_are_refused_on_every_route(peer):
    c = TestClient(create_app(), client=(peer, 50000))
    for method, path in (("get", "/healthz"), ("get", "/sessions"), ("post", "/sessions/s1/reset"),
                         ("post", "/s/s1/v1/responses"), ("post", "/v1/chat/completions")):
        r = getattr(c, method)(path, json={}) if method == "post" else c.get(path)
        assert r.status_code == 403 and r.json()["error"]["type"] == "forbidden"


def test_the_entrypoint_binds_loopback_by_default(monkeypatch):
    import sys

    import uvicorn
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    monkeypatch.setattr(sys, "argv", ["svh.gateway", "--port", "8799"])
    from svh.gateway.__main__ import main
    assert main() == 0
    assert seen["app"] == "svh.gateway.app:app" and seen["host"] == "127.0.0.1" and seen["port"] == 8799
