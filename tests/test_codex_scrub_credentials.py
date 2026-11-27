"""The Codex process inherits no credentials from the launching shell."""
from svh.harnesses.codex import scrub_credentials


def test_credentials_are_dropped_and_the_gateway_placeholder_kept():
    env = {"PATH": "/usr/bin", "HOME": "/tmp/h", "OPENAI_API_KEY": "x", "HF_TOKEN": "x", "MY_SERVICE_SECRET": "x",
           "DB_PASSWORD": "x", "CLOUD_PROFILE": "x", "GOOGLE_APPLICATION_CREDENTIALS": "x",
           "SVH_GATEWAY_KEY": "svh-gateway-local", "CODEX_HOME": "/tmp/c"}
    out = scrub_credentials(dict(env))
    assert out == {"PATH": "/usr/bin", "HOME": "/tmp/h", "SVH_GATEWAY_KEY": "svh-gateway-local", "CODEX_HOME": "/tmp/c"}
