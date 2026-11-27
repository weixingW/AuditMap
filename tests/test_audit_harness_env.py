"""Prompt selection and the MCP server's environment for the released variant (E3)."""
from types import SimpleNamespace

import pytest

from svh import prompt as P
from svh.harnesses import base as B


def _ac(tmp_path, cogmap=True):
    (tmp_path / "recon").mkdir(exist_ok=True)
    (tmp_path / "recon" / "41069025.npz").write_bytes(b"")
    return B.AdapterConfig(gateway="http://127.0.0.1:8787", video_root="data/vsi/videos",
                           model="qwen3.8-27b", condition_id="x", out_dir=tmp_path,
                           cfg={"geometry": {"recon_root": str(tmp_path / "recon")},
                                "cogmap": {"enabled": cogmap}})


ITEM = SimpleNamespace(id="7", video_key="arkitscenes/41069025", question="How many chairs?",
                       options=None, question_type="object_counting")
NO_RECON = SimpleNamespace(id="8", video_key="scannet/scene9999_00", question="How many chairs?",
                           options=None, question_type="object_counting")

E3 = {"SVH_AUDIT": "1", "SVH_AUDIT_MODE": "B", "SVH_AUDIT_VALUES": "0", "SVH_PROMPT_VARIANT": "E3"}


def _set(monkeypatch, env):
    for k in ("SVH_AUDIT", "SVH_AUDIT_MODE", "SVH_AUDIT_VALUES", "SVH_PROMPT_VARIANT", "SVH_AUDIT_VISIBLE",
              "SVH_AUDIT_PERCEPTION", "SVH_AUDIT_IDENTITY_CHECK", "SVH_AUDIT_PERCEPTION_HOLD", "SVH_NO_MAP",
              "SVH_PROMPT_ADDENDUM", "SVH_REASONING_DIR"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_audit_off_env_unchanged(monkeypatch, tmp_path):
    _set(monkeypatch, {"SVH_PROMPT_VARIANT": "E3"})
    env = B.mcp_config_json(ITEM.video_key, _ac(tmp_path), ITEM)["mcpServers"]["svh-frames"]["env"]
    assert not any(k.startswith("SVH_AUDIT") for k in env) and "SVH_REASONING_DIR" not in env


def test_variant_e3_prompt_and_env(monkeypatch, tmp_path):
    _set(monkeypatch, {**E3, "SVH_REASONING_DIR": str(tmp_path / "rdir")})
    ac = _ac(tmp_path)
    env = B.mcp_config_json(ITEM.video_key, ac, ITEM)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT"] == "1" and env["SVH_AUDIT_MODE"] == "B" and env["SVH_AUDIT_VALUES"] == "0"
    assert env["SVH_AUDIT_GATEWAY"] == ac.gateway and env["SVH_AUDIT_LLM_MODEL"] == ac.model
    assert env["SVH_REASONING_DIR"] == str(tmp_path / "rdir")
    p = B.question_prompt(ITEM, ac)
    assert p.startswith(P.AGENT_PROMPT_VARIANT_E3.strip())
    assert 'target="' in p and "redo_of" in p and "(r2.area_m2)" not in p and "FINAL ANSWER" in p
    assert B.prompt_version_for(ITEM, ac) == "prompt_v5_varE3"


def test_prompt_variant_must_match_audit_mode(monkeypatch, tmp_path):
    ac = _ac(tmp_path)
    for env in ({**E3, "SVH_AUDIT_MODE": "A"}, {"SVH_PROMPT_VARIANT": "E3"},
                {**E3, "SVH_AUDIT_PERCEPTION": "1"},
                {**E3, "SVH_AUDIT_IDENTITY_CHECK": "box+marker", "SVH_AUDIT_PERCEPTION_HOLD": "outside"}):
        _set(monkeypatch, env)
        with pytest.raises(ValueError):
            B.question_prompt(ITEM, ac)
        with pytest.raises(ValueError):                      # refused before the episode starts, too
            B.prompt_version_for(ITEM, ac)


@pytest.mark.parametrize("variant", ["", "C", "D", "E", "E2", "DA1", "CA"])
def test_only_the_released_variants_run_with_the_map(monkeypatch, tmp_path, variant):
    _set(monkeypatch, {**E3, "SVH_PROMPT_VARIANT": variant})
    with pytest.raises(ValueError, match=r"E3 \(AuditMap\)"):
        B.question_prompt(ITEM, _ac(tmp_path))


def test_fix_and_report_switches_reach_the_server(monkeypatch, tmp_path):
    _set(monkeypatch, {**E3})
    monkeypatch.setenv("SVH_AUDIT_ACT", "advise")
    monkeypatch.setenv("SVH_AUDIT_FIX", "1")
    monkeypatch.setenv("SVH_AUDIT_REPORT", "precise")
    env = B.mcp_config_json(ITEM.video_key, _ac(tmp_path), ITEM)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_FIX"] == "1" and env["SVH_AUDIT_REPORT"] == "precise"


def test_a_video_without_a_reconstruction_gets_the_frame_tool_prompt(monkeypatch, tmp_path):
    _set(monkeypatch, E3)
    ac = _ac(tmp_path)
    assert B.question_prompt(NO_RECON, ac).startswith(P.AGENT_PROMPT.strip())
    assert B.prompt_version_for(NO_RECON, ac) == P.PROMPT_VERSION == "prompt_v1"
    env = B.mcp_config_json(NO_RECON.video_key, ac, NO_RECON)["mcpServers"]["svh-frames"]["env"]
    assert "SVH_RECON" not in env and "SVH_COGMAP" not in env


def test_a_reconstruction_needs_the_map_or_the_no_map_arm(monkeypatch, tmp_path):
    _set(monkeypatch, E3)
    ac = _ac(tmp_path, cogmap=False)
    with pytest.raises(ValueError, match="cognitive map"):
        B.question_prompt(ITEM, ac)
    monkeypatch.setenv("SVH_NO_MAP", "1")
    assert B.question_prompt(ITEM, ac).startswith(P.AGENT_PROMPT_VARIANT_E3_NOMAP.strip())
    assert B.prompt_version_for(ITEM, ac) == "prompt_v5_varE3_nomap"


def test_checker_box_settings_reach_the_server(monkeypatch, tmp_path):
    """The relocalizer reads these inside the MCP server process, whose environment is the one built here."""
    _set(monkeypatch, E3)
    for k, v in {"SVH_AUDIT_BOX_UNITS": "pixel", "SVH_AUDIT_BOX_ORDER": "xyxy",
                 "SVH_AUDIT_CHECKER_MAX_TOKENS": "2048"}.items():
        monkeypatch.setenv(k, v)
    env = B.mcp_config_json(ITEM.video_key, _ac(tmp_path), ITEM)["mcpServers"]["svh-frames"]["env"]
    assert env["SVH_AUDIT_BOX_UNITS"] == "pixel" and env["SVH_AUDIT_BOX_ORDER"] == "xyxy"
    assert env["SVH_AUDIT_CHECKER_MAX_TOKENS"] == "2048"
    monkeypatch.delenv("SVH_AUDIT_BOX_UNITS")
    env = B.mcp_config_json(ITEM.video_key, _ac(tmp_path), ITEM)["mcpServers"]["svh-frames"]["env"]
    assert "SVH_AUDIT_BOX_UNITS" not in env                    # unset stays unset: the model-name default applies


def test_the_paper_configuration_reaches_the_server(monkeypatch, tmp_path):
    paper = {**E3, "SVH_AUDIT_LIVE": "1", "SVH_AUDIT_PART_NAMES": "object", "SVH_AUDIT_IDENTITY_CHECK": "box",
             "SVH_AUDIT_ACT": "force", "SVH_AUDIT_NV_SEARCH": "1", "SVH_AUDIT_NO_CARRY": "1",
             "SVH_AUDIT_REMEMBER": "1", "SVH_AUDIT_MAP_ALL": "1", "SVH_AUDIT_ROLLBACK": "1", "SVH_AUDIT_NV_RINGS": "1",
             "SVH_AUDIT_CLOSEST": "1", "SVH_AUDIT_NV_REFOCUS": "1", "SVH_AUDIT_FIX_USABLE": "1",
             "SVH_AUDIT_WATCH_ACCEPT": "1", "SVH_AUDIT_KEEP_SEARCHING": "1", "SVH_MAP_FORCE": "1", "SVH_MAP_EDIT": "1",
             "SVH_MAP_CAPTION": "0", "SVH_OVERVIEW": "1"}
    _set(monkeypatch, paper)
    env = B.mcp_config_json(ITEM.video_key, _ac(tmp_path), ITEM)["mcpServers"]["svh-frames"]["env"]
    assert {k: env.get(k) for k in paper if k != "SVH_PROMPT_VARIANT"} == \
        {k: v for k, v in paper.items() if k != "SVH_PROMPT_VARIANT"}
