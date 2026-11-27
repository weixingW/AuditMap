"""The no-map addenda keep the overview and measurement instructions without mentioning the map."""
from svh.prompt import AGENT_PROMPT_VARIANT_E3_NOMAP, PROMPT_ADDENDA


def test_nomap_addenda_have_no_map_wording():
    text = AGENT_PROMPT_VARIANT_E3_NOMAP + PROMPT_ADDENDA["overviewnm"] + PROMPT_ADDENDA["measure"]
    low = text.lower()
    assert "cognitive map" not in low and "map_view" not in low and "map_write" not in low


def test_overviewnm_keeps_the_overview_instruction():
    ov, nm = PROMPT_ADDENDA["overview"], PROMPT_ADDENDA["overviewnm"]
    assert "64 frames" in nm and "describe_video" in nm
    # identical up to the map sentence
    assert ov.split("- This overview")[0].split() == nm.split("- This overview")[0].split()


def test_measure_is_the_mapforce2_measurement_bullet():
    bullet = PROMPT_ADDENDA["mapforce2"].split("- The map keeps evidence; it does not measure for you. ")[1]
    assert " ".join(bullet.split()).lower()[:60] == " ".join(PROMPT_ADDENDA["measure"].split("- ")[1].split()).lower()[:60]


def test_auditmap_addenda_unchanged():
    assert PROMPT_ADDENDA["overview"].startswith("THE OPENING OVERVIEW")
    assert "stays at the top of your cognitive map" in PROMPT_ADDENDA["overview"]
    assert PROMPT_ADDENDA["mapforce2"].startswith("YOUR COGNITIVE MAP KEEPS EVERYTHING")
