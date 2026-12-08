import pytest

from app.controls import load_controls, route_control


def test_iso27001_2022_catalog_completeness():
    controls = load_controls()
    themes = [c for c in controls if c.get("is_theme")]
    subcontrols = [c for c in controls if not c.get("is_theme")]

    assert len(themes) == 4
    assert len(subcontrols) == 93
    assert len(controls) == 97


def test_deterministic_regex_routing_prefers_subcontrol():
    ctrl, method = route_control(
        "Under A.8 technological controls, how is A.8.24 cryptography enforced?"
    )
    assert method == "regex_id"
    assert ctrl is not None
    assert ctrl["id"] == "A.8.24"

    ctrl_lower, method_lower = route_control("Explain control a.5.01 please.")
    assert method_lower == "regex_id"
    assert ctrl_lower is not None
    assert ctrl_lower["id"] == "A.5.1"


def test_explicit_control_routing_and_unknown_error():
    ctrl, method = route_control(
        "Check this document", explicit_control_id="a.6.3"
    )
    assert method == "explicit"
    assert ctrl is not None
    assert ctrl["id"] == "A.6.3"

    with pytest.raises(ValueError, match="Unknown ISO 27001 control ID"):
        route_control("Check this document", explicit_control_id="A.99.9")


def test_keyword_routing_and_unscoped_fallback():
    ctrl, method = route_control(
        "What does this policy require for multi-factor authentication and MFA?"
    )
    assert method == "keyword"
    assert ctrl is not None
    assert ctrl["id"] == "A.8.5"

    none_ctrl, unscoped_method = route_control("What is the company street address?")
    assert unscoped_method == "unscoped"
    assert none_ctrl is None


def test_controls_endpoint_filtering(client):
    all_resp = client.get("/controls")
    assert all_resp.status_code == 200
    assert all_resp.json()["total"] == 97

    theme_resp = client.get("/controls", params={"theme": "A.7", "include_themes": "false"})
    assert theme_resp.status_code == 200
    data = theme_resp.json()
    assert data["total"] == 14
    assert all(c["theme"] == "A.7" and not c["is_theme"] for c in data["controls"])
