from agent_orchestrator import (
    reload_agents,
    format_agent_menu,
    resolve_hat,
    MAX_DELEGATION_DEPTH,
    depth_exhausted,
)


def test_menu_lists_exactly_the_four_hats():
    reload_agents()
    menu = format_agent_menu()
    for hat in ["sub-ic", "browser_commander", "feature-owner", "product-maestro"]:
        assert f"- {hat}:" in menu, f"{hat} missing from menu"
    assert len(format_agent_menu().splitlines()) == 4


def test_menu_excludes_deleted_hats():
    reload_agents()
    menu = format_agent_menu()
    assert "code_implementer" not in menu
    assert "synthesizer" not in menu


def test_menu_uses_description_text():
    reload_agents()
    menu = format_agent_menu()
    assert "single-slice code or file change" in menu
    assert "live browser" in menu


def test_resolve_hat_keeps_known_hats():
    reload_agents()
    assert resolve_hat("sub-ic") == "sub-ic"
    assert resolve_hat("feature-owner") == "feature-owner"


def test_resolve_hat_falls_back_on_unknown():
    reload_agents()
    assert resolve_hat("nonexistent-hat") == "sub-ic"
    assert resolve_hat("") == "sub-ic"


def test_max_delegation_depth_is_three():
    assert MAX_DELEGATION_DEPTH == 3


def test_depth_exhausted_cutoff():
    assert depth_exhausted(0) is False
    assert depth_exhausted(2) is False
    assert depth_exhausted(3) is True
    assert depth_exhausted(4) is True
