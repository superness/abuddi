from agent_orchestrator import reload_agents
from backends.abuddi_deepseek import build_triage_prompt


def test_triage_prompt_embeds_the_hat_menu():
    reload_agents()
    prompt = build_triage_prompt()
    for hat in ["sub-ic", "browser_commander", "feature-owner", "product-maestro"]:
        assert hat in prompt


def test_triage_prompt_instructs_per_subtask_hat_selection():
    reload_agents()
    prompt = build_triage_prompt()
    assert '"hat"' in prompt
    # still asks for the score/decision contract
    assert "COMPLEXITY_SCORE" in prompt
    assert "MAESTRO_DECISION" in prompt
