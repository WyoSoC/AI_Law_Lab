"""Choosing the model a study is researched with. No database or cluster needed."""
from __future__ import annotations

import pytest

from ailawlab import research
from ailawlab.config import settings
from ailawlab.models import research_models, too_large
from ailawlab.web.app import templates
from ailawlab.web.views import experiment_view

MODELS = [{"name": "gemma4:latest", "params": "8B", "tools": True, "thinking": True},
          {"name": "hermes3:latest", "params": "8B", "tools": True, "thinking": False},
          {"name": "qwen3.8:latest", "params": "27.3B", "tools": True, "thinking": True}]


def test_the_run_chooses_over_the_experiment_over_the_default():
    pick = research.research_settings
    assert settings.agent_model == "gemma4:latest"
    assert pick({})["research_model"] == pick({"research_model": ""})["research_model"] == "gemma4:latest"
    assert pick({"research_model": "qwen3.8:latest"})["research_model"] == "qwen3.8:latest"
    assert pick({"research_model": "qwen3.8:latest"},
                {"research_model": "gemma4:latest"})["research_model"] == "gemma4:latest"


def test_only_models_that_call_tools_and_reason_do_research():
    assert [m["name"] for m in research_models(MODELS)] == ["gemma4:latest", "qwen3.8:latest"]


def test_a_model_too_large_to_run_safely_is_not_offered():
    assert too_large({"size": 90.2e9}) and not too_large({"size": 25.4e9}) and not too_large({})


async def test_a_model_research_cannot_use_is_refused(monkeypatch):
    async def offered():
        return MODELS
    monkeypatch.setattr(research, "chat_models", offered)
    await research.check_research_model("qwen3.8:latest")
    for name in ("hermes3:latest", "gone:latest"):
        with pytest.raises(ValueError, match="not one of the lab's research models"):
            await research.check_research_model(name)

    async def none_answered():
        return []
    monkeypatch.setattr(research, "chat_models", none_answered)
    await research.check_research_model("qwen3.8:latest")


def _form(config: dict) -> tuple[dict, str]:
    view = experiment_view({"name": "S", "mode": "agentic_workflow", "config": config}, [])
    macro = templates.env.get_template("_research_opts.html").module.research_opts
    return view, str(macro("net", [], "x()", view["launch_defaults"], research_models(MODELS), "gemma4:latest"))


def test_the_form_starts_on_the_experiments_model():
    view, html = _form({"research_model": "qwen3.8:latest"})
    assert next(f for f in view["facts"] if f["label"] == "Model")["value"] == "qwen3.8"
    assert '<option value="qwen3.8:latest" selected>' in html
    assert "(lab default)" in html and "hermes3" not in html
    _, html = _form({})
    assert '<option value="gemma4:latest" selected>' in html
    _, html = _form({"research_model": "gone:latest"})
    assert "gone (not available now)" in html
