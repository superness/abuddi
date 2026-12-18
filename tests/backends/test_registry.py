import pytest
import os


@pytest.fixture(autouse=True)
def deepseek_api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")


def test_get_backend_ollama_not_registered():
    # backends/ollama.py is deliberately left out of BACKENDS (its `ollama`
    # dependency is dev-only and the frozen build excludes it), so selecting it
    # must fail cleanly rather than import a missing package.
    from backends import get_backend
    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend("ollama")


def test_get_backend_deepseek():
    from backends import get_backend
    backend = get_backend("deepseek")
    assert backend.__class__.__name__ == "DeepSeekBackend"


def test_get_backend_unknown_raises():
    from backends import get_backend
    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend("anthropic")


def test_backends_dict_registered_names():
    from backends import BACKENDS
    assert set(BACKENDS) == {"deepseek", "abuddi-deepseek"}


def test_get_backend_abuddi_deepseek():
    from backends import get_backend
    backend = get_backend("abuddi-deepseek")
    assert backend.__class__.__name__ == "AbuddiDeepSeekBackend"


def test_backends_expose_model():
    from backends import BACKENDS
    for name, cls in BACKENDS.items():
        assert hasattr(cls, "MODEL"), f"{name} backend missing MODEL"


def test_model_constants():
    from backends import ALLOWED_MODELS, DEFAULT_MODEL
    assert DEFAULT_MODEL == "deepseek-v4-flash"
    assert ALLOWED_MODELS == {"deepseek-v4-flash", "deepseek-v4-pro"}
