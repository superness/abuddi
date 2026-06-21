from .base import Backend
from .deepseek import DeepSeekBackend
from .abuddi_deepseek import AbuddiDeepSeekBackend

BACKENDS: dict[str, type] = {
    "deepseek": DeepSeekBackend,
    "abuddi-deepseek": AbuddiDeepSeekBackend,
}

# Allowed DeepSeek V4 model ids for explicit per-session selection.
DEFAULT_MODEL = "deepseek-v4-flash"
ALLOWED_MODELS = {"deepseek-v4-flash", "deepseek-v4-pro"}


def get_backend(name: str) -> Backend:
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown backend: {name!r}. Available: {sorted(BACKENDS)}"
        )
    return cls()
