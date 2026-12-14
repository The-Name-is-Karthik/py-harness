"""Name -> harness class registry, so evolved subclasses can be selected by name (e.g. via HTTP)."""

from __future__ import annotations

from harness.base import BaseHarness

_CLASSES: dict[str, type[BaseHarness]] = {"BaseHarness": BaseHarness}


def register_harness_class(cls: type[BaseHarness], name: str | None = None) -> type[BaseHarness]:
    """Register a BaseHarness subclass under `name` (default: its class name). Usable as a decorator."""
    if not (isinstance(cls, type) and issubclass(cls, BaseHarness)):
        raise TypeError(f"{cls!r} is not a BaseHarness subclass")
    _CLASSES[name or cls.__name__] = cls
    return cls


def resolve_harness_class(name: str) -> type[BaseHarness]:
    """Look up a registered harness class; raises ValueError listing valid names."""
    try:
        return _CLASSES[name]
    except KeyError:
        raise ValueError(
            f"Unknown harness_class '{name}'. Registered: {', '.join(sorted(_CLASSES))}"
        ) from None


def registered_harness_classes() -> list[str]:
    return sorted(_CLASSES)
