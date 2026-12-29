"""The primary API is enhanced.delayed.DelayedExtra. Older models remain available."""

__all__ = ["DelayedExtra"]


def __getattr__(name):
    if name == "DelayedExtra":
        from .delayed import DelayedExtra
        return DelayedExtra
    raise AttributeError(name)
