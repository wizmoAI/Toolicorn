"""Lazy exports of a package (PEP 562): torch-dependent names are imported on first use.

So `import toolicorn`, `toolicorn --help` and `toolicorn format` do not load torch and transformers.
"""

import importlib
from collections.abc import Callable, Mapping


def lazy(
    package: str, exports: Mapping[str, str], eager: Mapping[str, object]
) -> tuple[Callable[[str], object], Callable[[], list[str]]]:
    """__getattr__ and __dir__ for a package: exports maps a name to the module it is defined in."""

    def __getattr__(name: str) -> object:  # noqa: N807 - the module hook of PEP 562
        module = exports.get(name)
        if module is None:
            msg = f"module {package!r} has no attribute {name!r}"
            raise AttributeError(msg)
        return getattr(importlib.import_module(module), name)

    def __dir__() -> list[str]:  # noqa: N807 - the module hook of PEP 562
        return sorted({*eager, *exports})

    return __getattr__, __dir__
