from collections.abc import Callable
from importlib import import_module


def lazy_exports(**modules: tuple[str, ...]) -> Callable[[str], object]:
    exports = {name: module for module, names in modules.items() for name in names}

    def resolve(name: str) -> object:
        if name not in exports:
            raise AttributeError(name)
        return getattr(import_module(f"ai_routing.offline.{exports[name]}"), name)

    return resolve
