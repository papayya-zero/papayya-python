"""Budgets are not part of Papayya's mechanics (plan 72).

Spend is tracked and shown — per item, per run, from your rate card — and
nothing about it ever pauses, defers or refuses work. The budget parameters
older code passes are accepted so that code keeps running, and ignored.

``FutureWarning``, not ``DeprecationWarning``: the latter is shown only when
attributed to ``__main__``, and these calls come from a customer's own module,
so a DeprecationWarning would tell nobody.
"""

from __future__ import annotations

import warnings

MESSAGE = ("{name} is ignored: Papayya tracks spend but never caps it — "
           "nothing pauses or stops on a budget.")

_warned: set[str] = set()


def warn_ignored(name: str, *, stacklevel: int = 3) -> None:
    """Warn once per process that a budget parameter does nothing."""
    if name in _warned:
        return
    _warned.add(name)
    warnings.warn(MESSAGE.format(name=name), FutureWarning, stacklevel=stacklevel)
