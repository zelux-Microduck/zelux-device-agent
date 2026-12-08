"""Compatibility imports for the standalone fan driver and the offline simulator."""
from __future__ import annotations

from typing import Any

try:
    from zelux_drivers.fan import (
        FanServiceDriver as RadxaFan, FanHelper, FanRequestError, FanUnavailable,
        DEFAULT_PCT, clamp_pct, normalize_curve,
    )
except ImportError:
    try:
        # Independently upgraded Agents can still use the pre-neutral-path package.
        from zelux_drivers.radxa.fan import (
            RadxaFan, FanHelper, FanRequestError, FanUnavailable,
            DEFAULT_PCT, clamp_pct, normalize_curve,
        )
    except ImportError:
        # The simulator needs UI value normalization but never opens a fan socket.
        RadxaFan = FanHelper = FanRequestError = None

        class FanUnavailable(RuntimeError):
            pass

        DEFAULT_PCT = 60
        DEFAULT_CURVE = [[58, 70], [64, 85], [70, 100]]

        def clamp_pct(pct: Any, lo: int = 0, hi: int = 100) -> int:
            try:
                value = int(round(float(pct)))
            except (TypeError, ValueError):
                return DEFAULT_PCT
            return lo if value < lo else hi if value > hi else value


        def normalize_curve(curve: Any) -> list[list[int]]:
            rows: list[list[int]] = []
            if isinstance(curve, (list, tuple)):
                for row in curve:
                    try:
                        temp, pct = float(row[0]), clamp_pct(row[1])
                    except (TypeError, ValueError, IndexError):
                        continue
                    if -10 <= temp <= 120:
                        rows.append([int(round(temp)), pct])
            if not rows:
                return [list(row) for row in DEFAULT_CURVE]
            rows.sort(key=lambda row: row[0])
            result: list[list[int]] = []
            for row in rows:
                if result and result[-1][0] == row[0]:
                    result[-1] = row
                else:
                    result.append(row)
            return result
