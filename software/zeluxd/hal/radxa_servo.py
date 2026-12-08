"""Compatibility name for the independently installed servo driver."""
import sys

from zelux_drivers.radxa import servo

sys.modules[__name__] = servo
