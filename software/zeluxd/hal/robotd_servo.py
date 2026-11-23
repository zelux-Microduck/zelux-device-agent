"""Compatibility import; the selected independent driver owns the implementation.

No alternate servoDebug protocol or direct serial adapter is installed here.
"""
from .radxa_servo import RadxaServo as RobotdServo
