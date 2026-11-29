"""Physical leg-bank assignment. Calibration and directions stay keyed by physical ID."""


def mirror_leg_id(sid: int, mirrored: bool) -> int:
    if mirrored and 10 <= sid <= 14:
        return sid + 10
    if mirrored and 20 <= sid <= 24:
        return sid - 10
    return sid
