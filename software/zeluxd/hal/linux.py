"""Shared Linux runtime: reuse device/IPC adapters, not a copy per board."""
from .radxa import RadxaHal


class LinuxHal(RadxaHal):
    backend = "linux"

    def _construct(self, kind: str, *, force_default: bool = False):
        if kind == "fan" and not getattr(self.ctx.config, "pwm_setup_profile", None):
            self.driver_report[kind] = {
                "requested": self._selection.get(kind), "loaded": None,
                "available": False, "fallback": False,
                "error": "Selected board has no supported PWM backend",
            }
            return None
        if kind in ("tof", "imu") and self.ctx.config.i2c_bus < 0:
            self.driver_report[kind] = {
                "requested": self._selection.get(kind), "loaded": None,
                "available": False, "fallback": False,
                "error": "Board I2C bus is not configured; no automatic probe",
            }
            return None
        return super()._construct(kind, force_default=force_default)

    def snapshot_fan(self) -> dict:
        if self.fan is None and not getattr(self.ctx.config, "pwm_setup_profile", None):
            return {"available": False, "items": [],
                    "reason": "Selected board has no supported PWM backend",
                    "pwm_readiness": {"state": "unsupported_board", "mapped_pins": []}}
        return super().snapshot_fan()
