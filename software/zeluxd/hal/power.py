"""Read the system battery gauge and validate motor-bus battery telemetry."""
from pathlib import Path
import time


# robotd updates slow sensors once per second and accepts samples up to two seconds old.
MAX_SAMPLE_AGE_S = 2.0


def fuel_gauge(root: Path):
    voltage_only = None
    for device in sorted(root.glob("*")):
        try:
            if (device / "type").read_text().strip() != "Battery":
                continue
            if (device / "scope").exists() and (device / "scope").read_text().strip() == "Device":
                continue
            if (device / "present").exists() and (device / "present").read_text().strip() != "1":
                continue
        except (OSError, ValueError):
            continue
        try:
            percent = int((device / "capacity").read_text().strip())
            if not 0 <= percent <= 100:
                percent = None
        except (OSError, ValueError):
            percent = None
        try:
            microvolts = int((device / "voltage_now").read_text().strip())
            volts = microvolts / 1_000_000 if 0 < microvolts <= 2**31 - 1 else None
        except (OSError, ValueError):
            volts = None
        reading = {"pct": percent, "v": volts, "source": "fuel_gauge"}
        if percent is not None:
            return reading
        if voltage_only is None and volts is not None:
            voltage_only = reading
    return voltage_only


def _bus_voltage(value):
    return type(value) in (int, float) and 0 < value <= 16.8


def _estimate(percent, volts):
    return {"pct": round(percent, 1), "v": round(volts, 2), "source": "servo_volt",
            "note": "舵机母线电压估算"}


def robotd_battery(health, requested_at):
    """The daemon owns the filtered voltage and the usable 2S pack percentage."""
    battery = health.get("battery")
    execution = health.get("execution")
    control = health.get("control_loop")
    if not all(isinstance(part, dict) for part in (battery, execution, control)):
        return None
    percent, volts = battery.get("percent"), battery.get("volts")
    if (type(percent) not in (float, int) or not 0 <= percent <= 100
            or not _bus_voltage(volts) or not _bus_voltage(execution.get("battery_raw_v"))):
        return None
    sample_ms, tick_ms = execution.get("battery_age_ms"), control.get("last_tick_age_ms")
    if (type(control.get("ticks")) is not int or control["ticks"] <= 0
            or type(sample_ms) is not int or sample_ms < 0 or type(tick_ms) is not int or tick_ms < 0
            or sample_ms + tick_ms > MAX_SAMPLE_AGE_S * 1000):
        return None
    # execution is published at a tick; health measures the time since that tick at RPC time.
    expires = requested_at + MAX_SAMPLE_AGE_S - (sample_ms + tick_ms) / 1000
    return _estimate(percent, volts), expires


def maintenance_battery(snapshot):
    # The driver keeps its last items when it releases the bus. Only the active
    # physical maintenance session timestamps new register readings.
    if (not isinstance(snapshot, dict) or snapshot.get("source") != "robotd" or snapshot.get("bus") != "taken"
            or type(snapshot.get("online")) is not int or snapshot["online"] <= 0):
        return None
    stamp = snapshot.get("ts")
    now = time.time()
    if type(stamp) not in (int, float) or not now - MAX_SAMPLE_AGE_S <= stamp <= now:
        return None
    items = snapshot.get("items")
    if not isinstance(items, list):
        return None
    volts = [row["volt"] for row in items if isinstance(row, dict)
             and row.get("online", True) is True and _bus_voltage(row.get("volt"))]
    if not volts:
        return None
    mean = sum(volts) / len(volts)
    # Registers carry volts only. Match duck_control::model::battery_percent
    # (2S operating range of 6.6 to 8.2 V) when health lacks a current estimate.
    percent = min(100, max(0, (mean - 6.6) / (8.2 - 6.6) * 100))
    return _estimate(percent, mean), time.monotonic() + MAX_SAMPLE_AGE_S - (now - stamp)
