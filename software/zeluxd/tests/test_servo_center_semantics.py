"""Check both shipped implementations against STS encoder/offset semantics."""
import importlib

import pytest


@pytest.mark.parametrize("module_name", [
    "zeluxd.hal.radxa_servo", "zelux_drivers.radxa.servo",
])
def test_center_preserves_encoder_and_centers_feedback(module_name):
    driver = importlib.import_module(module_name)
    for old in [-2047, -125, 0, 125, 2047]:
        for position in range(4096):
            physical_encoder = (position + old) % 4096
            if physical_encoder == 0:
                with pytest.raises(ValueError):
                    driver.center_offset(old, position)
                continue
            new = driver.center_offset(old, position)
            assert -2047 <= new <= 2047
            assert (physical_encoder - new) % 4096 == 2048
            encoded = driver.encode_signed_magnitude(new)
            raw = int.from_bytes(encoded, "little")
            assert raw & ~0x87ff == 0
            assert driver.decode_signed_magnitude(raw) == new
            # Restoring the saved offset must recover the original feedback.
            assert (physical_encoder - old) % 4096 == position


@pytest.mark.parametrize("module_name", [
    "zeluxd.hal.radxa_servo", "zelux_drivers.radxa.servo",
])
def test_hd1910_bit15_sign_and_24_field_regression(module_name):
    driver = importlib.import_module(module_name)
    assert driver.encode_speed(-125) == bytes([125, 128])
    assert driver.encode_signed_magnitude(-125) == bytes([125, 128])
    assert driver.decode_signed_magnitude(0x8063) == -99
    corrected = driver.center_offset(46, 1956)
    assert corrected == -46
    assert driver.encode_signed_magnitude(corrected) == bytes([46, 128])
    assert (1956 + 46 - corrected) % 4096 == 2048
    assert (1956 + 46 - 0x082e) % 4096 == 4004
    with pytest.raises(ValueError):
        driver.decode_signed_magnitude(0x087d)
