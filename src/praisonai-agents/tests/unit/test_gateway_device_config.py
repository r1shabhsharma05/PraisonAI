"""``gateway.auth.device_identity`` and ``gateway.auth.devices`` in the core config."""

import pytest
from praisonaiagents.gateway import GatewayConfig
from praisonaiagents.gateway.config import MultiChannelGatewayConfig

DEVICE = "ab" * 32


def test_default_is_off_and_adds_nothing():
    config = GatewayConfig.from_dict({})
    assert (config.device_identity, config.devices) == ("off", [])
    assert "auth" not in config.to_dict()


def test_required_with_devices_round_trips():
    data = {"auth": {"device_identity": "required", "devices": [f" {DEVICE.upper()} "]}}
    config = GatewayConfig.from_dict(data)
    assert (config.device_identity, config.devices) == ("required", [DEVICE])
    again = GatewayConfig.from_dict(config.to_dict())
    assert (again.device_identity, again.devices) == ("required", [DEVICE])


@pytest.mark.parametrize("value", ["off", False, None])
def test_off_spellings(value):
    assert GatewayConfig.from_dict({"auth": {"device_identity": value}}).device_identity == "off"


@pytest.mark.parametrize("auth", [
    {"device_identity": "optional", "devices": [DEVICE]},
    {"device_identity": "Required", "devices": [DEVICE]},
    {"device_identity": True, "devices": [DEVICE]},
    {"device_identity": ""},
    {"device_identity": "required"},
    {"device_identity": "required", "devices": []},
    {"device_identity": "required", "devices": None},
    {"devices": DEVICE},
    {"devices": [1]},
    {"devices": [" "]},
])
def test_invalid_values_are_refused(auth):
    with pytest.raises(ValueError):
        GatewayConfig.from_dict({"auth": auth})


def test_constructor_is_checked_too():
    with pytest.raises(ValueError):
        GatewayConfig(device_identity="required")
    with pytest.raises(ValueError):
        GatewayConfig(device_identity="maybe")


def test_strict_mode_knows_the_keys():
    config = MultiChannelGatewayConfig.from_dict(
        {"gateway": {"auth": {"device_identity": "required", "devices": [DEVICE]}}},
        strict=True,
    )
    assert config.gateway.devices == [DEVICE]
