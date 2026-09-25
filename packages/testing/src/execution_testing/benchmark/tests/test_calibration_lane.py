"""Focused regressions for the target/calibration workload export lanes.

A plausible wrong-lane leak is a calibration driver exported as a pricing
target (or a dedicated memory/storage/account benchmark entering either lane
as a target): every test here fails if the lane boundary stops being
enforced at option parsing, family classification or case-resolution time.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from execution_testing.benchmark.workload import (
    CALIBRATION_COMPUTE_FAMILIES,
    CALIBRATION_FAMILY,
    OSAKA_COMPUTE_FAMILIES,
    WorkloadExportSession,
    _source_parameter_value,
    classify_family,
)
from execution_testing.specs.benchmark import OpcodeTarget
from execution_testing.vm import Op

CALIBRATION_MODULE = Path("tests/benchmark/compute/calibration/test_glue.py")
MEMORY_MODULE = Path("tests/benchmark/compute/instruction/test_memory.py")


class _FakeConfig:
    """Minimal pytest config stand-in exposing export options."""

    def __init__(self, **options: object) -> None:
        self._options = {
            "benchmark_workload_export": Path("/tmp/workload.json"),
            "benchmark_workload_families": None,
            "benchmark_workload_seed": 0,
            "benchmark_workload_tx_gas_cap": 15_000_000,
            "benchmark_workload_role": "target",
            "fixed_opcode_count": 0.25,
            "gas_benchmark_value": None,
        }
        self._options.update(options)

    def getoption(self, name: str) -> object:
        return self._options[name]


def _session(role: str, families: object = None) -> WorkloadExportSession:
    return WorkloadExportSession.from_config(
        _FakeConfig(
            **{
                "benchmark_workload_role": role,
                "benchmark_workload_families": families,
            }
        ),
        revision="unit-test",
    )


def test_arbitrary_calibration_directory_is_not_the_calibration_lane() -> None:
    """Only the exact dedicated module suffix admits the calibration lane."""
    assert classify_family(
        Path("tests/benchmark/compute/calibration/test_other.py")
    ) == ("other", None)
    assert classify_family(
        Path("src/tests/benchmark/compute/instruction/calibration/test_x.py")
    ) == ("other", None)


def _item(
    module_path: Path, nodeid_suffix: str = "test_x[fork_Osaka]"
) -> object:
    return SimpleNamespace(
        path=module_path,
        nodeid=f"{module_path}::{nodeid_suffix}",
        get_closest_marker=lambda name: None,
        callspec=None,
    )


def test_calibration_module_classifies_to_calibration_family() -> None:
    """The calibration directory maps to the calibration-only family."""
    assert classify_family(CALIBRATION_MODULE) == (CALIBRATION_FAMILY, None)


def test_dedicated_memory_module_stays_a_non_target_family() -> None:
    """Dedicated memory benchmarks must not become target-admissible."""
    assert classify_family(MEMORY_MODULE) == ("memory", None)
    assert "memory" not in OSAKA_COMPUTE_FAMILIES
    assert "memory" not in CALIBRATION_COMPUTE_FAMILIES


def test_target_role_defaults_to_target_families_without_calibration() -> None:
    session = _session("target")
    assert session.campaign_role == "target"
    assert session.families == OSAKA_COMPUTE_FAMILIES
    assert CALIBRATION_FAMILY not in session.families


def test_calibration_role_defaults_to_calibration_family_only() -> None:
    session = _session("calibration")
    assert session.campaign_role == "calibration"
    assert session.families == CALIBRATION_COMPUTE_FAMILIES


def test_calibration_family_token_is_rejected_in_target_role() -> None:
    with pytest.raises(pytest.UsageError, match="target workload role"):
        _session("target", families=CALIBRATION_FAMILY)


def test_target_families_are_rejected_in_calibration_role() -> None:
    with pytest.raises(pytest.UsageError, match="calibration workload role"):
        _session("calibration", families="arithmetic,stack")


def test_calibration_family_cannot_resolve_ready_in_target_role() -> None:
    session = _session("target")
    status, reason = session._resolve_status(
        family=CALIBRATION_FAMILY,
        precompile_reason=None,
        precompile_address=None,
        reason=None,
        test=None,
    )
    assert status == "unsupported"
    assert "target workload role" in reason


def test_target_family_cannot_resolve_ready_in_calibration_role() -> None:
    session = _session("calibration")
    status, reason = session._resolve_status(
        family="memory",
        precompile_reason=None,
        precompile_address=None,
        reason=None,
        test=None,
    )
    assert status == "unsupported"
    assert "calibration workload role" in reason


def test_calibration_case_stamps_campaign_role_parameter() -> None:
    session = _session("calibration")
    session.capture_unsupported(
        item=_item(CALIBRATION_MODULE), reason="lane probe"
    )
    (case,) = session._cases.values()
    assert case.family == CALIBRATION_FAMILY
    assert case.parameters["campaign_role"] == "calibration"
    assert case.status == "unsupported"


def test_target_case_stamps_campaign_role_parameter() -> None:
    session = _session("target")
    session.capture_unsupported(
        item=_item(MEMORY_MODULE), reason="lane probe"
    )
    (case,) = session._cases.values()
    assert case.family == "memory"
    assert case.parameters["campaign_role"] == "target"


def test_source_parameters_of_calibration_item_exclude_framework() -> None:
    """A calibration item's explicit params serialize; framework ones don't."""
    from execution_testing.benchmark.workload import _source_parameters

    item = SimpleNamespace(
        callspec=SimpleNamespace(
            params={
                "opcode": Op.MLOAD,
                "fork": "Osaka",
                "fixed_opcode_count": 1,
            }
        )
    )
    assert _source_parameters(item) == {"opcode": "MLOAD"}


def _probe_callable() -> None:
    """Module-level callable used by the serialization regression."""


class _ProbeClass:
    """Module-level class used by the serialization regression."""


def test_callable_parameters_serialize_to_stable_identity() -> None:
    assert _source_parameter_value(_probe_callable) == (
        f"{_probe_callable.__module__}.{_probe_callable.__qualname__}"
    )
    assert _source_parameter_value(_ProbeClass) == (
        f"{_ProbeClass.__module__}.{_ProbeClass.__qualname__}"
    )
    serialized = _source_parameter_value(_probe_callable)
    assert "0x" not in serialized
    assert " at " not in serialized


def test_opcode_and_byte_parameters_keep_actual_values() -> None:
    assert _source_parameter_value(Op.MLOAD) == "MLOAD"
    assert _source_parameter_value(Op.CALLDATACOPY) == "CALLDATACOPY"
    assert _source_parameter_value(b"\xde\xad") == "0xdead"
    assert _source_parameter_value(7) == 7
    assert _source_parameter_value(None) is None
    assert _source_parameter_value([Op.GAS, 1]) == ["GAS", 1]
    assert (
        _source_parameter_value(
            OpcodeTarget(name="PUSH1 truncated", opcode=Op.PUSH1)
        )
        == "PUSH1 truncated"
    )
