"""
Focused regressions for the gas-budget workload export mode.

The gas-budget lane exports one block per case: a single logical workload
split into transactions at the fork's transaction gas limit cap, stamped
with the block's total gas budget. Every test here fails if the mode
selection, the per-case budget stamping, the split invariants or the
signing metadata (secret keys) stop being exported faithfully.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from execution_testing.base_types import Address
from execution_testing.benchmark.workload import WorkloadExportSession
from execution_testing.cli.pytest_commands.plugins.filler.pre_alloc import (
    Alloc,
)
from execution_testing.cli.pytest_commands.plugins.shared.pre_alloc import (
    AllocFlags,
)
from execution_testing.forks import Osaka
from execution_testing.specs.base import FillResult
from execution_testing.specs.benchmark import BenchmarkTest
from execution_testing.test_types import EOA, Transaction
from execution_testing.vm import Op

ARITHMETIC_MODULE = Path(
    "tests/benchmark/compute/instruction/test_arithmetic.py"
)
FORK_TX_GAS_CAP = 2**24


class _FakeConfig:
    """Minimal pytest config stand-in exposing export options."""

    def __init__(self, **options: object) -> None:
        self._options: dict[str, object] = {
            "benchmark_workload_export": Path("/tmp/workload.json"),
            "benchmark_workload_families": None,
            "benchmark_workload_seed": 0,
            "benchmark_workload_tx_gas_cap": 15_000_000,
            "benchmark_workload_role": "target",
            "fixed_opcode_count": None,
            "gas_benchmark_value": "100,120",
        }
        self._options.update(options)

    def getoption(self, name: str) -> object:
        return self._options[name]


def _item(
    module_path: Path = ARITHMETIC_MODULE,
    nodeid_suffix: str = "test_x[fork_Osaka-opcode_ADD]",
) -> object:
    return SimpleNamespace(
        path=module_path,
        nodeid=f"{module_path}::{nodeid_suffix}",
        get_closest_marker=lambda _name: None,
        callspec=None,
    )


def _gas_budget_test(
    gas_benchmark_value: int, expected_receipt_status: int | None = 0
) -> BenchmarkTest:
    """
    Build a tx-driven benchmark test as the fill machinery would.

    Gas-budget work exhausts its gas, so the declared receipt oracle
    defaults to failure (status 0).
    """
    pre = Alloc(flags=AllocFlags.MUTABLE, fork=Osaka)
    return BenchmarkTest(
        pre=pre,
        fork=Osaka,
        gas_benchmark_value=gas_benchmark_value,
        target_opcode=Op.ADD,
        expected_receipt_status=expected_receipt_status,
        tx=Transaction(
            to=pre.deploy_contract(code=Op.PUSH0 + Op.POP),
            sender=pre.fund_eoa(),
        ),
    )


def test_fill_receipt_statuses_are_the_receipt_oracle() -> None:
    """The reference tool's receipt statuses decide each expectation."""
    session = WorkloadExportSession.from_config(
        _FakeConfig(), revision="unit-test"
    )
    test = _gas_budget_test(3 * FORK_TX_GAS_CAP, expected_receipt_status=None)
    fill_result = cast(
        FillResult,
        SimpleNamespace(
            benchmark_receipt_statuses=[0, 1, 0], benchmark_opcode_count=None
        ),
    )
    case = session._build_case(
        test=test, item=_item(), reason=None, fill_result=fill_result
    )
    assert case.expected is not None
    assert [r.success for r in case.expected.receipts] == [False, True, False]


def test_undeclared_receipt_status_is_never_assumed() -> None:
    """Without recorded or declared statuses the export refuses the case."""
    session = WorkloadExportSession.from_config(
        _FakeConfig(), revision="unit-test"
    )
    test = _gas_budget_test(FORK_TX_GAS_CAP, expected_receipt_status=None)
    with pytest.raises(ValueError, match="no receipt-status oracle"):
        session._build_case(
            test=test, item=_item(), reason=None, fill_result=None
        )


def test_from_config_selects_gas_budget_mode_from_gas_values() -> None:
    """Gas benchmark values select the gas-budget export mode."""
    session = WorkloadExportSession.from_config(
        _FakeConfig(), revision="unit-test"
    )
    assert session.workload_mode == "gas_budget"


def test_from_config_keeps_fixed_count_mode() -> None:
    """Fixed opcode counts keep the fixed-count export mode."""
    session = WorkloadExportSession.from_config(
        _FakeConfig(fixed_opcode_count=1.0, gas_benchmark_value=None),
        revision="unit-test",
    )
    assert session.workload_mode == "fixed_count"


def test_from_config_rejects_export_without_a_workload_mode() -> None:
    """Export without either benchmark mode is a usage error."""
    with pytest.raises(
        pytest.UsageError,
        match="requires --fixed-opcode-count or --gas-benchmark-values",
    ):
        WorkloadExportSession.from_config(
            _FakeConfig(gas_benchmark_value=None), revision="unit-test"
        )


def test_gas_budget_case_stamps_budget_and_split_invariants() -> None:
    """A budget case records its budget and the fork-cap transaction split."""
    session = WorkloadExportSession.from_config(
        _FakeConfig(), revision="unit-test"
    )
    gas_budget = 2 * FORK_TX_GAS_CAP + 1_000_000
    test = _gas_budget_test(gas_budget)
    case = session._build_case(
        test=test,
        item=_item(),
        reason=None,
        fill_result=None,
    )
    assert case.status == "ready"
    assert case.parameters is not None
    assert case.parameters["workload_mode"] == "gas_budget"
    assert case.parameters["gas_budget"] == gas_budget
    assert case.parameters["tx_count"] == 3
    assert "requested_opcode_count" not in case.parameters
    assert case.transactions is not None and case.expected is not None
    assert [tx.gas_limit for tx in case.transactions] == [
        FORK_TX_GAS_CAP,
        FORK_TX_GAS_CAP,
        gas_budget - 2 * FORK_TX_GAS_CAP,
    ]
    # The exported intent carries no nonces; the split assigns the
    # sender's consecutive nonces in block order.
    source_txs = [tx for block in test.blocks or [] for tx in block.txs]
    assert [int(tx.nonce) for tx in source_txs] == [0, 1, 2]
    assert len({tx.sender for tx in case.transactions}) == 1
    assert len(case.expected.receipts) == 3


def test_gas_budget_case_exports_the_sender_secret_key() -> None:
    """Each transaction carries the key that derives its sender."""
    session = WorkloadExportSession.from_config(
        _FakeConfig(), revision="unit-test"
    )
    case = session._build_case(
        test=_gas_budget_test(FORK_TX_GAS_CAP),
        item=_item(),
        reason=None,
        fill_result=None,
    )
    assert case.transactions is not None
    (tx,) = case.transactions
    assert tx.secret_key.startswith("0x")
    assert len(tx.secret_key) == 2 + 64


def test_gas_driven_case_is_ready_only_in_gas_budget_mode() -> None:
    """A generator-less test is exportable only as gas-budget work."""
    test = _gas_budget_test(FORK_TX_GAS_CAP)
    gas_session = WorkloadExportSession.from_config(
        _FakeConfig(), revision="unit-test"
    )
    gas_case = gas_session._build_case(
        test=test, item=_item(), reason=None, fill_result=None
    )
    assert gas_case.status == "ready"

    fixed_session = WorkloadExportSession.from_config(
        _FakeConfig(fixed_opcode_count=1.0, gas_benchmark_value=None),
        revision="unit-test",
    )
    fixed_case = fixed_session._build_case(
        test=test, item=_item(), reason=None, fill_result=None
    )
    assert fixed_case.status == "unsupported"
    assert "fixed-count" in (fixed_case.reason or "")


def test_keyless_sender_cannot_be_exported() -> None:
    """A sender without a key cannot be re-signed and is rejected."""
    pre = Alloc(flags=AllocFlags.MUTABLE, fork=Osaka)
    test = BenchmarkTest(
        pre=pre,
        fork=Osaka,
        gas_benchmark_value=FORK_TX_GAS_CAP,
        target_opcode=Op.ADD,
        tx=Transaction(
            to=Address(0x100),
            sender=EOA(Address(0x200)),
            nonce=0,
        ),
    )
    session = WorkloadExportSession.from_config(
        _FakeConfig(), revision="unit-test"
    )
    with pytest.raises(ValueError, match="neither a secret key"):
        session._build_case(
            test=test, item=_item(), reason=None, fill_result=None
        )


def test_case_id_ignores_parallel_fill_grouping() -> None:
    """A parallel fill's xdist group tag never leaks into the case ID."""
    session = WorkloadExportSession.from_config(
        _FakeConfig(), revision="unit-test"
    )
    grouped = _item(
        nodeid_suffix="test_x[fork_Osaka-opcode_ADD]@t8n-cache-1a2b"
    )
    case = session._build_case(
        test=_gas_budget_test(FORK_TX_GAS_CAP),
        item=grouped,
        reason=None,
        fill_result=None,
    )
    assert case.id == f"{ARITHMETIC_MODULE}::test_x[fork_Osaka-opcode_ADD]"
