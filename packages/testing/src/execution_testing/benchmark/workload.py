"""
Canonical compute workload export for benchmark campaigns.

The exporter captures benchmark tests that have already been materialized
and filled by the regular fill machinery (deployed contracts, pre-state,
transaction intent) and writes them to the versioned workload JSON shared
with the campaign controller and the native execution worker. Expectations
are expressed as receipt success, receipt logs and storage slots - never as
Ethereum state roots or header hashes, which do not transfer to other
chains.

Only cases whose workload shape can be re-executed natively are marked
"ready"; everything else that was selected remains in the file as
"unsupported" with an explicit reason, so coverage decisions stay visible.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest
from pydantic import BaseModel, ConfigDict, Field

from execution_testing.base_types import Address
from execution_testing.fixtures import strip_fixture_format_from_node
from execution_testing.specs.base import FillResult
from execution_testing.specs.benchmark import (
    BenchmarkTest,
    OpcodeTarget,
)
from execution_testing.vm import Bytecode, Op

WORKLOAD_SCHEMA_VERSION = 2
"""Schema version of the exported workload file."""

CANONICAL_FORK = "Osaka"
"""The only fork this exporter supports; the campaign is Osaka-scoped."""

OSAKA_COMPUTE_FAMILIES = frozenset(
    {
        "arithmetic",
        "bitwise",
        "comparison",
        "stack",
        "control_flow",
        "keccak",
        "precompile",
    }
)
"""
Families eligible for the Osaka compute corpus. Dedicated memory, storage,
account-access, system, log, scenario and block-access-list benchmarks stay in
the export as unsupported entries with a reason instead of being silently
dropped.
"""

CALIBRATION_FAMILY = "calibration"
"""Family of the calibration-only export lane: straight-line supporting-opcode
driver fixtures used by the glue estimator, never pricing targets."""

CALIBRATION_COMPUTE_FAMILIES = frozenset({CALIBRATION_FAMILY})
"""
Families eligible for the calibration-only lane. The lane is deliberately
tightly scoped: only the dedicated module
``tests/benchmark/compute/calibration/test_glue.py`` classifies to the
calibration family, and it can never be admitted to a target-role export.
"""

CAMPAIGN_ROLES = frozenset({"target", "calibration"})
"""Export lanes stamped on every case as ``parameters.campaign_role``."""

WORKLOAD_MODES = frozenset({"fixed_count", "gas_budget"})
"""
Export work modes. ``fixed_count`` exports one fixed-work transaction per
case (``--fixed-opcode-count``); ``gas_budget`` exports one block per case
whose single-logical workload is split into per-transaction gas slices at
the fork's transaction gas limit cap (``--gas-benchmark-values``).
"""

_CALIBRATION_MODULE_PARTS = (
    "tests",
    "benchmark",
    "compute",
    "calibration",
    "test_glue.py",
)
"""The one dedicated calibration module path (suffix-compare, lower-cased
path components) admitted to the calibration lane."""

_INSTRUCTION_FAMILIES = {
    "test_arithmetic.py": "arithmetic",
    "test_bitwise.py": "bitwise",
    "test_comparison.py": "comparison",
    "test_stack.py": "stack",
    "test_control_flow.py": "control_flow",
    "test_keccak.py": "keccak",
    "test_memory.py": "memory",
    "test_storage.py": "storage",
    "test_log.py": "log",
    "test_system.py": "system",
    "test_tx_context.py": "tx_context",
    "test_account_query.py": "account_query",
    "test_block_context.py": "block_context",
    "test_call_context.py": "call_context",
}

_PRECOMPILE_MODULE_ADDRESSES = {
    "test_ecrecover.py": 0x01,
    "test_sha256.py": 0x02,
    "test_ripemd160.py": 0x03,
    "test_identity.py": 0x04,
    "test_modexp.py": 0x05,
    "test_blake2f.py": 0x09,
    "test_point_evaluation.py": 0x0A,
    "test_p256verify.py": 0x100,
}

"""
Modules that target a single Osaka precompile address. The alt_bn128 and
bls12_381 modules exercise several addresses per module, so their cases carry
no single module-level address.
"""

_PRECOMPILE_TARGET_ADDRESSES = {
    "ECRECOVER": 0x01,
    "SHA2-256": 0x02,
    "RIPEMD-160": 0x03,
    "IDENTITY": 0x04,
    "MODEXP": 0x05,
    "BN128_ADD": 0x06,
    "BN128_MUL": 0x07,
    "BN128_PAIRING": 0x08,
    "BLAKE2F": 0x09,
    "POINT_EVALUATION": 0x0A,
    "BLS12_G1ADD": 0x0B,
    "BLS12_G1MSM": 0x0C,
    "BLS12_G2ADD": 0x0D,
    "BLS12_G2MSM": 0x0E,
    "BLS12_PAIRING": 0x0F,
    "BLS12_MAP_FP_TO_G1": 0x10,
    "BLS12_MAP_FP2_TO_G2": 0x11,
    "P256VERIFY": 0x100,
}
"""Semantic precompile targets whose address is fixed by the EEST helper."""


_EVM_WORD_MODULUS = 2**256


def _int_to_hex(value: int) -> str:
    """Return the canonical 0x-prefixed hex form of a non-negative integer."""
    if value < 0:
        raise ValueError(f"cannot serialize negative value {value} as hex")
    return f"0x{value:x}"


def _bytes_to_hex(value: bytes | bytearray | Address | None) -> str:
    """Return the canonical 0x-prefixed hex form of byte data."""
    if value is None:
        return "0x"
    return "0x" + bytes(value).hex()


def _int_to_word(value: int) -> str:
    """Return an EVM word as a 32-byte hex byte string."""
    if not 0 <= value < _EVM_WORD_MODULUS:
        raise ValueError(f"value {value} does not fit in an EVM word")
    return "0x" + value.to_bytes(32, "big").hex()


def _source_parameter_value(value: Any) -> Any:
    """Serialize a selected pytest parameter without losing byte values.

    Values keep their actual content: byte payloads become hex, opcode
    members keep their mnemonic, and callables (functions, classes, opcode
    factories) serialize to their stable ``module.qualname`` identity instead
    of a process-address ``repr`` that would change the workload identity on
    every export run.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray, Address)):
        return _bytes_to_hex(value)
    if isinstance(value, OpcodeTarget):
        return value.name
    if isinstance(value, Bytecode):
        # Op members are Bytecode instances; their str() is the mnemonic.
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_source_parameter_value(entry) for entry in value]
    if isinstance(value, dict):
        return {
            str(key): _source_parameter_value(entry)
            for key, entry in value.items()
        }
    module = getattr(value, "__module__", None)
    qualname = getattr(value, "__qualname__", None)
    if (
        callable(value)
        and isinstance(module, str)
        and isinstance(qualname, str)
    ):
        return f"{module}.{qualname}"
    return str(value)


def _source_parameters(item: Any) -> Dict[str, Any]:
    """Return the explicit test parameters that selected an EEST case."""
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return {}
    framework_parameters = {
        "benchmark_test",
        "fixture_format",
        "fixed_opcode_count",
        "fork",
        "gas_benchmark_value",
    }
    return {
        name: _source_parameter_value(value)
        for name, value in callspec.params.items()
        if name not in framework_parameters
    }


def _precompile_address_from_item(
    item: Any, module_path: Path, target_operation: str
) -> str | None:
    """Return the uniquely selected Osaka precompile address, if available."""
    callspec = getattr(item, "callspec", None)
    if callspec is not None:
        address = callspec.params.get("precompile_address")
        if address is not None:
            address_bytes = bytes(address)
            if len(address_bytes) == 20:
                return _bytes_to_hex(address).lower()
    address = _PRECOMPILE_MODULE_ADDRESSES.get(
        module_path.name, _PRECOMPILE_TARGET_ADDRESSES.get(target_operation)
    )
    return f"0x{address:040x}" if address is not None else None


class WorkloadGenerator(BaseModel):
    """Provenance of the generator that produced the workload file."""

    model_config = ConfigDict(extra="forbid")

    revision: str
    seed: int


class WorkloadTransaction(BaseModel):
    """
    Signing-capable transaction intent.

    The worker re-signs each transaction for its own chain identity from
    `secret_key` (an EEST test key, never a real secret); the exported
    fields are exactly the intent the fill executed.
    """

    model_config = ConfigDict(extra="forbid")

    sender: str
    secret_key: str
    to: str
    data: str
    value: str
    gas_limit: int


class WorkloadPreAccount(BaseModel):
    """Pre-state account in EEST-style hex form."""

    model_config = ConfigDict(extra="forbid")

    balance: str
    nonce: str
    code: str
    storage: Dict[str, str] = Field(default_factory=dict)


class WorkloadExpectedLog(BaseModel):
    """Expected receipt log entry."""

    model_config = ConfigDict(extra="forbid")

    address: str
    topics: List[str]
    data: str


class WorkloadExpectedReceipt(BaseModel):
    """Expected receipt outcome of one transaction."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    logs: List[WorkloadExpectedLog] = Field(default_factory=list)


class WorkloadExpected(BaseModel):
    """
    Chain-agnostic expected outcomes of the workload.

    Receipts carry per-transaction success and witness logs; storage maps
    addresses to expected slots. No Ethereum roots or headers appear here.
    """

    model_config = ConfigDict(extra="forbid")

    receipts: List[WorkloadExpectedReceipt]
    storage: Dict[str, Dict[str, str]] = Field(default_factory=dict)


class WorkloadCase(BaseModel):
    """One selectable benchmark workload case."""

    model_config = ConfigDict(extra="forbid")

    id: str
    status: str
    family: str | None = None
    target_operation: str | None = None
    parameters: Dict[str, Any] | None = None
    reason: str | None = None
    pre: Dict[str, WorkloadPreAccount] | None = None
    transactions: List[WorkloadTransaction] | None = None
    expected: WorkloadExpected | None = None


class WorkloadFile(BaseModel):
    """Root object of the exported workload JSON file."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = WORKLOAD_SCHEMA_VERSION
    fork: str = CANONICAL_FORK
    generator: WorkloadGenerator
    cases: List[WorkloadCase]


def canonical_target_operation(
    target: Op | OpcodeTarget | None,
) -> str:
    """
    Return the canonical semantic name of a benchmark target.

    Opcode targets map to their display name (precompile calls count by
    precompile, not by the CALL opcode used to reach it) and SHA3 is
    reported as KECCAK256, the name used by the shared workload contract.
    """
    if target is None:
        return ""
    if isinstance(target, OpcodeTarget):
        name = target.name
        if name.endswith(" truncated"):
            opcode_name = name.removesuffix(" truncated")
            if opcode_name.startswith("PUSH") and opcode_name[4:].isdigit():
                return opcode_name
        return name
    if target == Op.SHA3:
        return "KECCAK256"
    return str(target)


def classify_family(module_path: Path | str) -> tuple[str, str | None]:
    """
    Classify a benchmark test module into a workload family.

    Returns the family and, for precompile modules only, a blocking reason.
    Only the exact dedicated module path suffix
    ``tests/benchmark/compute/calibration/test_glue.py`` classifies to the
    calibration-only family; a directory merely named ``calibration``
    elsewhere does not.
    """
    path = Path(module_path)
    parts = {part.lower() for part in path.parts}
    name = path.name

    module_parts = tuple(
        part.lower() for part in path.parts[-len(_CALIBRATION_MODULE_PARTS) :]
    )
    if module_parts == _CALIBRATION_MODULE_PARTS:
        return CALIBRATION_FAMILY, None
    if "precompile" in parts:
        return "precompile", None
    if "scenario" in parts:
        return "scenario", None
    if "eip7928_block_level_access_lists" in parts:
        return "block_access_list", None
    return _INSTRUCTION_FAMILIES.get(name, "other"), None


def _serialize_pre(alloc: Any) -> Dict[str, WorkloadPreAccount]:
    """Serialize a materialized allocation into hex-valued accounts."""
    serialized: Dict[str, WorkloadPreAccount] = {}
    for address, account in alloc.root.items():
        if account is None:
            continue
        serialized[_bytes_to_hex(address)] = WorkloadPreAccount(
            balance=_int_to_hex(int(account.balance)),
            nonce=_int_to_hex(int(account.nonce)),
            code=_bytes_to_hex(account.code),
            storage={
                _int_to_word(int(slot)): _int_to_word(int(value))
                for slot, value in account.storage.root.items()
            },
        )
    return serialized


def _serialize_transactions(test: BenchmarkTest) -> List[WorkloadTransaction]:
    """Serialize the materialized blocks of a benchmark test."""
    transactions: List[WorkloadTransaction] = []
    for block in test.blocks or []:
        for tx in block.txs:
            if tx.sender is None:
                raise ValueError(
                    f"transaction to {tx.to} in {test} has no materialized "
                    "sender"
                )
            secret_key = tx.secret_key
            if secret_key is None:
                secret_key = tx.sender.key
            if secret_key is None:
                raise ValueError(
                    f"transaction to {tx.to} in {test} has neither a secret "
                    "key nor a key-bearing sender; cannot export signing "
                    "metadata"
                )
            transactions.append(
                WorkloadTransaction(
                    sender=_bytes_to_hex(tx.sender),
                    secret_key=_bytes_to_hex(secret_key),
                    to=_bytes_to_hex(tx.to),
                    data=_bytes_to_hex(tx.data),
                    value=_int_to_hex(int(tx.value)),
                    gas_limit=int(tx.gas_limit),
                )
            )
    return transactions


def _case_id(item: Any) -> str:
    """
    Return the format-free, worker-independent identity of a filled item.

    Parallel fills tag node IDs with an ``@t8n-cache-*`` xdist group; the
    case identity must not depend on whether or how the fill was spread.
    """
    case_id = strip_fixture_format_from_node(item)
    base, _, suffix = case_id.rpartition("@")
    return base if base and suffix.startswith("t8n-cache-") else case_id


def _expected_successes(
    test: BenchmarkTest, fill_result: FillResult | None, tx_count: int
) -> List[bool]:
    """
    Return the independent receipt-status oracle for each transaction.

    The reference transition tool's receipts are authoritative: gas-budget
    workloads run until their gas is exhausted, so their transactions end
    in an exceptional halt rather than success. A declared
    ``expected_receipt_status`` is the fallback when the fill recorded no
    per-transaction statuses; an undeclared status is never assumed.
    """
    statuses = (
        None if fill_result is None else fill_result.benchmark_receipt_statuses
    )
    if (
        statuses is not None
        and len(statuses) == tx_count
        and all(status is not None for status in statuses)
    ):
        return [status != 0 for status in statuses]
    if test.expected_receipt_status is not None:
        return [test.expected_receipt_status != 0] * tx_count
    raise ValueError(
        f"{test}: no receipt-status oracle for {tx_count} transactions; "
        "the fill recorded no statuses and the test declares none"
    )


class WorkloadExportSession:
    """
    Collects workload cases during a fill session and writes the file.

    One session lives on the pytest config of every process. Captured cases
    are flushed to a per-process partial JSONL file at session end; the
    controller process merges all partials into the deterministic final
    workload JSON. Cases are keyed by their EEST fixture identity with the
    fixture-format suffix removed, so the multiple formats a test fills
    contribute a single case.
    """

    def __init__(
        self,
        *,
        output_path: Path,
        families: Sequence[str],
        seed: int,
        revision: str,
        tx_gas_cap: int,
        workload_mode: str,
        campaign_role: str = "target",
    ) -> None:
        """Create a session for one fill process."""
        if campaign_role not in CAMPAIGN_ROLES:
            raise ValueError(
                f"unknown campaign role {campaign_role!r}; "
                f"valid roles: {sorted(CAMPAIGN_ROLES)}"
            )
        if workload_mode not in WORKLOAD_MODES:
            raise ValueError(
                f"unknown workload mode {workload_mode!r}; "
                f"valid modes: {sorted(WORKLOAD_MODES)}"
            )
        self.output_path = output_path
        self.families = frozenset(families)
        self.seed = seed
        self.revision = revision
        self.tx_gas_cap = tx_gas_cap
        self.workload_mode = workload_mode
        self.campaign_role = campaign_role
        self._cases: Dict[str, WorkloadCase] = {}

    @classmethod
    def from_config(
        cls, config: Any, *, revision: str
    ) -> "WorkloadExportSession":
        """Build a session from the fill command line configuration."""
        campaign_role = config.getoption("benchmark_workload_role")
        eligible = (
            CALIBRATION_COMPUTE_FAMILIES
            if campaign_role == "calibration"
            else OSAKA_COMPUTE_FAMILIES
        )
        families_option = config.getoption("benchmark_workload_families")
        if families_option:
            families = [
                family.strip()
                for family in families_option.split(",")
                if family.strip()
            ]
            unknown = set(families) - eligible
            if unknown:
                raise pytest.UsageError(
                    f"families {sorted(unknown)} are not eligible for the "
                    f"{campaign_role} workload role; valid families: "
                    f"{sorted(eligible)}"
                )
        else:
            families = sorted(eligible)

        seed = int(config.getoption("benchmark_workload_seed"))
        if seed < 0:
            raise pytest.UsageError(
                "--benchmark-workload-seed must be non-negative"
            )
        if config.getoption("fixed_opcode_count") is not None:
            workload_mode = "fixed_count"
        elif config.getoption("gas_benchmark_value") is not None:
            workload_mode = "gas_budget"
        else:
            raise pytest.UsageError(
                "--benchmark-workload-export requires --fixed-opcode-count "
                "or --gas-benchmark-values; unconstrained gas-exhaustion "
                "workloads have neither fixed work nor a fixed transaction "
                "count"
            )
        return cls(
            output_path=Path(config.getoption("benchmark_workload_export")),
            families=families,
            seed=seed,
            revision=revision,
            tx_gas_cap=int(config.getoption("benchmark_workload_tx_gas_cap")),
            workload_mode=workload_mode,
            campaign_role=campaign_role,
        )

    def capture_filled_test(
        self,
        *,
        test: BenchmarkTest,
        item: Any,
        fill_result: FillResult,
    ) -> None:
        """Convert one successfully filled benchmark test into a case."""
        case = self._build_case(
            test=test,
            item=item,
            reason=None,
            fill_result=fill_result,
        )
        self._add_case(case)

    def capture_skipped(self, *, item: Any, reason: str) -> None:
        """Record a collected benchmark test that pytest skipped."""
        self.capture_unsupported(
            item=item, reason=f"skipped during fill: {reason}"
        )

    def capture_failed(self, *, item: Any, reason: str) -> None:
        """Record a benchmark test whose fill setup or call failed."""
        self.capture_unsupported(
            item=item, reason=f"failed during fill: {reason}"
        )

    def capture_unsupported(self, *, item: Any, reason: str) -> None:
        """Record a selected case whose materialization is unavailable."""
        case = self._build_case(
            test=None,
            item=item,
            reason=reason,
            fill_result=None,
        )
        self._add_case(case)

    def _build_case(
        self,
        *,
        test: BenchmarkTest | None,
        item: Any,
        reason: str | None,
        fill_result: FillResult | None,
    ) -> WorkloadCase:
        """Build a workload case from a filled test or a skip record."""
        case_id = _case_id(item)
        module_path = Path(str(item.path))
        family, precompile_reason = classify_family(module_path)

        parameters: Dict[str, Any] = {
            "workload_mode": self.workload_mode,
            "campaign_role": self.campaign_role,
            "source_parameters": _source_parameters(item),
        }

        target = ""
        transactions: List[WorkloadTransaction] | None = None
        pre_state: Dict[str, WorkloadPreAccount] | None = None
        expected: WorkloadExpected | None = None
        precompile_address: str | None = None
        if test is not None:
            target = canonical_target_operation(test.target_opcode)
            if (
                isinstance(test.target_opcode, OpcodeTarget)
                and test.target_opcode.name != target
            ):
                parameters["target_variant"] = test.target_opcode.name

            if test.fixed_opcode_count is not None:
                requested_opcode_count = int(
                    round(test.fixed_opcode_count * 1000)
                )
                parameters["requested_opcode_count"] = requested_opcode_count
                parameters["overhead_baseline"] = requested_opcode_count == 0
                if requested_opcode_count == 0:
                    parameters["control"] = "zero_work"

            transactions = _serialize_transactions(test)
            parameters["tx_count"] = len(transactions)

            if self.workload_mode == "gas_budget":
                parameters["gas_budget"] = int(test.gas_benchmark_value)

            pre_state = _serialize_pre(test.pre)

            if family == "precompile":
                precompile_address = _precompile_address_from_item(
                    item, module_path, target
                )
                if precompile_address is not None:
                    parameters["precompile_address"] = precompile_address
                    parameters["target_count_key"] = (
                        f"PRECOMPILE_{precompile_address}"
                    )

            if fill_result is not None and (
                fill_result.benchmark_opcode_count is not None
            ):
                parameters["fill_observed_opcode_counts"] = {
                    str(opcode): int(count)
                    for opcode, count in (
                        fill_result.benchmark_opcode_count.root.items()
                    )
                }

            expected_storage: Dict[str, Dict[str, str]] = {}
            for address, account in test.post.root.items():
                if account is not None and account.storage.root:
                    expected_storage[_bytes_to_hex(address)] = {
                        _int_to_word(int(slot)): _int_to_word(int(value))
                        for slot, value in account.storage.root.items()
                    }
            expected_logs: List[WorkloadExpectedLog] = []
            witness_report = getattr(
                test.code_generator, "witness_report", None
            )
            if callable(witness_report):
                report = witness_report()
                parameters["witness"] = report["info"]
                for address, slots in report["storage"].items():
                    expected_storage[_bytes_to_hex(address)] = {
                        _int_to_word(slot): _int_to_word(value)
                        for slot, value in slots.items()
                    }
                for log in report["logs"]:
                    expected_logs.append(
                        WorkloadExpectedLog(
                            address=_bytes_to_hex(log["address"]),
                            topics=[
                                _int_to_word(topic) for topic in log["topics"]
                            ],
                            data=_int_to_word(log["data"]),
                        )
                    )

            successes = _expected_successes(
                test, fill_result, len(transactions)
            )
            receipts = [
                WorkloadExpectedReceipt(
                    success=success,
                    logs=expected_logs if index == 0 else [],
                )
                for index, success in enumerate(successes)
            ]
            expected = WorkloadExpected(
                receipts=receipts, storage=expected_storage
            )

        status, blocking_reason = self._resolve_status(
            family=family,
            precompile_reason=precompile_reason,
            precompile_address=precompile_address,
            reason=reason,
            test=test,
        )

        if status == "unsupported":
            return WorkloadCase(
                id=case_id,
                status=status,
                family=family,
                target_operation=target or None,
                parameters=parameters,
                reason=blocking_reason,
            )

        return WorkloadCase(
            id=case_id,
            family=family,
            target_operation=target,
            parameters=parameters,
            status=status,
            pre=pre_state,
            transactions=transactions,
            expected=expected,
        )

    def _resolve_status(
        self,
        *,
        family: str,
        precompile_reason: str | None,
        precompile_address: str | None,
        reason: str | None,
        test: BenchmarkTest | None,
    ) -> tuple[str, str | None]:
        """Return the export status of a case and its blocking reason."""
        if reason is not None:
            return "unsupported", reason
        if precompile_reason is not None:
            return "unsupported", precompile_reason
        if family not in self.families:
            return (
                "unsupported",
                f"family '{family}' is not eligible for the "
                f"{self.campaign_role} workload role; selected families: "
                f"{sorted(self.families)}",
            )
        assert test is not None
        if test.fork.name() != CANONICAL_FORK:
            return (
                "unsupported",
                f"filled under fork {test.fork.name()}; the workload "
                f"export is {CANONICAL_FORK}-only",
            )
        if family == "precompile" and precompile_address is None:
            return (
                "unsupported",
                "selected precompile address is not exposed by this EEST "
                "case; semantic target counts require one exact address",
            )
        if self.workload_mode == "fixed_count" and test.code_generator is None:
            return (
                "unsupported",
                "gas-driven workload (no fixed-count code generator); its "
                "work and transaction count vary with the gas limit and "
                "cannot be exported as fixed-count work",
            )
        return "ready", None

    def _add_case(self, case: WorkloadCase) -> None:
        """Keep the most informative case per fixture identity."""
        existing = self._cases.get(case.id)
        if existing is None or (
            existing.status == "unsupported" and case.status == "ready"
        ):
            self._cases[case.id] = case

    def _partial_path(self) -> Path:
        """Return this process's partial capture file."""
        worker_id = os.environ.get("PYTEST_XDIST_WORKER", "main")
        return self.output_path.with_name(
            f"{self.output_path.name}.partial.{worker_id}.jsonl"
        )

    def clear_stale_partials(self) -> None:
        """Remove incomplete captures left by an earlier export invocation."""
        for partial_path in self.output_path.parent.glob(
            f"{self.output_path.name}.partial.*.jsonl"
        ):
            partial_path.unlink()

    def flush_partial(self) -> None:
        """Write this process's captured cases to its partial file."""
        if not self._cases:
            return
        partial_path = self._partial_path()
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        with partial_path.open("w") as partial_file:
            for case in sorted(self._cases.values(), key=lambda case: case.id):
                partial_file.write(
                    case.model_dump_json(exclude_none=True) + "\n"
                )

    def merge_partials(self) -> str | None:
        """
        Merge all partial capture files into the final workload JSON.

        Return the SHA-256 identity of written bytes, or None when pytest
        produced no per-case reports and its original failure must remain
        the terminal diagnostic.
        """
        cases: Dict[str, WorkloadCase] = {}
        for partial_path in sorted(
            self.output_path.parent.glob(
                f"{self.output_path.name}.partial.*.jsonl"
            )
        ):
            for line in partial_path.read_text().splitlines():
                if not line.strip():
                    continue
                case = WorkloadCase.model_validate_json(line)
                existing = cases.get(case.id)
                if existing is None or (
                    existing.status == "unsupported" and case.status == "ready"
                ):
                    cases[case.id] = case
            partial_path.unlink()

        if not cases:
            print(
                "benchmark workload export: no cases captured; "
                "preserving pytest's original failure report"
            )
            return None

        workload = WorkloadFile(
            generator=WorkloadGenerator(
                revision=self.revision,
                seed=self.seed,
            ),
            cases=sorted(cases.values(), key=lambda case: case.id),
        )

        payload = (
            json.dumps(
                workload.model_dump(mode="json", exclude_none=True),
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(payload)
        identity = hashlib.sha256(payload.encode()).hexdigest()

        ready = sum(1 for case in workload.cases if case.status == "ready")
        print(
            f"benchmark workload export: {len(workload.cases)} cases "
            f"({ready} ready, {len(workload.cases) - ready} unsupported) "
            f"written to {self.output_path}"
        )
        print(f"benchmark workload identity (sha256): {identity}")
        return identity
