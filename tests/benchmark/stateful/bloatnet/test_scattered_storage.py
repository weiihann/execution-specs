"""
Scattered storage benchmarks — read/write storage across MANY contracts per block.

Companion to test_single_opcode/test_multi_opcode (which concentrate every
operation on ONE contract). Here the attack contract walks an address table and
CALLs a DIFFERENT target each loop iteration, so consecutive storage accesses
land in different contracts. This defeats per-contract key clustering (PBT places
a contract's storage contiguously on disk; sweeping many contracts turns the
streamed-cluster advantage into random access).

Targets are tiny CREATE2-deployed getter contracts (see scripts/factorydeploy):
each, on call with calldata [slot(32), value(32), isWrite(32)], does
SSTORE(slot,value) if isWrite else POP(SLOAD(slot)); its constructor SSTOREs
slot 0 so reads hit a populated (cold) slot. The target addresses are supplied
to the attack as transaction calldata (an address table) and CALLDATACOPY'd into
memory in setup, so table lookups are memory ops that never count as state reads.

Designed for execute mode only — the targets must be pre-deployed (factorydeploytx).
"""

import os

import pytest
from execution_testing import (
    Alloc,
    BenchmarkTestFiller,
    Block,
    Bytecode,
    Fork,
    Op,
    Transaction,
    While,
)

REFERENCE_SPEC_GIT_PATH = "DUMMY/bloatnet.md"
REFERENCE_SPEC_VERSION = "1.0"

# Stub labels written by the campaign harness: STUB_PREFIX + contract index.
STUB_PREFIX = "scattered_target_"

# Memory layout (fixed scratch beyond the max address table; 0x20000/32 = 4096
# contracts max).
TABLE = 0
SCRATCH = 0x20000
ARG_SLOT = SCRATCH          # getter calldata: slot
ARG_VALUE = SCRATCH + 32    # getter calldata: value
ARG_ISWRITE = SCRATCH + 64  # getter calldata: isWrite (0 = SLOAD, else SSTORE)
NMEM = SCRATCH + 96         # contract count N
CTR = SCRATCH + 128         # iteration counter (persisted in slot 0 across txs)

GAS_THRESHOLD = 100_000


def _load_targets(pre: Alloc, address_stubs) -> list:
    """Resolve every scattered_target_<i> stub to its pre-deployed address."""
    if address_stubs is None:
        pytest.skip("scattered benchmarks require --address-stubs (execute mode)")
    keys = address_stubs.extract_tokens(STUB_PREFIX)
    if not keys:
        pytest.skip(f"no stubs matched prefix '{STUB_PREFIX}'")
    keys = sorted(keys, key=lambda k: int(k[len(STUB_PREFIX):]))
    return [pre.deploy_contract(code=Bytecode(), stub=k) for k in keys]


def _start_counter() -> int:
    """Per-run write offset supplied by the harness so each run writes FRESH
    slots (cold inserts), not re-writes the same ones. 0 if unset."""
    return int(os.environ.get("SCATTERED_WRITE_OFFSET", "0"))


def _calldata(targets: list, start_counter: int) -> bytes:
    """Calldata = start_counter word, then the address table (32 bytes each)."""
    table = b"".join(bytes(a).rjust(32, b"\x00") for a in targets)
    return start_counter.to_bytes(32, "big") + table


def _target_op() -> Bytecode:
    """target = table[counter % N] (a memory load, not a state read)."""
    return Op.MLOAD(Op.ADD(TABLE, Op.MUL(32, Op.MOD(Op.MLOAD(CTR), Op.MLOAD(NMEM)))))


def _setup() -> Bytecode:
    """Copy the address table to memory (calldata word 0 is the start counter)."""
    return (
        Op.CALLDATACOPY(TABLE, 32, Op.SUB(Op.CALLDATASIZE, 32))
        + Op.MSTORE(NMEM, Op.DIV(Op.SUB(Op.CALLDATASIZE, 32), 32))
        + Op.MSTORE(CTR, Op.CALLDATALOAD(0))
    )


def _call_getter() -> Bytecode:
    """CALL the current target with the 96-byte getter calldata at SCRATCH."""
    return Op.POP(Op.CALL(address=_target_op(), args_offset=ARG_SLOT, args_size=96))


def _run_txs(
    pre: Alloc,
    benchmark_test: BenchmarkTestFiller,
    attack_code: Bytecode,
    calldata: bytes,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    fork: Fork,
) -> None:
    """Partition the gas budget into txs carrying the address table as calldata."""
    attack = pre.deploy_contract(code=attack_code)
    intrinsic = fork.transaction_intrinsic_cost_calculator()(calldata=calldata)
    sender = pre.fund_eoa()
    txs = []
    gas_remaining = gas_benchmark_value
    while gas_remaining > intrinsic:
        gas_available = min(gas_remaining, tx_gas_limit)
        if gas_available < intrinsic:
            break
        txs.append(
            Transaction(
                gas_limit=gas_available, to=attack, sender=sender, data=calldata
            )
        )
        gas_remaining -= gas_available
    benchmark_test(
        pre=pre, blocks=[Block(txs=txs)], skip_gas_used_validation=True
    )


@pytest.mark.valid_from("Prague")
def test_scattered_sload(
    benchmark_test: BenchmarkTestFiller,
    pre: Alloc,
    fork: Fork,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    address_stubs,
) -> None:
    """SLOAD-heavy read sweep: read slot 0 of a different contract each op."""
    targets = _load_targets(pre, address_stubs)
    # Read mode: slot 0 (populated), isWrite 0. Constant args set once in setup.
    code = (
        _setup()
        + Op.MSTORE(ARG_SLOT, 0)
        + Op.MSTORE(ARG_ISWRITE, 0)
        + While(
            body=_call_getter() + Op.MSTORE(CTR, Op.ADD(Op.MLOAD(CTR), 1)),
            condition=Op.GT(Op.GAS, GAS_THRESHOLD),
        )
    )
    _run_txs(pre, benchmark_test, code, _calldata(targets, _start_counter()),
             gas_benchmark_value, tx_gas_limit, fork)


@pytest.mark.valid_from("Prague")
def test_scattered_sstore(
    benchmark_test: BenchmarkTestFiller,
    pre: Alloc,
    fork: Fork,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    address_stubs,
) -> None:
    """SSTORE-heavy write sweep: write a fresh slot of a different contract each op."""
    targets = _load_targets(pre, address_stubs)
    # Write mode: isWrite 1, slot = counter (fresh), value = counter + 1.
    body = (
        Op.MSTORE(ARG_SLOT, Op.MLOAD(CTR))
        + Op.MSTORE(ARG_VALUE, Op.ADD(Op.MLOAD(CTR), 1))
        + _call_getter()
        + Op.MSTORE(CTR, Op.ADD(Op.MLOAD(CTR), 1))
    )
    code = (
        _setup()
        + Op.MSTORE(ARG_ISWRITE, 1)
        + While(body=body, condition=Op.GT(Op.GAS, GAS_THRESHOLD))
    )
    _run_txs(pre, benchmark_test, code, _calldata(targets, _start_counter()),
             gas_benchmark_value, tx_gas_limit, fork)


@pytest.mark.parametrize(
    "sload_percent,sstore_percent",
    [(10, 90), (30, 70), (50, 50), (70, 30), (90, 10)],
    ids=["10-90", "30-70", "50-50", "70-30", "90-10"],
)
@pytest.mark.valid_from("Prague")
def test_scattered_mixed(
    benchmark_test: BenchmarkTestFiller,
    pre: Alloc,
    fork: Fork,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    sload_percent: int,
    sstore_percent: int,
    address_stubs,
) -> None:
    """Two-phase read-then-write sweep across many contracts at a fixed gas split."""
    targets = _load_targets(pre, address_stubs)
    GAS_FLOOR = SCRATCH + 160

    read_body = _call_getter() + Op.MSTORE(CTR, Op.ADD(Op.MLOAD(CTR), 1))
    write_body = (
        Op.MSTORE(ARG_SLOT, Op.MLOAD(CTR))
        + Op.MSTORE(ARG_VALUE, Op.ADD(Op.MLOAD(CTR), 1))
        + _call_getter()
        + Op.MSTORE(CTR, Op.ADD(Op.MLOAD(CTR), 1))
    )
    code = (
        _setup()
        + Op.MSTORE(ARG_SLOT, 0)      # read phase: slot 0
        + Op.MSTORE(ARG_ISWRITE, 0)
        + Op.MSTORE(GAS_FLOOR, Op.DIV(Op.MUL(Op.GAS, sstore_percent), 100))
        + While(
            body=read_body,
            condition=Op.AND(
                Op.GT(Op.GAS, Op.MLOAD(GAS_FLOOR)),
                Op.GT(Op.GAS, GAS_THRESHOLD),
            ),
        )
        + Op.MSTORE(ARG_ISWRITE, 1)   # switch to write phase
        + While(body=write_body, condition=Op.GT(Op.GAS, GAS_THRESHOLD))
    )
    _run_txs(pre, benchmark_test, code, _calldata(targets, _start_counter()),
             gas_benchmark_value, tx_gas_limit, fork)
