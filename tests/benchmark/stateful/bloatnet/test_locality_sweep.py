"""
Locality-sweep storage benchmarks — K-parametrized read/write/mixed.

For T=256 stem touches per block, K contracts (env LOCALITY_K ∈ {1, 10, 100, 256}):
- K=1   → all 256 touches in one contract (max concentration; max PBT locality lift)
- K=256 → 256 contracts × 1 touch each (max scatter; PBT locality lift gone)
- intermediate → ⌈T/K⌉ or ⌊T/K⌋ stems per contract; first `T mod K` get +1

Slot indices are stem-strided (slot = stem_idx * 256) so each touch is one cold
Pebble fetch (no in-stem reuse, which would inflate K=1 with cache hits).

Replaces test_scattered_storage.py. The K=256 case is equivalent to the prior
scattered benchmarks.

The (target_idx, stem_idx) access sequence is computed in Python (via the
distribution rule above) and shipped as calldata, so the attack contract just
walks two tables — no on-chain modulo/division for the K-distribution.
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

# Kept stable across campaigns; harness sets these labels in stubs.json.
STUB_PREFIX = "scattered_target_"

# Fixed touches per block. Sized to one ~16 M-gas tx (Osaka per-tx cap = 16.78 M),
# so we get one tx per block with significant per-block fixed-overhead amortization.
# Each touch is ~22 k gas (cold CALL + cold SSTORE + getter framing).
T_TOUCHES = 700

# Memory layout
TABLE = 0           # K addresses, 32 bytes each (max K = T_TOUCHES = 256 → 8 KB)
SEQUENCE = 0x10000  # T_TOUCHES (target_idx u128, stem_idx u128) pairs, 32 B each
SCRATCH = 0x20000
ARG_SLOT = SCRATCH          # getter calldata word 0
ARG_VALUE = SCRATCH + 32    # getter calldata word 1
ARG_ISWRITE = SCRATCH + 64  # getter calldata word 2
PAIR_TMP = SCRATCH + 96     # cached pair word for the current iter
ITER = SCRATCH + 128        # iteration counter (always advances by 1 per iter)
CTR = SCRATCH + 160         # write-slot counter (advances on writes only)

GAS_THRESHOLD = 100_000


def _load_targets(pre: Alloc, address_stubs) -> list:
    """Resolve every scattered_target_<i> stub to its pre-deployed address."""
    if address_stubs is None:
        pytest.skip("locality-sweep requires --address-stubs (execute mode)")
    keys = address_stubs.extract_tokens(STUB_PREFIX)
    if not keys:
        pytest.skip(f"no stubs matched prefix '{STUB_PREFIX}'")
    keys = sorted(keys, key=lambda k: int(k[len(STUB_PREFIX):]))
    return [pre.deploy_contract(code=Bytecode(), stub=k) for k in keys]


def _locality_k() -> int:
    k = int(os.environ.get("LOCALITY_K", str(T_TOUCHES)))
    if k < 1 or k > T_TOUCHES:
        raise ValueError(f"LOCALITY_K out of range [1,{T_TOUCHES}]: {k}")
    return k


def _start_counter() -> int:
    """Per-run write offset so SSTOREs are cold inserts on never-used slots."""
    return int(os.environ.get("SCATTERED_WRITE_OFFSET", "0"))


def _build_sequence(K: int) -> list[tuple[int, int]]:
    """Same rule as ubt-vs-pbt/scripts/k_distribution.build_sequence — inlined to
    keep this test file standalone within execution-specs."""
    base = T_TOUCHES // K
    extra = T_TOUCHES % K
    seq: list[tuple[int, int]] = []
    for target in range(K):
        stems_for_target = base + (1 if target < extra else 0)
        for stem in range(stems_for_target):
            seq.append((target, stem))
    assert len(seq) == T_TOUCHES, (len(seq), T_TOUCHES, K)
    return seq


def _calldata(targets: list, K: int, start_counter: int) -> bytes:
    """Calldata layout:
        word 0:    start_counter (uint256)
        word 1:    K              (uint256)
        words 2..K+1: K addresses (left-padded to 32 bytes each)
        words K+2..K+1+T: T pairs, each (target_idx u128, stem_idx u128) packed in 32B
    """
    assert len(targets) >= K
    sel = targets[:K]
    seq = _build_sequence(K)
    out = b""
    out += start_counter.to_bytes(32, "big")
    out += K.to_bytes(32, "big")
    for a in sel:
        out += bytes(a).rjust(32, b"\x00")
    for t, s in seq:
        out += t.to_bytes(16, "big") + s.to_bytes(16, "big")
    assert len(out) == 32 + 32 + 32 * K + 32 * T_TOUCHES
    return out


def _setup(K: int) -> Bytecode:
    """Copy K addresses + the T_TOUCHES-pair sequence into memory; init counters."""
    addr_table_off = 64
    addr_table_len = 32 * K
    seq_off = addr_table_off + addr_table_len
    seq_len = 32 * T_TOUCHES
    return (
        Op.CALLDATACOPY(TABLE, addr_table_off, addr_table_len)
        + Op.CALLDATACOPY(SEQUENCE, seq_off, seq_len)
        + Op.MSTORE(ITER, 0)
        + Op.MSTORE(CTR, Op.CALLDATALOAD(0))  # start_counter for writes
        + Op.MSTORE(ARG_VALUE, 1)              # default write value (overridden in SSTORE bodies)
        + Op.MSTORE(ARG_ISWRITE, 0)            # default read; bodies that write set this
    )


def _load_pair_into_tmp() -> Bytecode:
    """PAIR_TMP = MLOAD(SEQUENCE + 32 * ITER)."""
    return Op.MSTORE(
        PAIR_TMP,
        Op.MLOAD(Op.ADD(SEQUENCE, Op.MUL(32, Op.MLOAD(ITER)))),
    )


def _target_from_pair() -> Bytecode:
    """Yields the target address: TABLE[(PAIR_TMP >> 128) * 32]."""
    return Op.MLOAD(Op.ADD(TABLE, Op.MUL(32, Op.SHR(128, Op.MLOAD(PAIR_TMP)))))


def _stem_idx_from_pair() -> Bytecode:
    """Yields stem_idx: PAIR_TMP & (2**128 - 1)."""
    return Op.AND(Op.MLOAD(PAIR_TMP), (1 << 128) - 1)


def _call_getter() -> Bytecode:
    """CALL the current target with the 96-byte getter calldata at SCRATCH."""
    return Op.POP(
        Op.CALL(address=_target_from_pair(), args_offset=ARG_SLOT, args_size=96)
    )


def _iter_advance() -> Bytecode:
    return Op.MSTORE(ITER, Op.ADD(Op.MLOAD(ITER), 1))


def _body_sload() -> Bytecode:
    return (
        _load_pair_into_tmp()
        + Op.MSTORE(ARG_SLOT, Op.MUL(256, _stem_idx_from_pair()))
        + _call_getter()
        + _iter_advance()
    )


def _body_sstore() -> Bytecode:
    return (
        _load_pair_into_tmp()
        + Op.MSTORE(ARG_SLOT, Op.MLOAD(CTR))
        + Op.MSTORE(ARG_VALUE, Op.MLOAD(CTR))
        + _call_getter()
        + Op.MSTORE(CTR, Op.ADD(Op.MLOAD(CTR), 1))
        + _iter_advance()
    )


def _run(
    pre: Alloc,
    benchmark_test: BenchmarkTestFiller,
    address_stubs,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    fork: Fork,
    attack_code: Bytecode,
    calldata: bytes,
) -> None:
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
    benchmark_test(pre=pre, blocks=[Block(txs=txs)], skip_gas_used_validation=True)


@pytest.mark.valid_from("Prague")
def test_storage_sload(
    benchmark_test: BenchmarkTestFiller,
    pre: Alloc,
    fork: Fork,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    address_stubs,
) -> None:
    """SLOAD sweep: read pre-populated slot 0 of stem `stem_idx` per iter (slot = stem_idx*256)."""
    K = _locality_k()
    targets = _load_targets(pre, address_stubs)
    if len(targets) < K:
        pytest.skip(f"need at least K={K} target stubs, found {len(targets)}")
    calldata = _calldata(targets, K, _start_counter())
    code = _setup(K) + While(body=_body_sload(), condition=Op.GT(Op.GAS, GAS_THRESHOLD))
    _run(pre, benchmark_test, address_stubs, gas_benchmark_value, tx_gas_limit, fork, code, calldata)


@pytest.mark.valid_from("Prague")
def test_storage_sstore(
    benchmark_test: BenchmarkTestFiller,
    pre: Alloc,
    fork: Fork,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    address_stubs,
) -> None:
    """SSTORE sweep: write a fresh slot (counter, starts at SCATTERED_WRITE_OFFSET) per iter."""
    K = _locality_k()
    targets = _load_targets(pre, address_stubs)
    if len(targets) < K:
        pytest.skip(f"need at least K={K} target stubs, found {len(targets)}")
    calldata = _calldata(targets, K, _start_counter())
    code = (
        _setup(K)
        + Op.MSTORE(ARG_ISWRITE, 1)
        + While(body=_body_sstore(), condition=Op.GT(Op.GAS, GAS_THRESHOLD))
    )
    _run(pre, benchmark_test, address_stubs, gas_benchmark_value, tx_gas_limit, fork, code, calldata)


@pytest.mark.valid_from("Prague")
def test_storage_mixed(
    benchmark_test: BenchmarkTestFiller,
    pre: Alloc,
    fork: Fork,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    address_stubs,
) -> None:
    """50/50 mix: read phase (50% gas) then write phase, mirroring the prior mixed structure.

    Both phases walk the same K-distribution sequence, so each contract sees half its
    stems read (pre-populated) and half its stems written (fresh inserts).
    """
    K = _locality_k()
    targets = _load_targets(pre, address_stubs)
    if len(targets) < K:
        pytest.skip(f"need at least K={K} target stubs, found {len(targets)}")
    calldata = _calldata(targets, K, _start_counter())

    GAS_FLOOR = SCRATCH + 192  # below CTR

    code = (
        _setup(K)
        + Op.MSTORE(ARG_ISWRITE, 0)
        # Reserve bottom half of gas for the write phase
        + Op.MSTORE(GAS_FLOOR, Op.DIV(Op.GAS, 2))
        + While(
            body=_body_sload(),
            condition=Op.AND(
                Op.GT(Op.GAS, Op.MLOAD(GAS_FLOOR)),
                Op.GT(Op.GAS, GAS_THRESHOLD),
            ),
        )
        + Op.MSTORE(ARG_ISWRITE, 1)
        + Op.MSTORE(ITER, 0)  # restart sequence walk for the write phase
        + While(body=_body_sstore(), condition=Op.GT(Op.GAS, GAS_THRESHOLD))
    )
    _run(pre, benchmark_test, address_stubs, gas_benchmark_value, tx_gas_limit, fork, code, calldata)
