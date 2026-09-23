"""
Straight-line calibration drivers for supporting-opcode (glue) estimation.

Every test in this module is a fixed-count, single-contract, straight-line
workload built with ``StraightLineWitnessGenerator``: the transaction enters
one contract whose code is ``setup + attack_block * count + cleanup +
witness_tail``. There is no outer loop contract, no per-iteration
CALL/STATICCALL wrapper and no jump, and exactly one top-level STOP executes
(in the tail). This is what makes the drivers usable as isolated calibration
evidence; the equivalent target-family tests wrap their work in loop/call
machinery whose own cost must not be attributed to the priced opcode.

Independent outcomes of each case: the exact target-opcode count (checked
at fill time and by the campaign worker's diagnostic counters), receipt
success, and a deterministic storage slot plus one log emitted only when
execution reaches the tail (log topic = requested count). The witness
value is a fixed completion marker for most drivers, and a semantic
dataflow value for the operand-sensitive ones: MSTORE/MSTORE8 export
memory[0] read back after the stores, and CALLDATACOPY exports the copied
calldata word, so a wrong operand order cannot pass the oracle.

Per-iteration target:wrapper opcode ratios (the identifiability contract
consumed by evm-gasfit's glue estimator):

- test_iszero_straight (ISZERO): ISZERO x1, stack-neutral on one seed.
- test_jumpdests_straight (JUMPDEST): JUMPDEST x1, no stack effect.
- test_swap_straight (SWAP1, SWAP16): SWAPn x1, stack-neutral on n+1 seeds.
- test_push_straight (PUSH0, PUSH1, PUSH32): PUSHn x1, POP x1.
- test_dup_straight (DUP1, DUP16): DUPn x1, POP x1, on n seeds.
- test_gas_op_straight (GAS): GAS x1, POP x1.
- test_calldatasize (CALLDATASIZE): CALLDATASIZE x1, POP x1.
- test_pop (POP): POP x1 on a fixed 512-seed setup; residual stack
  (512 - N, legal at STOP) is left undrained, so no grower is coupled.
- test_memory_access (MSTORE): MSTORE x1, DUP2 x2.
- test_memory_access (MSTORE8): MSTORE8 x1, DUP2 x2.
- test_calldataload (CALLDATALOAD): CALLDATALOAD x1, chained offset, clean.
- test_calldatacopy_from_origin (CALLDATACOPY): CALLDATACOPY x1 (32-byte
  copy), DUP3 x3.
- test_ext_account_query_warm (STATICCALL): STATICCALL x1, DUP6 x6, POP x1,
  STOP x1 in the callee frame.
- test_call_warm (CALL): CALL x1, DUP7 x7, POP x1, STOP x1 in the callee
  frame.

Stack mechanics make a 1:1 POP (or DUP) coupling unavoidable for every
opcode that pushes onto the stack and must be drained within the run. POP
itself does NOT need such coupling: EVM STOP allows a non-empty final
stack, so ``test_pop`` seeds a constant 512-item stack once (intercept)
and pops N <= 512 items with no cleanup, leaving the residual 512 - N
items on the stack at STOP. Its single-feature slope is therefore
identifiable in isolation and can anchor the paired growers
(PUSH/DUP/GAS/CALLDATASIZE), whose own drivers remain 1:1 POP-coupled and
need the pure POP estimate (or per-driver intercepts) subtracted by the
estimator.

Count grids (requested counts, exact - the straight-line layout has no
outer-loop granularity): 250/500/1000/2000/4000 for one-byte-op drivers;
STATICCALL and CALL blocks cost 8-9 bytes per iteration, keeping counts
<= ~2000 inside the code-size limit; PUSH32 costs 34 bytes per iteration,
keeping counts <= ~700; test_pop is bounded by its seed stack (32/64/128/
256/512 for a 512-item seed).

RETURNDATASIZE and SELFBALANCE intentionally have no drivers here: the
recorded corpus inventory shows their counts never vary with the requested
work (they contribute only to the intercept), so calibration fixtures would
add noise without correcting any slope. STOP has no driver either: it cannot
be repeated in isolation, and the STOP counts observed in target workloads
come from callee frames bundled 1:1 with their CALL/STATICCALL.
"""

import pytest
from execution_testing import (
    BenchmarkTestFiller,
    Op,
    StraightLineWitnessGenerator,
)
from execution_testing.benchmark.witness import push_int
from execution_testing.vm import Bytecode

CALL_FORWARD_GAS = 0x2710
"""Gas forwarded to each callee (constant seed; the STOP-only callee burns
almost none of it)."""

CALLDATACOPY_LENGTH = 32
"""Bytes copied per CALLDATACOPY iteration (one word, the representative
minimal copy length of the target workloads' calldata staging)."""

PUSH_OPERAND = 0x12
"""Constant one-byte operand pushed by the PUSH1 driver."""

PUSH32_OPERAND = (
    0x89ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF01234567
)
"""Constant 32-byte operand for the PUSH32 driver."""

POP_SEED_COUNT = 512
"""Stack items seeded once by ``test_pop`` (constant intercept work); the
residual ``POP_SEED_COUNT - N`` items are legally left on the stack at
STOP, so requested counts must stay <= this value."""

MSTORE_WITNESS_VALUE = 0x5EEDBEEF
"""Distinctive word stored at offset 0 by the MSTORE driver; the exported
witness is memory[0] read back after the stores."""

MSTORE8_WITNESS_VALUE = (MSTORE_WITNESS_VALUE & 0xFF) << 248
"""Expected memory[0] word for the MSTORE8 driver: the stored byte lands
in the most significant position of the 32-byte word."""

CALLDATACOPY_WITNESS_WORD = (
    0x0102030405060708090A0B0C0D0E0F101112131415161718191A1B1C1D1E1F20
)
"""Distinctive 32-byte calldata word copied by the CALLDATACOPY driver; the
exported witness is memory[0] after the copies."""

CALLDATACOPY_WITNESS_WORD_BYTES = CALLDATACOPY_WITNESS_WORD.to_bytes(
    32, "big"
)
"""Transaction calldata of the CALLDATACOPY driver (one word)."""


def _straight(
    *,
    attack_block: Bytecode,
    setup: Bytecode | None = None,
    cleanup: Bytecode | None = None,
) -> StraightLineWitnessGenerator:
    """Build a straight-line generator from plain bytecode pieces."""
    return StraightLineWitnessGenerator(
        setup=setup if setup is not None else Bytecode(),
        attack_block=attack_block,
        cleanup=cleanup if cleanup is not None else Bytecode(),
        tx_kwargs={"data": b""},
    )


@pytest.mark.parametrize("opcode", [Op.ISZERO])
def test_iszero_straight(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate ISZERO on a single stack seed; stack-neutral per iteration."""
    benchmark_test(
        target_opcode=opcode,
        code_generator=_straight(
            setup=Op.PUSH0,
            attack_block=opcode,
            cleanup=Op.POP,
        ),
    )


@pytest.mark.parametrize("opcode", [Op.JUMPDEST])
def test_jumpdests_straight(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate JUMPDEST; sequential JUMPDESTs need no stack items."""
    benchmark_test(
        target_opcode=opcode,
        code_generator=_straight(attack_block=opcode),
    )


@pytest.mark.parametrize("opcode", [Op.SWAP1, Op.SWAP16])
def test_swap_straight(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate the SWAP family bounds on fixed stack seeds."""
    depth = int(str(opcode).removeprefix("SWAP")) + 1
    benchmark_test(
        target_opcode=opcode,
        code_generator=_straight(
            setup=Op.PUSH0 * depth,
            attack_block=opcode,
            cleanup=Op.POP * depth,
        ),
    )


@pytest.mark.parametrize("opcode", [Op.PUSH0, Op.PUSH1, Op.PUSH32])
def test_push_straight(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate PUSH family members; each push is drained by one POP."""
    if opcode == Op.PUSH0:
        attack = Op.PUSH0 + Op.POP
    elif opcode == Op.PUSH1:
        attack = Op.PUSH1(PUSH_OPERAND) + Op.POP
    else:
        attack = Op.PUSH32(PUSH32_OPERAND) + Op.POP
    benchmark_test(
        target_opcode=opcode,
        code_generator=_straight(attack_block=attack),
    )


@pytest.mark.parametrize("opcode", [Op.DUP1, Op.DUP16])
def test_dup_straight(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate the DUP family bounds; each dup is drained by one POP."""
    depth = int(str(opcode).removeprefix("DUP"))
    benchmark_test(
        target_opcode=opcode,
        code_generator=_straight(
            setup=Op.PUSH0 * depth,
            attack_block=opcode + Op.POP,
            cleanup=Op.POP * depth,
        ),
    )


@pytest.mark.parametrize("opcode", [Op.GAS])
def test_gas_op_straight(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate GAS; each push of the remaining gas is drained by one POP."""
    benchmark_test(
        target_opcode=opcode,
        code_generator=_straight(attack_block=opcode + Op.POP),
    )


@pytest.mark.parametrize("opcode", [Op.CALLDATASIZE])
def test_calldatasize(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate CALLDATASIZE; each push is drained by one POP."""
    benchmark_test(
        target_opcode=opcode,
        code_generator=_straight(attack_block=opcode + Op.POP),
    )


@pytest.mark.parametrize("opcode", [Op.POP])
def test_pop(benchmark_test: BenchmarkTestFiller, opcode: Op) -> None:
    """Isolate POP on a constant seed stack, without any coupled grower.

    EVM STOP allows a non-empty final stack, so a fixed 512-item PUSH0
    seed (constant intercept work) is drained by exactly N pops and the
    residual 512 - N items are simply left on the stack at STOP. No DUP or
    PUSH count correlates with the target, making the single-feature POP
    slope identifiable; keep requested counts <= POP_SEED_COUNT.
    """
    benchmark_test(
        target_opcode=opcode,
        code_generator=_straight(
            setup=Op.PUSH0 * POP_SEED_COUNT,
            attack_block=opcode,
        ),
    )


@pytest.mark.parametrize("opcode", [Op.MLOAD, Op.MSTORE, Op.MSTORE8])
def test_memory_access(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate MLOAD (chained offset, clean) and MSTORE/MSTORE8 (DUP2 x2)."""
    if opcode == Op.MLOAD:
        # Chained offsets over zero memory: MLOAD pops the previous result
        # and pushes memory[offset]; memory[0] is zero, so the offset stays
        # zero and no count-correlated wrapper opcode executes.
        setup, attack, cleanup = Op.PUSH0, opcode, Op.POP
        generator = _straight(
            setup=setup, attack_block=attack, cleanup=cleanup
        )
    else:
        # EVM stack order for MSTORE/MSTORE8 is [value, offset] with the
        # offset on top. Seeds: value below, offset on top; DUP2 DUP2
        # reproduces both operands for each store.
        setup = push_int(MSTORE_WITNESS_VALUE) + Op.PUSH0
        attack = Op.DUP2 + Op.DUP2 + opcode
        # Drain the seeds, then read the stored word back: the exported
        # witness value is memory[0] after the stores, proving the operand
        # order (a swapped value/offset would store a different word).
        cleanup = Op.POP + Op.POP + Op.PUSH0 + Op.MLOAD
        expected = (
            MSTORE_WITNESS_VALUE
            if opcode == Op.MSTORE
            else MSTORE8_WITNESS_VALUE
        )
        generator = StraightLineWitnessGenerator(
            setup=setup,
            attack_block=attack,
            cleanup=cleanup,
            witness_value_factory=lambda count: expected if count else 0,
            tx_kwargs={"data": b""},
        )
    benchmark_test(
        target_opcode=opcode,
        code_generator=generator,
    )


@pytest.mark.parametrize("opcode", [Op.CALLDATALOAD])
def test_calldataload(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate CALLDATALOAD with chained zero offsets over empty calldata."""
    benchmark_test(
        target_opcode=opcode,
        code_generator=_straight(
            setup=Op.PUSH0,
            attack_block=opcode,
            cleanup=Op.POP,
        ),
    )


@pytest.mark.parametrize("opcode", [Op.CALLDATACOPY])
def test_calldatacopy_from_origin(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate CALLDATACOPY: one 32-byte copy from the transaction calldata.

    EVM stack order is [length, offset, dest] with dest on top, so the
    seeds are 32 (length), 0 (offset), 0 (dest); DUP3 x3 reproduces the
    three operands per iteration. The copy length is fixed, so this prices
    the fixed part of CALLDATACOPY plus one word of copying, not the
    per-word expansion slope.

    The transaction carries one distinctive 32-byte word and the exported
    witness value is memory[0] after the copies, so the oracle binds the
    copy length and source: a zero-length copy or a wrong operand order
    leaves a different word.
    """
    benchmark_test(
        target_opcode=opcode,
        code_generator=StraightLineWitnessGenerator(
            setup=push_int(CALLDATACOPY_LENGTH)
            + Op.PUSH0
            + Op.PUSH0,
            attack_block=Op.DUP3 + Op.DUP3 + Op.DUP3 + opcode,
            cleanup=Op.POP + Op.POP + Op.POP + Op.PUSH0 + Op.MLOAD,
            witness_value_factory=lambda count: (
                CALLDATACOPY_WITNESS_WORD if count else 0
            ),
            tx_kwargs={"data": CALLDATACOPY_WITNESS_WORD_BYTES},
        ),
    )


@pytest.mark.parametrize("opcode", [Op.STATICCALL])
def test_ext_account_query_warm(
    benchmark_test: BenchmarkTestFiller, opcode: Op
) -> None:
    """Calibrate STATICCALL frame cost against a STOP-only callee.

    EVM stack order is [ret_size, ret_offset, args_size, args_offset,
    address, gas] with gas on top, so the seeds push the four zero fields,
    then the callee address, then the forwarded gas last. DUP6 x6
    reproduces the six operands per iteration and the pushed success flag
    is drained by one POP. The callee executes exactly one STOP per call,
    matching the 1:1 STATICCALL:STOP bundle observed in target workloads:
    the fill/worker diagnostic STOP count equals the requested count, and
    a wrong operand order (zero gas or zero address) drops it to zero.
    """
    benchmark_test(
        target_opcode=opcode,
        code_generator=StraightLineWitnessGenerator(
            callee_code=Op.STOP,
            setup_builder=lambda address: (
                Op.PUSH0 * 4
                + Op.PUSH20(bytes(address))
                + push_int(CALL_FORWARD_GAS)
            ),
            attack_builder=lambda address: (
                Op.DUP6 * 6 + Op.STATICCALL + Op.POP
            ),
            cleanup=Op.POP * 6,
            tx_kwargs={"data": b""},
        ),
    )


@pytest.mark.parametrize("opcode", [Op.CALL])
def test_call_warm(benchmark_test: BenchmarkTestFiller, opcode: Op) -> None:
    """Calibrate CALL frame cost (zero value) against a STOP-only callee.

    EVM stack order is [ret_size, ret_offset, args_size, args_offset,
    value, address, gas] with gas on top, so the seeds push the five zero
    fields, then the callee address, then the forwarded gas last. DUP7 x7
    reproduces the seven operands per iteration, the success flag is
    drained by one POP, and the callee executes one STOP per call (the
    diagnostic STOP count equals the requested count).
    """
    benchmark_test(
        target_opcode=opcode,
        code_generator=StraightLineWitnessGenerator(
            callee_code=Op.STOP,
            setup_builder=lambda address: (
                Op.PUSH0 * 5
                + Op.PUSH20(bytes(address))
                + push_int(CALL_FORWARD_GAS)
            ),
            attack_builder=lambda address: Op.DUP7 * 7 + Op.CALL + Op.POP,
            cleanup=Op.POP * 7,
            tx_kwargs={"data": b""},
        ),
    )
