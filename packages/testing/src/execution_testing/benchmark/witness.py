"""
Outcome-bearing benchmark code generators for compute workload export.

A witness generator executes an exact number of target operations and then
makes the result observable through channels that survive the fill/native
execution boundary: one storage slot and one receipt log. The expected
values are computed here, in Python, independently of any EVM execution, so
a consumer of the exported workload can verify that the requested work was
actually performed (see the workload export in `workload.py`).

Witness constraints honored by the bytecode layout:

- The emitting contract is always entered by the benchmark transaction
  directly, never via STATICCALL: the inner target contract is free of
  state-changing opcodes, and only the outer contract SSTOREs and LOGs, so
  no log or storage write is attempted from a static context.
- Inner STATICCALL return codes are checked; a failed call reverts with a
  distinctive tag instead of silently accumulating a zero.
- The witness accumulates with 256-bit addition. A repeated XOR of
  identical values is never used: it cancels for even repetition counts and
  would not bind the operation count to the result.
"""

from dataclasses import dataclass, field
from typing import Any, Dict

from typing_extensions import override

from execution_testing.base_types import Address
from execution_testing.forks import Fork
from execution_testing.specs.benchmark import BenchmarkCodeGenerator
from execution_testing.test_types import keccak256
from execution_testing.vm import Bytecode, Op

WITNESS_SLOT = 0
"""Storage slot that receives the witness accumulator of every workload."""

WITNESS_TAG = 0x5749544E4553535F4641494C
"""Revert data tag ("WITNESS_FAIL") used when an inner call fails."""

WORD_MODULUS = 2**256

_COUNT_VERIFICATION_TOLERANCE = 0.05


def push_int(value: int) -> Bytecode:
    """
    Return the shortest bytecode that pushes `value` onto the stack.

    PUSH0 is used for zero; exported compute workloads target Osaka. Other
    values use the smallest PUSH opcode that fits.
    """
    if value < 0:
        raise ValueError(f"cannot push negative value {value}")
    if value == 0:
        return Op.PUSH0
    byte_count = (value.bit_length() + 7) // 8
    if byte_count > 32:
        raise ValueError(f"value {value} does not fit in 32 bytes")
    push_opcode = getattr(Op, f"PUSH{byte_count}")
    return push_opcode(value)


def witness_tail(topic: int) -> Bytecode:
    """
    Return the witness epilogue for a stack whose top is the result value.

    Performs `mstore(0, value)`, `sstore(0, value)`, and one `log1` with
    `topic` and the 32-byte value as data, then stops. Every opcode takes
    its offset/value operands with the value already on the stack, so no
    additional stack juggling is required.
    """
    return (
        Op.PUSH0
        + Op.MSTORE
        + Op.PUSH0
        + Op.MLOAD
        + Op.PUSH0
        + Op.SSTORE
        + push_int(topic)
        + Op.PUSH1(32)
        + Op.PUSH0
        + Op.LOG1
        + Op.STOP
    )


def return_tail() -> Bytecode:
    """
    Return the epilogue that returns the 32-byte top-of-stack value.

    Used by the inner contract of a two-level workload so the outer loop can
    accumulate per-call results.
    """
    return Op.PUSH0 + Op.MSTORE + Op.PUSH1(32) + Op.PUSH0 + Op.RETURN


def revert_tail() -> Bytecode:
    """
    Return the revert path entered when an inner STATICCALL fails.

    The tag is returned as revert data so a failed witness check is
    distinguishable from any workload outcome.
    """
    return (
        Op.JUMPDEST
        + Op.PUSH32(WITNESS_TAG)
        + Op.PUSH0
        + Op.MSTORE
        + Op.PUSH1(32)
        + Op.PUSH0
        + Op.REVERT
    )


@dataclass(kw_only=True)
class WitnessGenerator(BenchmarkCodeGenerator):
    """
    Base class for fixed-count benchmarks with an observable result.

    Subclasses provide the setup, one attack-block iteration, the calldata
    and the independent oracle for the expected witness value. The generator
    deploys either a single contract (setup + unrolled attack block +
    witness epilogue) or, when the unrolled code would exceed the code size
    limit, an inner contract whose result is returned to an outer
    accumulating loop contract that emits the witness.
    """

    attack_block: Bytecode = field(default_factory=Bytecode, init=False)
    """Unused base field; witness subclasses build their attack directly."""

    opcode_count: int
    """Exact number of target operations the workload must execute."""

    witness_topic: int = field(default=0, init=False)
    """Topic of the witness log; set to the requested operation count."""

    witness_value: int = field(default=0, init=False)
    """Independently computed expected witness accumulator."""

    _witness_contract_address: Address | None = field(default=None, init=False)

    _inner_contract_address: Address | None = field(default=None, init=False)

    _outer_calls: int = field(default=0, init=False)

    _inner_iterations: int = field(default=0, init=False)

    @override
    def deploy_contracts(self, *, pre: Any, fork: Fork) -> Address:
        """Witness workloads only support fixed-count mode."""
        raise RuntimeError(
            "witness generators require --fixed-opcode-count mode; the "
            "gas-exhaustion loop can never reach a terminating witness"
        )

    def deploy_fix_count_contracts(self, *, pre: Any, fork: Fork) -> Address:
        """Deploy the witness workload contract(s) and compute the oracle."""
        if self.opcode_count < 0:
            raise ValueError(
                f"opcode_count must be non-negative, got {self.opcode_count}"
            )

        max_code_size = fork.max_code_size()
        setup = self.build_setup()
        attack = self.build_attack_block()
        self.witness_topic = self.opcode_count
        self.tx_kwargs["data"] = self.transaction_data()

        if self.opcode_count == 0:
            self.witness_value = self.oracle_value(0)
            if self.witness_value != 0:
                raise ValueError(
                    "zero-count controls must have a zero observable "
                    "witness; choose zero-initialized operands"
                )
            code = setup + witness_tail(self.witness_topic)
            self._validate_code_size(code, fork)
            self._witness_contract_address = pre.deploy_contract(code=code)
            self._contract_address = self._witness_contract_address
            self._inner_iterations = 0
            self._outer_calls = 0
            return self._contract_address

        single_code_size = (
            len(setup)
            + len(attack) * self.opcode_count
            + len(witness_tail(self.opcode_count))
        )
        if single_code_size <= max_code_size:
            code = (
                setup
                + attack * self.opcode_count
                + witness_tail(self.opcode_count)
            )
            self._validate_code_size(code, fork)
            self._witness_contract_address = pre.deploy_contract(code=code)
            self._inner_iterations = self.opcode_count
            self._outer_calls = 0
            self.witness_value = self.oracle_value(self.opcode_count)
        else:
            self._deploy_two_level(pre=pre, fork=fork)
        assert self._witness_contract_address is not None
        self._contract_address = self._witness_contract_address
        self._verify_witness_value()
        return self._contract_address

    def _deploy_two_level(self, *, pre: Any, fork: Fork) -> None:
        """Deploy the inner/outer contract pair for large operation counts."""
        max_code_size = fork.max_code_size()
        setup = self.build_setup()
        attack = self.build_attack_block()

        inner_budget = max_code_size - len(setup) - len(return_tail())
        max_inner_iterations = inner_budget // len(attack)
        if max_inner_iterations < 1:
            raise ValueError(
                f"attack block ({len(attack)} bytes) does not fit the "
                f"maximum code size {max_code_size}"
            )

        # Prefer the largest divisor of the requested count that fits, so
        # the outer loop performs exactly the remaining iterations and the
        # total stays equal to the request.
        inner_iterations = next(
            divisor
            for divisor in range(
                min(self.opcode_count, max_inner_iterations), 0, -1
            )
            if self.opcode_count % divisor == 0
        )
        outer_calls = self.opcode_count // inner_iterations
        self._check_wrapper_overhead(outer_calls)

        inner_code = setup + attack * inner_iterations + return_tail()
        self._validate_code_size(inner_code, fork)
        self._inner_contract_address = pre.deploy_contract(code=inner_code)

        outer_code = self._build_outer_wrapper(
            inner_address=self._inner_contract_address,
            outer_iterations=outer_calls,
        )
        self._witness_contract_address = pre.deploy_contract(code=outer_code)

        self._inner_iterations = inner_iterations
        self._outer_calls = outer_calls
        inner_value = self.oracle_value(inner_iterations)
        self.witness_value = (outer_calls * inner_value) % WORD_MODULUS

    def _check_wrapper_overhead(self, outer_calls: int) -> None:
        """
        Reject counts whose wrapper cost breaks count verification.

        The outer loop accumulates with the ADD opcode, so ADD-family
        workloads execute `outer_calls` target operations on top of the
        requested count. Keep that overhead within the five percent
        tolerance the fill-time count verification allows.
        """
        overhead = self.wrapper_target_overhead(outer_calls)
        if overhead > _COUNT_VERIFICATION_TOLERANCE * self.opcode_count:
            raise ValueError(
                f"outer loop would add {overhead} target operations on top "
                f"of the requested {self.opcode_count}; choose a count that "
                "keeps the two-level wrapper overhead within five percent"
            )

    def _build_outer_wrapper(
        self, *, inner_address: Address, outer_iterations: int
    ) -> Bytecode:
        """
        Build the outer loop contract of a two-level workload.

        Copies the calldata to memory as inner-call arguments, STATICCALLs
        the inner contract `outer_iterations` times, checks every return
        code, and accumulates the returned 32-byte results by addition. The
        return buffer lives behind the argument buffer so a call never
        overwrites its own input.
        """
        args_size = self.calldata_size()
        ret_offset = args_size

        # The stack is [accumulator, remaining_calls] at the loop head.
        # Keep both values explicitly: the result returned by STATICCALL is
        # added to the accumulator, never used as a loop counter.
        prefix = (
            Op.CALLDATACOPY(0, 0, Op.CALLDATASIZE)
            + Op.PUSH0
            + push_int(outer_iterations)
        )
        loop_destination = len(prefix)

        def loop_body(
            jump_destination: int, revert_destination: int
        ) -> Bytecode:
            return (
                Op.STATICCALL(
                    Op.GAS, inner_address, 0, args_size, ret_offset, 32
                )
                + Op.ISZERO
                + Op.PUSH2(revert_destination)
                + Op.JUMPI
                + push_int(ret_offset)
                + Op.MLOAD
                + Op.DUP3
                + Op.ADD
                + Op.SWAP2
                + Op.POP
                + Op.PUSH1(1)
                + Op.SWAP1
                + Op.SUB
                + Op.DUP1
                + Op.ISZERO
                + Op.ISZERO
                + Op.PUSH2(jump_destination)
                + Op.JUMPI
            )

        # PUSH2 encodes both destinations with a fixed size, so the dummy
        # pass measures the final layout exactly.
        after_loop = Op.POP + witness_tail(self.opcode_count)
        revert_destination = (
            loop_destination
            + len(Op.JUMPDEST)
            + len(loop_body(0, 0))
            + len(after_loop)
        )
        code = (
            prefix
            + Op.JUMPDEST
            + loop_body(loop_destination, revert_destination)
            + after_loop
            + revert_tail()
        )
        return code

    def _verify_witness_value(self) -> None:
        """Reject witness values that would not bind the operation count."""
        if self.witness_value == 0:
            raise ValueError(
                "witness accumulator is zero; the workload inputs would "
                "not observably bind the operation count"
            )

    def expected_post_storage(self) -> Dict[Address, Dict[int, int]]:
        """Return the fill-time expected storage of the witness."""
        assert self._witness_contract_address is not None
        return {
            self._witness_contract_address: {WITNESS_SLOT: self.witness_value}
        }

    def witness_report(self) -> Dict[str, Any]:
        """
        Return the independently computed witness expectations.

        Consumed by the workload exporter to build the expected storage and
        log outcomes of the exported case.
        """
        assert self._witness_contract_address is not None
        return {
            "storage": self.expected_post_storage(),
            "logs": [
                {
                    "address": self._witness_contract_address,
                    "topics": [self.witness_topic],
                    "data": self.witness_value,
                }
            ],
            "info": {
                "accumulator": "add_mod_2_256",
                "inner_iterations": self._inner_iterations,
                "outer_calls": self._outer_calls,
                "wrapper_target_overhead": self.wrapper_target_overhead(
                    self._outer_calls
                ),
                "storage_slot": WITNESS_SLOT,
            },
        }

    def transaction_data(self) -> bytes:
        """Return the deterministic calldata for the witness transaction."""
        raise NotImplementedError

    def build_setup(self) -> Bytecode:
        """Return the setup bytecode executed before the attack block."""
        raise NotImplementedError

    def build_attack_block(self) -> Bytecode:
        """Return one iteration of the target-operation attack block."""
        raise NotImplementedError

    def calldata_size(self) -> int:
        """Return the calldata size consumed by the workload."""
        raise NotImplementedError

    def oracle_value(self, iterations: int) -> int:
        """Return the expected on-stack result after `iterations` attacks."""
        raise NotImplementedError

    def wrapper_target_overhead(self, outer_calls: int) -> int:
        """Return target operations added by the wrapper per its call count."""
        del outer_calls
        return 0


@dataclass(kw_only=True)
class AddWitnessGenerator(WitnessGenerator):
    """
    Fixed-count ADD workload with an independently computable result.

    Calldata carries two 32-byte operands `a` and `b`. The stack starts as
    `[a, b]` and every attack iteration executes exactly one ADD via
    `DUP2 ADD`, producing `b + n * a (mod 2**256)` after `n` iterations.
    `a` must be odd so that different operation counts always produce
    different witnesses.
    """

    operand_a: int
    operand_b: int

    def __post_init__(self) -> None:
        """Validate that the operands bind the operation count."""
        if not 0 <= self.operand_a < WORD_MODULUS:
            raise ValueError("operand_a must fit in 256 bits")
        if not 0 <= self.operand_b < WORD_MODULUS:
            raise ValueError("operand_b must fit in 256 bits")
        if self.operand_a % 2 == 0:
            raise ValueError(
                "operand_a must be odd: an even addend makes the witness "
                "collide across different operation counts"
            )

    def build_setup(self) -> Bytecode:
        """Load both operands from calldata onto the stack."""
        return Op.CALLDATALOAD(0) + Op.CALLDATALOAD(32)

    def build_attack_block(self) -> Bytecode:
        """Add the first operand into the top of the stack: `DUP2 ADD`."""
        return Op.DUP2 + Op.ADD

    def calldata_size(self) -> int:
        """Both 32-byte operands are passed as calldata."""
        return 64

    def transaction_data(self) -> bytes:
        """Return the deterministic calldata for the workload transaction."""
        return self.operand_a.to_bytes(32, "big") + self.operand_b.to_bytes(
            32, "big"
        )

    def oracle_value(self, iterations: int) -> int:
        """Return `b + iterations * a` modulo 2**256."""
        return (self.operand_b + iterations * self.operand_a) % WORD_MODULUS

    def wrapper_target_overhead(self, outer_calls: int) -> int:
        """The outer loop accumulates returned values with ADD."""
        return outer_calls


@dataclass(kw_only=True)
class KeccakWitnessGenerator(WitnessGenerator):
    """
    Fixed-count KECCAK256 workload with an independently computable result.

    Calldata carries the input bytes, which are copied to memory once. Every
    attack iteration hashes the same `len(input_bytes)` bytes at offset zero
    and adds the hash to the accumulator, producing
    `n * keccak256(input) (mod 2**256)` after `n` iterations.
    """

    input_bytes: bytes

    def __post_init__(self) -> None:
        """Validate the input size and that the hash binds the count."""
        if not 0 < len(self.input_bytes) <= 0xFFFF:
            raise ValueError(
                "input_bytes length must be in [1, 65535] so the attack "
                "block can address it with a single PUSH"
            )

    def build_setup(self) -> Bytecode:
        """Copy the calldata to memory and push the zero accumulator."""
        return Op.CALLDATACOPY(0, 0, Op.CALLDATASIZE) + Op.PUSH0

    def build_attack_block(self) -> Bytecode:
        """Hash the input and add it to the accumulator."""
        return push_int(len(self.input_bytes)) + Op.PUSH0 + Op.SHA3 + Op.ADD

    def calldata_size(self) -> int:
        """The whole input is passed as calldata."""
        return len(self.input_bytes)

    def transaction_data(self) -> bytes:
        """Return the deterministic calldata for the workload transaction."""
        return self.input_bytes

    def oracle_value(self, iterations: int) -> int:
        """Return `iterations * keccak256(input)` modulo 2**256."""
        digest = keccak256(self.input_bytes)
        hash_int = int.from_bytes(bytes(digest), "big")
        if hash_int == 0:
            raise ValueError(
                "keccak256 of the input is zero; choose a different input"
            )
        return (iterations * hash_int) % WORD_MODULUS
