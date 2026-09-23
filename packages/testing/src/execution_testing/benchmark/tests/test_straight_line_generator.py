"""Guard fixed-count calibration generation boundaries.

The calibration benchmark fixtures exercise actual EVM execution, including
operand order and storage/log witnesses. These unit tests cover rejected
requests; they do not simulate an alternative EVM or pin bytecode layouts.
"""

import pytest

from execution_testing.benchmark.witness import StraightLineWitnessGenerator
from execution_testing.cli.pytest_commands.plugins.filler.pre_alloc import (
    Alloc,
)
from execution_testing.cli.pytest_commands.plugins.shared.pre_alloc import (
    AllocFlags,
)
from execution_testing.forks import Osaka
from execution_testing.vm import Bytecode, Op


def test_exact_count_does_not_require_wrapper_granularity() -> None:
    generator = StraightLineWitnessGenerator(fixed_opcode_count=0.253)
    assert generator.requested_opcode_count() == 253


def test_missing_fixed_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="fixed opcode count"):
        StraightLineWitnessGenerator().requested_opcode_count()


def test_negative_fixed_count_is_rejected() -> None:
    generator = StraightLineWitnessGenerator(fixed_opcode_count=-0.001)
    with pytest.raises(ValueError, match="non-negative"):
        generator.requested_opcode_count()


def test_gas_exhaustion_mode_is_rejected() -> None:
    pre = Alloc(flags=AllocFlags.MUTABLE, fork=Osaka)
    with pytest.raises(RuntimeError, match="fixed-opcode-count"):
        StraightLineWitnessGenerator().deploy_contracts(pre=pre, fork=Osaka)


def test_oversized_straight_line_body_is_rejected() -> None:
    pre = Alloc(flags=AllocFlags.MUTABLE, fork=Osaka)
    generator = StraightLineWitnessGenerator(
        setup=Op.PUSH0,
        attack_block=Op.ISZERO,
        cleanup=Op.POP,
        fixed_opcode_count=30,
    )
    with pytest.raises(ValueError, match="code size"):
        generator.deploy_fix_count_contracts(pre=pre, fork=Osaka)


def test_empty_attack_cannot_claim_positive_work() -> None:
    pre = Alloc(flags=AllocFlags.MUTABLE, fork=Osaka)
    generator = StraightLineWitnessGenerator(
        attack_block=Bytecode(), fixed_opcode_count=0.25
    )
    with pytest.raises(ValueError, match="must not be empty"):
        generator.deploy_fix_count_contracts(pre=pre, fork=Osaka)
