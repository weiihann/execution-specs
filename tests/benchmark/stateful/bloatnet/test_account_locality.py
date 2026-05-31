"""
Account-zone locality sidecar — BALANCE read and value transfer across K accounts.

Targets are pre-deployed empty-code contracts (existing in basic-data with no
code), addressed by the stub prefix `account_target_<i>`. Each cell sweeps
K=LOCALITY_K accounts per block; K=10 leaves most reads warm, K=256 keeps every
touch cold → isolates the account-zone (basic-data) clustering effect.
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

ACCOUNT_STUB_PREFIX = "account_target_"

TABLE = 0
SCRATCH = 0x10000
NMEM = SCRATCH         # K
CTR = SCRATCH + 32     # iter counter

GAS_THRESHOLD = 100_000


def _load_accounts(pre: Alloc, address_stubs) -> list:
    if address_stubs is None:
        pytest.skip("account_locality requires --address-stubs (execute mode)")
    keys = address_stubs.extract_tokens(ACCOUNT_STUB_PREFIX)
    if not keys:
        pytest.skip(f"no stubs matched prefix '{ACCOUNT_STUB_PREFIX}'")
    keys = sorted(keys, key=lambda k: int(k[len(ACCOUNT_STUB_PREFIX):]))
    return [pre.deploy_contract(code=Bytecode(), stub=k) for k in keys]


def _locality_k() -> int:
    return int(os.environ.get("LOCALITY_K", "256"))


def _calldata(targets: list, K: int) -> bytes:
    """Calldata = K (uint256) || K addresses (32B each, left-padded)."""
    sel = targets[:K]
    return K.to_bytes(32, "big") + b"".join(bytes(a).rjust(32, b"\x00") for a in sel)


def _setup() -> Bytecode:
    return (
        Op.CALLDATACOPY(TABLE, 32, Op.SUB(Op.CALLDATASIZE, 32))
        + Op.MSTORE(NMEM, Op.CALLDATALOAD(0))  # K
        + Op.MSTORE(CTR, 0)
    )


def _target_addr() -> Bytecode:
    """table[(CTR mod K) * 32]; K is in NMEM."""
    return Op.MLOAD(Op.ADD(TABLE, Op.MUL(32, Op.MOD(Op.MLOAD(CTR), Op.MLOAD(NMEM)))))


def _balance_body() -> Bytecode:
    return Op.POP(Op.BALANCE(_target_addr())) + Op.MSTORE(CTR, Op.ADD(Op.MLOAD(CTR), 1))


def _transfer_body() -> Bytecode:
    """CALL(table[i%K], value=1, gas=2300, no calldata). 2300 = the CALL value-stipend;
    even if the callee had code, this leaves it nothing to do — pure account-zone touch."""
    return (
        Op.POP(
            Op.CALL(
                gas=2300,
                address=_target_addr(),
                value=1,
                args_offset=0,
                args_size=0,
                ret_offset=0,
                ret_size=0,
            )
        )
        + Op.MSTORE(CTR, Op.ADD(Op.MLOAD(CTR), 1))
    )


def _attack_code(iter_body: Bytecode) -> Bytecode:
    return _setup() + While(body=iter_body, condition=Op.GT(Op.GAS, GAS_THRESHOLD))


def _run(
    pre: Alloc,
    benchmark_test: BenchmarkTestFiller,
    address_stubs,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    fork: Fork,
    iter_body: Bytecode,
    fund_value: int = 0,
) -> None:
    K = _locality_k()
    targets = _load_accounts(pre, address_stubs)
    if len(targets) < K:
        pytest.skip(f"need at least K={K} account stubs, found {len(targets)}")
    calldata = _calldata(targets, K)
    attack = pre.deploy_contract(code=_attack_code(iter_body))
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
                gas_limit=gas_available,
                to=attack,
                sender=sender,
                data=calldata,
                value=fund_value,
            )
        )
        gas_remaining -= gas_available
    benchmark_test(pre=pre, blocks=[Block(txs=txs)], skip_gas_used_validation=True)


@pytest.mark.valid_from("Prague")
def test_account_balance_read(
    benchmark_test: BenchmarkTestFiller,
    pre: Alloc,
    fork: Fork,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    address_stubs,
) -> None:
    """BALANCE on K accounts; K=10 mostly warm, K=256 fully cold."""
    _run(pre, benchmark_test, address_stubs, gas_benchmark_value, tx_gas_limit, fork,
         _balance_body())


@pytest.mark.valid_from("Prague")
def test_account_transfer(
    benchmark_test: BenchmarkTestFiller,
    pre: Alloc,
    fork: Fork,
    gas_benchmark_value: int,
    tx_gas_limit: int,
    address_stubs,
) -> None:
    """Plain ETH transfer (value=1) to K accounts; touches basic-data only.

    Tx funds the attack with enough wei to cover all per-iter transfers across
    the gas budget (worst case ~1000 iter @ 9000 gas each → ~1k wei needed).
    """
    _run(pre, benchmark_test, address_stubs, gas_benchmark_value, tx_gas_limit, fork,
         _transfer_body(), fund_value=10**12)
