from __future__ import annotations

from ai_routing.contracts.v1 import ContractError


class LedgerError(Exception):
    pass


class UnauthorizedError(LedgerError):
    pass


class IdempotencyConflictError(LedgerError, ContractError):
    pass


class HoldNotFoundError(LedgerError, ContractError):
    pass


class HoldStateError(LedgerError, ContractError):
    pass


class StaleSnapshotRevisionError(LedgerError, ContractError):
    pass


class LedgerHttpError(LedgerError):
    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
