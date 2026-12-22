from __future__ import annotations

from typing import TYPE_CHECKING

from ai_routing._compat import lazy_exports
from ai_routing.ledger.capabilities import (
    CAPABILITY_DEPENDENCIES,
    DIAGNOSTIC_CAPABILITIES,
    CapabilityEvaluation,
    CapabilityRegistry,
    CandidateVersion,
    MissingProofDiagnostic,
    ReleaseChangeResult,
    RevertVersionResult,
    VersionStatistics,
    dependent_dimensions,
    diagnose_missing_capability_proofs,
)
from ai_routing.ledger.client import LedgerClient
from ai_routing.ledger.cutover import (
    AuthorityStatus,
    CutoverAndOfflineEngine,
    CutoverResult,
    GuardedReserveResult,
    LocalSpendingDecision,
    MirroredObligation,
    MirrorObligationsResult,
    OfflineConsumeResult,
    OfflineConsumptionReceipt,
    OfflineReplayResult,
)
from ai_routing.ledger.errors import (
    HoldNotFoundError,
    HoldStateError,
    IdempotencyConflictError,
    LedgerError,
    LedgerHttpError,
    StaleSnapshotRevisionError,
    UnauthorizedError,
)
from ai_routing.ledger.holds import (
    ReservationEngine,
    effective_priority,
    rank_queued_requests,
)
from ai_routing.ledger.litellm import (
    FundingClassBucket,
    FundingClassLedgerSummary,
    GatewayReconciliationEngine,
    GatewayReconciliationResult,
    LiteLLMCallRequest,
    LiteLLMDispatchResult,
    LiteLLMGatewayEvent,
    LiteLLMPolicy,
    SimulatedProviderResponse,
    reconcile_receipt_records,
    summarize_funding_classes,
)
from ai_routing.ledger.readings import (
    OutsideDeltaRecord,
    PoolCapacityEvaluation,
    PoolReadingUpdate,
    ReadingIngestionResult,
    SubscriptionReadingsEngine,
    WindowCapacityState,
    evaluate_window_reading,
    parse_agy_reading,
    parse_claude_reading,
    parse_codex_reading,
    parse_native_reading,
)
from ai_routing.ledger.recovery import (
    HoldLifecycleEngine,
    HoldLookupResult,
    ReconciliationResult,
    SettlementResult,
    SweepResult,
    UsageAdjustment,
)
from ai_routing.ledger.server import LedgerHttpServer, is_loopback_host
from ai_routing.ledger.service import ResourceLedgerService
from ai_routing.ledger.store import LedgerStore, StoredCandidateVersion, StoredCatalogState
from ai_routing.ledger.usage_view import (
    CohortComparisonView,
    CrossProjectUsageView,
    GroupedUsageSummary,
    MetricDistributionView,
    PoolObligationView,
    PrivateExportPayload,
    ProtectedShareView,
    SeparatedCostView,
    UsageFilter,
    UsageViewEngine,
    WindowObligationView,
    assert_private_export_clean,
    render_turkish_usage_view,
)

__all__ = [
    "AuthorityStatus",
    "CAPABILITY_DEPENDENCIES",
    "DIAGNOSTIC_CAPABILITIES",
    "CapabilityEvaluation",
    "CapabilityRegistry",
    "CandidateVersion",
    "CohortComparisonView",
    "CrossProjectUsageView",
    "CutoverAndOfflineEngine",
    "CutoverResult",
    "FundingClassBucket",
    "FundingClassLedgerSummary",
    "GatewayReconciliationEngine",
    "GatewayReconciliationResult",
    "GroupedUsageSummary",
    "GuardedReserveResult",
    "HoldLifecycleEngine",
    "HoldLookupResult",
    "HoldNotFoundError",
    "HoldStateError",
    "IdempotencyConflictError",
    "LedgerClient",
    "LedgerError",
    "LedgerHttpError",
    "LedgerHttpServer",
    "LedgerStore",
    "LiteLLMAdapter",
    "LiteLLMCallRequest",
    "LiteLLMDispatchResult",
    "LiteLLMGatewayEvent",
    "LiteLLMPolicy",
    "LocalProjectSpendingGuard",
    "LocalSpendingDecision",
    "MetricDistributionView",
    "MirrorObligationsResult",
    "MirroredObligation",
    "MissingProofDiagnostic",
    "OfflineConsumeResult",
    "OfflineConsumptionReceipt",
    "OfflineReplayResult",
    "OfflineWorkerWallet",
    "OutsideDeltaRecord",
    "PoolCapacityEvaluation",
    "PoolObligationView",
    "PoolReadingUpdate",
    "PrivateExportPayload",
    "ProtectedShareView",
    "ReadingIngestionResult",
    "ReconciliationResult",
    "ReleaseChangeResult",
    "ReservationEngine",
    "ResourceLedgerService",
    "RevertVersionResult",
    "SeparatedCostView",
    "SettlementResult",
    "SimulatedProviderResponse",
    "StaleSnapshotRevisionError",
    "StoredCandidateVersion",
    "StoredCatalogState",
    "SubscriptionReadingsEngine",
    "SweepResult",
    "UnauthorizedError",
    "UsageAdjustment",
    "UsageFilter",
    "UsageViewEngine",
    "VersionStatistics",
    "WindowCapacityState",
    "WindowObligationView",
    "assert_private_export_clean",
    "dependent_dimensions",
    "diagnose_missing_capability_proofs",
    "effective_priority",
    "evaluate_window_reading",
    "is_loopback_host",
    "parse_agy_reading",
    "parse_claude_reading",
    "parse_codex_reading",
    "parse_native_reading",
    "rank_queued_requests",
    "reconcile_receipt_records",
    "render_turkish_usage_view",
    "summarize_funding_classes",
]


if TYPE_CHECKING:
    from ai_routing.offline.cutover import (
        LocalProjectSpendingGuard as LocalProjectSpendingGuard,
        OfflineWorkerWallet as OfflineWorkerWallet,
    )
    from ai_routing.offline.litellm import (
        LiteLLMAdapter as LiteLLMAdapter,
    )

__getattr__ = lazy_exports(
    cutover=(
        "LocalProjectSpendingGuard",
        "OfflineWorkerWallet",
    ),
    litellm=(
        "LiteLLMAdapter",
    ),
)
