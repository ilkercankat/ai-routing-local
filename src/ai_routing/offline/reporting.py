from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from ai_routing.contracts.v1 import UsageReceipt
from ai_routing.ledger.reporting import (
    CohortKey,
    CohortReport,
    FundingCostTotals,
    LatencySummary,
    NON_DELIVERABLE_ATTRIBUTION_KINDS,
    RunTokenReport,
    TokenTotals,
    UsageAggregator,
    WorkUnitBreakdown,
    _is_run_overhead,
    _origin_work_unit_id,
    compute_distribution,
    deduplicate_receipts,
    format_micros,
    normalize_token_total,
)


class TokenReportEngine(UsageAggregator):
    def build_cohort_reports(
        self,
        receipts: Sequence[UsageReceipt],
        *,
        min_sample_size: int | None = None,
        scoring_basis_by_receipt: Mapping[str, str] | None = None,
    ) -> tuple[CohortReport, ...]:
        threshold = self._min_sample_size if min_sample_size is None else min_sample_size
        deduped, _ = deduplicate_receipts(receipts)

        grouped: dict[CohortKey, list[UsageReceipt]] = {}
        for receipt in deduped:
            basis = (
                scoring_basis_by_receipt.get(receipt.receipt_id, "default")
                if scoring_basis_by_receipt is not None
                else "default"
            )
            key = CohortKey(
                task_class=receipt.task_class,
                model_family=receipt.identity.model_family,
                resolved_release=receipt.identity.resolved_release or "unknown",
                harness=receipt.identity.harness,
                effort=receipt.identity.effort,
                role=receipt.role,
                scoring_basis=basis,
            )
            grouped.setdefault(key, []).append(receipt)

        reports: list[CohortReport] = []
        for key in sorted(grouped.keys(), key=lambda k: k.sort_key()):
            items = grouped[key]
            token_values: list[int | None] = [
                normalize_token_total(r.tokens)[0] for r in items
            ]
            token_dist = compute_distribution(token_values, min_sample_size=threshold)
            active_dist = compute_distribution(
                [r.latency.execution_ms for r in items], min_sample_size=threshold
            )
            e2e_dist = compute_distribution(
                [r.latency.end_to_end_ms for r in items], min_sample_size=threshold
            )
            first_dist = compute_distribution(
                [r.latency.first_response_ms for r in items], min_sample_size=threshold
            )
            queue_dist = compute_distribution(
                [r.latency.queue_ms for r in items], min_sample_size=threshold
            )
            accepted_count = sum(
                1 for r in items if r.outcome.strip().lower() in self._accepted_outcomes
            )
            reports.append(
                CohortReport(
                    cohort=key,
                    tokens=token_dist,
                    active_latency_ms=active_dist,
                    end_to_end_latency_ms=e2e_dist,
                    first_response_latency_ms=first_dist,
                    queue_latency_ms=queue_dist,
                    token_totals=self.aggregate_tokens(items),
                    cost=self.aggregate_cost(items),
                    accepted_count=accepted_count,
                    sample_count=len(items),
                    insufficient_data=token_dist.insufficient_data,
                )
            )
        return tuple(reports)

    def _is_work_unit_accepted(
        self,
        work_unit_id: str,
        unit_receipts: Sequence[UsageReceipt],
        accepted_work_unit_ids: Collection[str] | None,
    ) -> bool:
        if accepted_work_unit_ids is not None:
            return work_unit_id in accepted_work_unit_ids
        for receipt in unit_receipts:
            kind = receipt.attribution_kind.strip().lower()
            if kind in NON_DELIVERABLE_ATTRIBUTION_KINDS:
                continue
            if receipt.outcome.strip().lower() in self._accepted_outcomes:
                return True
        return False

    def build_run_report(
        self,
        receipts: Sequence[UsageReceipt],
        *,
        run_id: str | None = None,
        accepted_work_unit_ids: Collection[str] | None = None,
        scoring_basis_by_receipt: Mapping[str, str] | None = None,
        include_overhead_in_cohorts: bool = False,
    ) -> RunTokenReport:
        scoped = (
            [r for r in receipts if r.run_id == run_id]
            if run_id is not None
            else list(receipts)
        )
        deduped, duplicate_count = deduplicate_receipts(scoped)

        resolved_run_id = run_id
        if resolved_run_id is None:
            distinct_runs = sorted({r.run_id for r in deduped})
            if len(distinct_runs) == 1:
                resolved_run_id = distinct_runs[0]
            elif not distinct_runs:
                resolved_run_id = "unknown"
            else:
                resolved_run_id = "all"

        direct_receipts: list[UsageReceipt] = []
        overhead_receipts: list[UsageReceipt] = []
        by_work_unit: dict[str, list[UsageReceipt]] = {}

        for receipt in deduped:
            if _is_run_overhead(receipt):
                overhead_receipts.append(receipt)
            else:
                direct_receipts.append(receipt)
                wu_id = _origin_work_unit_id(receipt)
                by_work_unit.setdefault(wu_id, []).append(receipt)

        work_unit_breakdowns: list[WorkUnitBreakdown] = []
        for wu_id in sorted(by_work_unit.keys()):
            unit_receipts = by_work_unit[wu_id]
            by_kind: dict[str, list[UsageReceipt]] = {}
            for receipt in unit_receipts:
                by_kind.setdefault(receipt.attribution_kind, []).append(receipt)

            tokens_by_kind = {
                kind: self.aggregate_tokens(items) for kind, items in sorted(by_kind.items())
            }
            counts_by_kind = {kind: len(items) for kind, items in sorted(by_kind.items())}
            outcomes = tuple(dict.fromkeys(r.outcome for r in unit_receipts))
            accepted = self._is_work_unit_accepted(wu_id, unit_receipts, accepted_work_unit_ids)

            work_unit_breakdowns.append(
                WorkUnitBreakdown(
                    work_unit_id=wu_id,
                    accepted=accepted,
                    outcomes=outcomes,
                    receipt_count=len(unit_receipts),
                    tokens=self.aggregate_tokens(unit_receipts),
                    tokens_by_attribution_kind=tokens_by_kind,
                    receipt_counts_by_attribution_kind=counts_by_kind,
                    latency=self.aggregate_latency(unit_receipts),
                    cost=self.aggregate_cost(unit_receipts),
                    receipt_ids=tuple(r.receipt_id for r in unit_receipts),
                )
            )

        direct_tokens = self.aggregate_tokens(direct_receipts)
        overhead_tokens = self.aggregate_tokens(overhead_receipts)
        total_tokens = self.aggregate_tokens(deduped)

        accepted_count = sum(1 for wu in work_unit_breakdowns if wu.accepted)
        unaccepted_count = len(work_unit_breakdowns) - accepted_count

        total_per_accepted: float | None = None
        direct_per_accepted: float | None = None
        if accepted_count > 0:
            if total_tokens.total_tokens is not None:
                total_per_accepted = total_tokens.total_tokens / accepted_count
            if direct_tokens.total_tokens is not None:
                direct_per_accepted = direct_tokens.total_tokens / accepted_count

        cohort_source = deduped if include_overhead_in_cohorts else tuple(direct_receipts)
        cohorts = self.build_cohort_reports(
            cohort_source,
            scoring_basis_by_receipt=scoring_basis_by_receipt,
        )

        return RunTokenReport(
            run_id=resolved_run_id,
            project_ids=tuple(sorted({r.project_id for r in deduped})),
            total_receipt_count=len(scoped),
            deduplicated_receipt_count=len(deduped),
            duplicate_receipt_count=duplicate_count,
            work_units=tuple(work_unit_breakdowns),
            direct_tokens=direct_tokens,
            run_overhead_tokens=overhead_tokens,
            total_tokens=total_tokens,
            direct_latency=self.aggregate_latency(direct_receipts),
            run_overhead_latency=self.aggregate_latency(overhead_receipts),
            total_latency=self.aggregate_latency(deduped),
            direct_cost=self.aggregate_cost(direct_receipts),
            run_overhead_cost=self.aggregate_cost(overhead_receipts),
            total_cost=self.aggregate_cost(deduped),
            work_unit_count=len(work_unit_breakdowns),
            accepted_ticket_count=accepted_count,
            unaccepted_ticket_count=unaccepted_count,
            total_run_tokens_per_accepted_ticket=total_per_accepted,
            direct_tokens_per_accepted_ticket=direct_per_accepted,
            cohorts=cohorts,
        )


def _fmt_opt_int(value: int | None, suffix: str = "") -> str:
    if value is None:
        return "bilinmiyor"
    return f"{value}{suffix}"


def _fmt_opt_float(value: float | None, decimals: int = 1) -> str:
    if value is None:
        return "bilinmiyor"
    return f"{value:.{decimals}f}"


def _fmt_coverage(ratio: float) -> str:
    return f"%{ratio * 100.0:.1f}"


def _token_flags(tokens: TokenTotals) -> str:
    flags: list[str] = []
    if tokens.is_estimate:
        flags.append("tahmin")
    if tokens.partial_coverage:
        flags.append("kısmi kapsam")
    if not flags:
        return ""
    return f" [{', '.join(flags)}]"


def _format_token_line(label: str, tokens: TokenTotals) -> str:
    if tokens.receipt_count == 0:
        return f"- {label}: 0 fiş (kayıt yok)"
    return (
        f"- {label}: toplam={_fmt_opt_int(tokens.total_tokens)} "
        f"(girdi={_fmt_opt_int(tokens.input_tokens)}, "
        f"çıktı={_fmt_opt_int(tokens.output_tokens)}, "
        f"önbellek_okuma={_fmt_opt_int(tokens.cache_read_tokens)}, "
        f"önbellek_yazma={_fmt_opt_int(tokens.cache_write_tokens)}, "
        f"akıl_yürütme={_fmt_opt_int(tokens.reasoning_tokens)}, "
        f"bildirilen_toplam={_fmt_opt_int(tokens.reported_total)}) | "
        f"fiş={tokens.known_total_count}/{tokens.receipt_count} "
        f"kapsam={_fmt_coverage(tokens.coverage_ratio)}"
        f"{_token_flags(tokens)}"
    )


def _format_latency_line(label: str, latency: LatencySummary) -> str:
    if latency.receipt_count == 0:
        return f"- {label}: kayıt yok"
    partial_tag = " [kısmi kapsam]" if latency.partial_coverage else ""
    return (
        f"- {label}: Aktif süre={_fmt_opt_int(latency.active_ms, ' ms')}, "
        f"Uçtan uca süre={_fmt_opt_int(latency.end_to_end_ms, ' ms')}, "
        f"Kuyruk={_fmt_opt_int(latency.queue_ms, ' ms')}, "
        f"İlk yanıt={_fmt_opt_int(latency.first_response_ms, ' ms')}{partial_tag}"
    )


def _format_currency_map(currencies: Mapping[str, int]) -> str:
    if not currencies:
        return "kayıt yok"
    return ", ".join(format_micros(amount, cur) for cur, amount in sorted(currencies.items()))


def _format_cost_lines(cost: FundingCostTotals) -> list[str]:
    class_labels = (
        ("subscription", "Abonelik"),
        ("cash_spend", "Gerçek nakit harcama"),
        ("included_credits", "Dahil kredi"),
        ("free_allowance", "Ücretsiz hak"),
    )
    lines: list[str] = []
    for key, label in class_labels:
        currencies = cost.by_funding_class.get(key, {})
        unknown = cost.unknown_amount_counts.get(key, 0)
        if not currencies and unknown == 0 and key in {"included_credits", "free_allowance"}:
            continue
        unknown_note = f" (bilinmeyen tutar: {unknown} fiş)" if unknown > 0 else ""
        lines.append(f"- {label}: {_format_currency_map(currencies)}{unknown_note}")
    api_note = (
        f" (bilinmeyen: {cost.unknown_api_equivalent_count} fiş)"
        if cost.unknown_api_equivalent_count > 0
        else ""
    )
    lines.append(
        f"- Varsayımsal API eşdeğeri (fatura dışı): "
        f"{_format_currency_map(cost.hypothetical_api_equivalent_by_currency)}{api_note}"
    )
    if cost.tariff_revisions:
        lines.append(f"- Tarife revizyonları: {', '.join(cost.tariff_revisions)}")
    return lines


def _format_ratio(value: float | None, accepted_count: int) -> str:
    if value is None:
        if accepted_count == 0:
            return "tanımsız (kabul edilen iş yok)"
        return "tanımsız (toplam token bilinmiyor)"
    return f"{value:.1f}"


def render_turkish_report(report: RunTokenReport) -> str:
    lines: list[str] = [
        f"Kabul Edilen İş Token Raporu — Koşu: {report.run_id}",
        f"Projeler: {', '.join(report.project_ids) if report.project_ids else 'yok'}",
        (
            f"Fişler: {report.deduplicated_receipt_count} tekil "
            f"(içe aktarılan: {report.total_receipt_count}, "
            f"yinelenen elenen: {report.duplicate_receipt_count})"
        ),
        "",
        "## Token Özeti",
        _format_token_line("Doğrudan iş tüketimi", report.direct_tokens),
        _format_token_line("Paylaşılan koşu ek yükü (run_overhead)", report.run_overhead_tokens),
        _format_token_line("Toplam koşu tüketimi", report.total_tokens),
        (
            f"- İş birimleri: {report.accepted_ticket_count} kabul edilen / "
            f"{report.work_unit_count} toplam "
            f"(kabul edilmeyen: {report.unaccepted_ticket_count})"
        ),
        (
            "- Kabul edilen iş başına toplam koşu tokeni: "
            f"{_format_ratio(report.total_run_tokens_per_accepted_ticket, report.accepted_ticket_count)}"
        ),
        (
            "- Kabul edilen iş başına doğrudan token: "
            f"{_format_ratio(report.direct_tokens_per_accepted_ticket, report.accepted_ticket_count)}"
        ),
        "",
        "## Süre Özeti",
        _format_latency_line("Doğrudan işler", report.direct_latency),
        _format_latency_line("Paylaşılan koşu ek yükü", report.run_overhead_latency),
        _format_latency_line("Toplam koşu", report.total_latency),
        "",
        "## Maliyet Özeti (Fonlama Sınıfları Ayrık)",
        *_format_cost_lines(report.total_cost),
        "",
        "## İş Birimi Dökümü",
    ]

    if not report.work_units:
        lines.append("- İş birimi kaydı yok")
    else:
        for wu in report.work_units:
            status = "kabul edildi" if wu.accepted else "kabul edilmedi"
            kinds = ", ".join(
                f"{kind}={cnt}"
                for kind, cnt in sorted(wu.receipt_counts_by_attribution_kind.items())
            )
            lines.append(
                f"- {wu.work_unit_id} [{status}] | fiş={wu.receipt_count} ({kinds}) | "
                f"token={_fmt_opt_int(wu.tokens.total_tokens)}{_token_flags(wu.tokens)} | "
                f"Aktif süre={_fmt_opt_int(wu.latency.active_ms, ' ms')}, "
                f"Uçtan uca süre={_fmt_opt_int(wu.latency.end_to_end_ms, ' ms')}"
            )

    lines.append("")
    lines.append("## Kohort Dağılımları")
    if not report.cohorts:
        lines.append("- Kohort verisi yok")
    else:
        for cohort in report.cohorts:
            stats = cohort.tokens
            warn = (
                f" [yetersiz veri: en az {stats.min_sample_size} bilinen örneklem gerekli]"
                if cohort.insufficient_data
                else ""
            )
            lines.append(
                f"- {cohort.cohort.label()} | "
                f"örneklem={stats.known_count}/{stats.sample_count}, "
                f"kapsam={_fmt_coverage(stats.coverage_ratio)}, "
                f"ortalama={_fmt_opt_float(stats.mean)}, "
                f"medyan={_fmt_opt_float(stats.median)}, "
                f"P90={_fmt_opt_float(stats.p90)}, "
                f"P95={_fmt_opt_float(stats.p95)}{warn}"
            )

    return "\n".join(lines)
