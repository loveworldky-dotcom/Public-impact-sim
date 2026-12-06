"""Empirical priors from 3,091 local-government regulatory reform proposals.

Every number in this module is transcribed from the reported tables and text of a
doctoral dissertation that analysed the full population of regulatory reform
proposals submitted by Korean local governments and reviewed by central
ministries in 2019-2021:

    이기영 (2026). 상향식 규제개혁 거버넌스에 관한 연구: 지방자치단체의
    규제개혁을 중심으로 [Doctoral dissertation, Seoul National University].
    Chapter 3, [표3-2], [표3-3], [표3-5], [표3-7]. N = 3,091.

The dissertation re-analyses an administrative dataset produced for a 2022
Ministry of the Interior and Safety research contract (published on PRISM).  The
unit of analysis is a proposal (건의과제), not a person; the data carry no
personal identifiers.  Only aggregate statistics are reproduced here -- no
row-level records, no proposal texts and no institution-level identifiers beyond
what the published tables already name.

Transcription rules
-------------------
* A count and a rate printed in the source are both stored as printed; a
  ``__post_init__`` check confirms that they agree to rounding.
* Where the source prints only a rate, ``accepted`` is marked ``derived=True``
  and equals ``round(count * rate)``.  Such a count is never presented as a
  reported count.
* Where a source table is truncated ("이하생략"), the remaining cases are kept as
  one explicit ``residual`` row reconciled against the printed totals instead of
  being spread over the named categories.
* The outcome distribution printed in the source names categories that add up to
  3,017 of 3,091 cases; the 74 unlabelled cases are kept as a separate
  ``unassigned`` row rather than redistributed.
* Odds ratios and significance levels in :class:`EffectEstimate` are transcribed
  as printed, including p-values the source gives as an inequality ("<.001").
  A non-significant coefficient is kept as non-significant rather than dropped.

This module is data plus priors.  It contains no simulation logic: the priors it
builds are consumed by :mod:`policy_impact_sim.models` and
:mod:`policy_impact_sim.simulator`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import AcceptancePrior, beta

__all__ = [
    "CategoryStat",
    "EmpiricalGroup",
    "EmpiricalBaseline",
    "TrackDefinition",
    "EffectEstimate",
    "JointTest",
    "EMPIRICAL_BASELINE",
    "EMPIRICAL_TRACKS",
    "empirical_baseline",
    "empirical_track",
    "outcome_mix",
    "acceptance_prior",
    "prior_from_counts",
    "baseline_summary",
]

SOURCE_CITATION = (
    "이기영 (2026). 상향식 규제개혁 거버넌스에 관한 연구: 지방자치단체의 규제개혁을 "
    "중심으로 [박사학위논문, 서울대학교 행정대학원]. 제3장 [표3-2]·[표3-3]·[표3-5]·[표3-7]."
)

SOURCE_NOTE_EN = (
    "Lee, K. (2026). Bottom-up regulatory reform governance: Regulatory reform in "
    "local governments [Doctoral dissertation, Seoul National University], Ch. 3. "
    "Census of 3,091 proposals submitted by 17 metropolitan and provincial "
    "governments to 56 central government bodies, 2019-2021."
)


# ---------------------------------------------------------------------------
# one reported cell
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CategoryStat:
    """One row of a reported cross-table: a count, an acceptance count and a rate."""

    key: str
    label: str
    label_ko: str
    count: int
    accepted: int | None = None
    rate: float | None = None
    share_of_sample: float | None = None
    derived: bool = False
    residual: bool = False
    note: str = ""

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError(f"{self.key}: count must be >= 0")
        if self.accepted is not None:
            if not 0 <= self.accepted <= self.count:
                raise ValueError(f"{self.key}: accepted must lie in [0, count]")
        if self.rate is not None and not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"{self.key}: rate must lie in [0, 1]")
        if self.share_of_sample is not None and not 0.0 <= self.share_of_sample <= 1.0:
            raise ValueError(f"{self.key}: share_of_sample must lie in [0, 1]")
        if self.accepted is not None and self.rate is not None and self.count:
            measured = self.accepted / self.count
            if abs(measured - self.rate) > 1e-4:
                raise ValueError(
                    f"{self.key}: reported rate {self.rate:.4f} disagrees with "
                    f"{self.accepted}/{self.count} = {measured:.4f}"
                )

    @property
    def rejected(self) -> int:
        if self.accepted is None:
            raise ValueError(f"{self.key}: acceptance count is not available")
        return self.count - self.accepted

    @property
    def acceptance_rate(self) -> float:
        """Acceptance rate: reported, or computed from the counts."""
        if self.rate is not None:
            return self.rate
        if self.accepted is not None and self.count:
            return self.accepted / self.count
        raise ValueError(f"{self.key}: no acceptance rate available")

    @property
    def share(self) -> float:
        """Share of the whole sample, as printed for a distribution row."""
        if self.share_of_sample is None:
            raise ValueError(f"{self.key}: no sample share recorded")
        return self.share_of_sample

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "label_ko": self.label_ko,
            "count": self.count,
            "accepted": self.accepted,
            "rate": None if self.rate is None else round(self.rate, 6),
            "share_of_sample": (
                None if self.share_of_sample is None else round(self.share_of_sample, 6)
            ),
            "derived": self.derived,
            "residual": self.residual,
        }


@dataclass(frozen=True)
class EmpiricalGroup:
    """A reported cross-table, optionally with a reconciled residual row."""

    key: str
    label: str
    label_ko: str
    rows: tuple[CategoryStat, ...]
    residual: CategoryStat | None = None

    @property
    def all_rows(self) -> tuple[CategoryStat, ...]:
        return self.rows + ((self.residual,) if self.residual else ())

    @property
    def total(self) -> int:
        return sum(row.count for row in self.all_rows)

    @property
    def accepted_total(self) -> int:
        return sum(row.accepted or 0 for row in self.all_rows)

    def row(self, key: str) -> CategoryStat:
        for row in self.all_rows:
            if row.key == key:
                return row
        raise KeyError(f"{self.key}: no row {key!r}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "label_ko": self.label_ko,
            "rows": [row.as_dict() for row in self.all_rows],
            "total": self.total,
        }


@dataclass(frozen=True)
class EffectEstimate:
    """One reported logistic-regression coefficient, as an odds ratio."""

    model: str
    outcome_key: str
    label: str
    label_ko: str
    reference: str
    reference_ko: str
    odds_ratio: float
    p_text: str
    significant: bool
    note: str = ""

    def __post_init__(self) -> None:
        if self.odds_ratio <= 0:
            raise ValueError(f"{self.outcome_key}: odds ratio must be positive")

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "key": self.outcome_key,
            "label": self.label,
            "label_ko": self.label_ko,
            "reference": self.reference,
            "reference_ko": self.reference_ko,
            "odds_ratio": self.odds_ratio,
            "p": self.p_text,
            "significant": self.significant,
            "note": self.note,
        }


@dataclass(frozen=True)
class JointTest:
    """A reported Wald joint test for one group of explanatory variables."""

    model: str
    term: str
    term_ko: str
    chi_square: float
    df: int
    p_text: str
    significant: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "term": self.term,
            "term_ko": self.term_ko,
            "chi_square": self.chi_square,
            "df": self.df,
            "p": self.p_text,
            "significant": self.significant,
        }


@dataclass(frozen=True)
class TrackDefinition:
    """A way of grouping legal forms into one reform route.

    The three tracks exist because a proposal that asks for a statute change
    faces a different decision route from one that asks a ministry to amend its
    own notice.  The grouping is by legal form only; the source does not
    cross-tabulate rejection reasons by legal form, so the rejection mix is
    pooled (see :func:`outcome_mix`).
    """

    key: str
    label: str
    label_ko: str
    legal_forms: tuple[str, ...]
    description: str


# ---------------------------------------------------------------------------
# the 3,091-case baseline
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EmpiricalBaseline:
    """Empirical priors from the 3,091-proposal population."""

    key: str
    label: str
    label_ko: str
    sample_size: int
    accepted_total: int
    period: str
    outcomes: EmpiricalGroup
    legal_forms: EmpiricalGroup
    tiers: EmpiricalGroup
    years: EmpiricalGroup
    regions: EmpiricalGroup
    ministries: EmpiricalGroup
    policy_areas: EmpiricalGroup
    regulatory_politics: EmpiricalGroup
    findings: tuple[str, ...] = ()
    caveats: tuple[str, ...] = ()
    citation: str = SOURCE_CITATION
    citation_en: str = SOURCE_NOTE_EN
    logit_effects: tuple[EffectEstimate, ...] = ()
    joint_tests: tuple[JointTest, ...] = ()
    model_fit: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.sample_size <= 0:
            raise ValueError("sample_size must be positive")
        if not 0 < self.accepted_total < self.sample_size:
            raise ValueError("accepted_total must lie strictly inside the sample")
        groups = (
            self.outcomes,
            self.legal_forms,
            self.tiers,
            self.years,
            self.regions,
            self.ministries,
            self.policy_areas,
            self.regulatory_politics,
        )
        for group in groups:
            if group.total != self.sample_size:
                raise ValueError(
                    f"{group.key}: rows sum to {group.total:,}, "
                    f"expected {self.sample_size:,}"
                )
            if group.accepted_total != self.accepted_total:
                raise ValueError(
                    f"{group.key}: accepted rows sum to {group.accepted_total:,}, "
                    f"expected {self.accepted_total:,}"
                )
        non_accept = sum(
            row.count for row in self.outcomes.all_rows if row.key != "accepted"
        )
        if non_accept + self.accepted_total != self.sample_size:
            raise ValueError("outcome distribution does not partition the sample")

    # -- descriptive ----------------------------------------------------
    @property
    def acceptance_rate(self) -> float:
        return self.accepted_total / self.sample_size

    @property
    def total_rejected(self) -> int:
        return self.sample_size - self.accepted_total

    def outcome(self, key: str) -> CategoryStat:
        return self.outcomes.row(key)

    def group(self, key: str) -> EmpiricalGroup:
        for group in (
            self.outcomes,
            self.legal_forms,
            self.tiers,
            self.years,
            self.regions,
            self.ministries,
            self.policy_areas,
            self.regulatory_politics,
        ):
            if group.key == key:
                return group
        raise KeyError(f"no empirical group {key!r}")

    def track_stat(self, track: TrackDefinition) -> CategoryStat:
        """Aggregate the reported legal-form rows that make up ``track``."""
        rows = [self.legal_forms.row(form) for form in track.legal_forms]
        count = sum(row.count for row in rows)
        accepted = sum(row.accepted or 0 for row in rows)
        return CategoryStat(
            key=track.key,
            label=track.label,
            label_ko=track.label_ko,
            count=count,
            accepted=accepted,
            note="sum of reported legal-form rows: " + ", ".join(track.legal_forms),
        )

    def track_prior(self, track: TrackDefinition, prior_strength: float = 2.0) -> AcceptancePrior:
        """Beta prior over the acceptance probability of ``track``."""
        stat = self.track_stat(track)
        return _prior_from_stat(stat, prior_strength, source=self.citation)

    def baseline_prior(self, prior_strength: float = 2.0) -> AcceptancePrior:
        """Pooled prior over all 3,091 proposals."""
        stat = CategoryStat(
            key=self.key,
            label="All 3,091 proposals",
            label_ko="전체 3,091건",
            count=self.sample_size,
            accepted=self.accepted_total,
        )
        return _prior_from_stat(stat, prior_strength, source=self.citation)

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "label_ko": self.label_ko,
            "sample_size": self.sample_size,
            "accepted_total": self.accepted_total,
            "acceptance_rate": round(self.acceptance_rate, 6),
            "period": self.period,
            "citation": self.citation,
            "citation_en": self.citation_en,
            "outcomes": self.outcomes.as_dict(),
            "legal_forms": self.legal_forms.as_dict(),
            "tiers": self.tiers.as_dict(),
            "years": self.years.as_dict(),
            "regions": self.regions.as_dict(),
            "ministries": self.ministries.as_dict(),
            "policy_areas": self.policy_areas.as_dict(),
            "regulatory_politics": self.regulatory_politics.as_dict(),
            "findings": list(self.findings),
            "caveats": list(self.caveats),
            "logit_effects": [effect.as_dict() for effect in self.logit_effects],
            "joint_tests": [test.as_dict() for test in self.joint_tests],
            "model_fit": dict(self.model_fit),
        }


# ---------------------------------------------------------------------------
# priors
# ---------------------------------------------------------------------------
def _prior_from_stat(
    stat: CategoryStat, prior_strength: float, *, source: str
) -> AcceptancePrior:
    """Build a Beta prior whose mean is the reported rate.

    When a subset accepted some but not all of its proposals, the prior mean is
    exactly the reported ratio and its concentration is the subset size (plus
    ``prior_strength``), so the prior's spread reflects how many cases stand
    behind the number.  A subset that accepted none or all of its proposals would
    give a degenerate beta, so a symmetric pseudo-count of ``prior_strength`` is
    added in that case -- a documented smoothing, not a reported figure.
    """
    accepted = stat.accepted
    if accepted is None:
        raise ValueError(f"{stat.key}: acceptance count is not available")
    half = prior_strength / 2.0
    if 0 < accepted < stat.count:
        mean = accepted / stat.count
        concentration = stat.count + prior_strength
        alpha = mean * concentration
        beta_count = concentration - alpha
    else:
        alpha = accepted + half
        beta_count = stat.rejected + half
        concentration = alpha + beta_count
        mean = alpha / concentration
    return AcceptancePrior(
        probability=beta(mean, concentration),
        outcome_mix=outcome_mix(),
        source=source,
        note=(
            f"N={stat.count:,}, accepted={accepted:,} "
            f"({accepted / stat.count * 100:.2f}%), Beta({alpha:.1f}, {beta_count:.1f})"
        ),
    )


def outcome_mix(baseline: EmpiricalBaseline | None = None) -> tuple[tuple[str, float], ...]:
    """Rejection-type mix, conditional on a proposal *not* being accepted.

    Used to decompose the risk of one track into 반려(수용곤란), 지연(중장기검토),
    기시행, 대안제시 and 회신미확인.  The source does not cross-tabulate these
    with legal form, so the pooled mix is applied to every track and the report
    labels the resulting figures as an allocation, not as a measured rate.
    """
    baseline = baseline or EMPIRICAL_BASELINE
    rows = [row for row in baseline.outcomes.all_rows if row.key != "accepted"]
    total = sum(row.count for row in rows)
    return tuple((row.key, row.count / total) for row in rows)


# ---------------------------------------------------------------------------
# legal-form tracks
# ---------------------------------------------------------------------------
EMPIRICAL_TRACKS: tuple[TrackDefinition, ...] = (
    TrackDefinition(
        key="statute",
        label="Statute amendment (법률)",
        label_ko="법률 개정",
        legal_forms=("law",),
        description=(
            "Requires a National Assembly vote. The highest procedural hurdle in "
            "the dataset and, descriptively, the lowest acceptance rate."
        ),
    ),
    TrackDefinition(
        key="subordinate_statute",
        label="Decree or ministerial rule (시행령·시행규칙)",
        label_ko="시행령·시행규칙 개정",
        legal_forms=("decree", "ministry_rule"),
        description=(
            "Requires legislative-review screening and a Cabinet meeting for a "
            "decree, or ministerial approval for a ministry rule."
        ),
    ),
    TrackDefinition(
        key="administrative_rule",
        label="Administrative rule or procedure (훈령·고시·예규·지침)",
        label_ko="행정규칙·절차 간소화",
        legal_forms=("directive",),
        description=(
            "Amendable by the ministry's own decision: notices, directives, "
            "examples and guidance -- the 'procedure simplification' route."
        ),
    ),
)


# ---------------------------------------------------------------------------
# the data
# ---------------------------------------------------------------------------
EMPIRICAL_BASELINE = EmpiricalBaseline(
    key="empirical_3091",
    label="3,091 local-government regulatory reform proposals (2019-2021)",
    label_ko="2019~2021년 지방자치단체 규제개선 건의과제 3,091건",
    sample_size=3091,
    accepted_total=410,
    period="2019-2021",
    outcomes=EmpiricalGroup(
        key="outcomes",
        label="Final review outcome",
        label_ko="최종 검토 결과",
        rows=(
            CategoryStat(
                "accepted",
                "Accepted (accepted, partly accepted, conditional or revised)",
                "수용류(수용·일부수용·조건부수용·수정수용)",
                410,
                accepted=410,
                share_of_sample=0.1326,
                note="The dissertation reports 410 cases, 13.26%.",
            ),
            CategoryStat(
                "rejected_hard",
                "Not acceptable (수용곤란)",
                "수용곤란",
                1534,
                share_of_sample=0.4963,
                note="1,534 cases; the dissertation prints 49.6%.",
            ),
            CategoryStat(
                "already_in_force",
                "Already in force or duplicate (기시행)",
                "기시행(중복과제)",
                377,
                share_of_sample=0.1220,
                note="377 cases; the dissertation prints 12.2%.",
            ),
            CategoryStat(
                "delayed",
                "Referred to medium/long-term review (중장기검토)",
                "중장기검토",
                347,
                share_of_sample=0.1123,
                note="347 cases; the dissertation prints 11.2%.",
            ),
            CategoryStat(
                "alternative",
                "Alternative proposed (대안제시)",
                "대안제시",
                85,
                share_of_sample=0.0275,
            ),
            CategoryStat(
                "no_reply",
                "No review opinion identified (회신미확인)",
                "회신 미확인",
                264,
                share_of_sample=0.0854,
                note="264 cases; coded as not accepted in the dissertation.",
            ),
            CategoryStat(
                "unassigned",
                "Not assigned to a named category",
                "미분류(원문 미기재)",
                74,
                share_of_sample=0.0239,
                residual=True,
                note=(
                    "The categories printed in the source add up to 3,017 cases; "
                    "the remaining 74 (2.39%) are kept here instead of being "
                    "redistributed."
                ),
            ),
        ),
    ),
    legal_forms=EmpiricalGroup(
        key="legal_forms",
        label="Legal form the proposal asks to change",
        label_ko="법령 형식(규제수준)",
        rows=(
            CategoryStat("law", "Statute (법률)", "법률", 1131, 143, 0.1264),
            CategoryStat("decree", "Presidential decree (시행령)", "시행령", 841, 108, 0.1284),
            CategoryStat(
                "ministry_rule", "Ministerial rule (시행규칙)", "시행규칙", 577, 86, 0.1490
            ),
            CategoryStat(
                "directive",
                "Directive or lower (훈령 이하: 고시·훈령·예규·지침)",
                "훈령 이하",
                428,
                61,
                0.1425,
            ),
            CategoryStat(
                "other",
                "Other (기타: 조례·미기재 등)",
                "기타",
                114,
                12,
                0.1053,
                note="Ordinances (2) and missing entries (24) plus other forms.",
            ),
        ),
    ),
    tiers=EmpiricalGroup(
        key="tiers",
        label="Who submitted the proposal",
        label_ko="제안 주체 층위",
        rows=(
            CategoryStat("metropolitan", "Metropolitan government (광역)", "광역", 523, 83, 0.1587),
            CategoryStat(
                "basic", "Basic local government (기초)", "기초", 2568, 327, 0.1273
            ),
        ),
    ),
    years=EmpiricalGroup(
        key="years",
        label="Year submitted",
        label_ko="제출 연도",
        rows=(
            CategoryStat("2019", "2019", "2019년", 650, 92, 0.1415),
            CategoryStat("2020", "2020", "2020년", 1271, 185, 0.1456),
            CategoryStat("2021", "2021", "2021년", 1170, 133, 0.1137),
        ),
    ),
    regions=EmpiricalGroup(
        key="regions",
        label="Region",
        label_ko="권역",
        rows=(
            CategoryStat("capital", "Capital region (수도권)", "수도권", 696, 97, 0.1394),
            CategoryStat("gangwon", "Gangwon (강원권)", "강원권", 129, 15, 0.1163),
            CategoryStat("chungcheong", "Chungcheong (충청권)", "충청권", 627, 72, 0.1148),
            CategoryStat("honam", "Honam (호남권)", "호남권", 543, 62, 0.1142),
            CategoryStat("yeongnam", "Yeongnam (영남권)", "영남권", 1057, 158, 0.1495),
            CategoryStat("jeju", "Jeju (제주권)", "제주권", 39, 6, 0.1538),
        ),
    ),
    ministries=EmpiricalGroup(
        key="ministries",
        label="Responsible ministry (ministries with the most proposals)",
        label_ko="소관부처(건의 상위 16개)",
        rows=(
            CategoryStat(
                "molit", "Ministry of Land, Infrastructure and Transport", "국토교통부",
                861, 100, 0.1161,
            ),
            CategoryStat(
                "mois", "Ministry of the Interior and Safety", "행정안전부", 344, 63, 0.1831
            ),
            CategoryStat(
                "mohw", "Ministry of Health and Welfare", "보건복지부", 310, 29, 0.0935
            ),
            CategoryStat("me", "Ministry of Environment", "환경부", 245, 32, 0.1306),
            CategoryStat(
                "mafra", "Ministry of Agriculture, Food and Rural Affairs", "농림축산식품부",
                237, 28, 0.1181,
            ),
            CategoryStat(
                "motie", "Ministry of Trade, Industry and Energy", "산업통상자원부",
                128, 14, 0.1094,
            ),
            CategoryStat(
                "mcst", "Ministry of Culture, Sports and Tourism", "문화체육관광부",
                124, 31, 0.2500, note="Highest acceptance rate among ministries with 100+ proposals.",
            ),
            CategoryStat(
                "mfds", "Ministry of Food and Drug Safety", "식품의약품안전처", 106, 17, 0.1604
            ),
            CategoryStat(
                "mof", "Ministry of Oceans and Fisheries", "해양수산부", 94, 14, 0.1489
            ),
            CategoryStat("kfs", "Korea Forest Service", "산림청", 67, 7, 0.1045),
            CategoryStat(
                "moef", "Ministry of Economy and Finance", "기획재정부", 63, 8, 0.1270
            ),
            CategoryStat(
                "moel", "Ministry of Employment and Labour", "고용노동부", 63, 6, 0.0952
            ),
            CategoryStat("moj", "Ministry of Justice", "법무부", 52, 9, 0.1731),
            CategoryStat(
                "mss", "Ministry of SMEs and Startups", "중소벤처기업부", 48, 6, 0.1250
            ),
            CategoryStat("npa", "National Police Agency", "경찰청", 40, 8, 0.2000),
            CategoryStat(
                "ncoa", "National Court Administration", "법원행정처", 36, 0,
                0.0000, note="All 36 proposals were not accepted; merged into 'other' in the logit model.",
            ),
        ),
        residual=CategoryStat(
            "others",
            "Remaining ministries (fewer than 20 proposals each)",
            "기타(이하 생략)",
            273,
            38,
            residual=True,
            note="Reconciled against the printed totals: 3,091 - 2,818 cases, 410 - 372 accepted.",
        ),
    ),
    policy_areas=EmpiricalGroup(
        key="policy_areas",
        label="Policy area (top 10 by volume)",
        label_ko="정책영역(상위 10개)",
        rows=(
            CategoryStat("housing", "Housing and construction", "주택건축", 285, 45, 0.1579),
            CategoryStat("transport", "Transport and logistics", "교통·물류", 253, 21, 0.0830),
            CategoryStat(
                "land", "Land and urban development", "국토도시개발", 221, 17, 0.0769
            ),
            CategoryStat(
                "environment", "Environmental pollution control", "환경오염관리",
                182, 27, 0.1484,
            ),
            CategoryStat("welfare", "Welfare", "복지", 169, 13, 0.0769),
            CategoryStat(
                "local_finance", "Local finance", "지방재정", 149, 29, 0.1946
            ),
            CategoryStat("farmland", "Farmland and agriculture", "농지농정", 147, 11, 0.0748),
            CategoryStat("health", "Health and medical care", "보건의료", 143, 16, 0.1119),
            CategoryStat(
                "food_med", "Food and drug safety", "식품·의약", 109, 18, 0.1651
            ),
            CategoryStat("general", "General administration", "일반행정", 108, 20, 0.1852),
        ),
        residual=CategoryStat(
            "others",
            "Remaining policy areas",
            "기타(이하 생략)",
            1325,
            193,
            residual=True,
            note="Reconciled against the printed totals: 3,091 - 1,766 cases, 410 - 217 accepted.",
        ),
    ),
    regulatory_politics=EmpiricalGroup(
        key="regulatory_politics",
        label="Gormley regulatory politics type",
        label_ko="규제정치 유형(Gormley)",
        rows=(
            CategoryStat(
                "board_room",
                "Board Room Politics (low salience, high complexity)",
                "Board Room Politics(저현저·고복잡)",
                1324,
                155,
                0.1171,
                derived=True,
                note="The source prints the type count and rate; the accepted count is derived.",
            ),
            CategoryStat(
                "operating_room",
                "Operating Room Politics (high salience, high complexity)",
                "Operating Room Politics(고현저·고복잡)",
                422,
                63,
                0.1493,
                derived=True,
                note="Derived from the printed rate (14.93%).",
            ),
            CategoryStat(
                "hearing_room",
                "Hearing Room Politics (high salience, low complexity)",
                "Hearing Room Politics(고현저·저복잡)",
                651,
                64,
                0.0983,
                derived=True,
                note="Derived from the printed rate (9.83%); the lowest rate of the four.",
            ),
            CategoryStat(
                "street_level",
                "Street Level Politics (low salience, low complexity)",
                "Street Level Politics(저현저·저복잡)",
                694,
                128,
                0.1844,
                derived=True,
                note="Derived from the printed rate (18.44%); the highest rate of the four.",
            ),
        ),
    ),
    findings=(
        "Overall acceptance was 410 of 3,091 proposals (13.26%): 2019 14.15%, 2020 14.56%, 2021 11.37%.",
        "By legal form, acceptance was 12.64% for statutes, 12.84% for decrees, 14.90% for "
        "ministry rules, 14.25% for directives and below, and 10.53% for other forms. The "
        "difference is not statistically significant in the logistic models "
        "(χ²=5.7, df=4, p=.225; χ²=6.2, df=4, p=.183).",
        "By responsible ministry, acceptance ranged from 0.00% (National Court Administration, "
        "36 proposals) to 25.00% (Ministry of Culture, Sports and Tourism). Culture "
        "(OR=2.74, p<.001) and Interior and Safety (OR=1.80, p=.002) were significantly more "
        "likely to accept than the reference ministry (Land, Infrastructure and Transport).",
        "By policy area, land/urban development (OR=0.41, p<.05), transport and logistics "
        "(OR=0.45, p<.01) and welfare (OR=0.48, p<.05) were significantly less likely to be "
        "accepted than housing, while livestock (OR=2.67, p<.01) and tourism (OR=2.48, "
        "p<.01) were significantly more likely.",
        "Higher salience was associated with lower acceptance (OR=0.78, p=.040), the opposite "
        "of the Gormley/Neshkova expectation; complexity was negative only where salience was "
        "low, and the interaction was significant (OR=2.70, p<.001).",
        "Model fit: McFadden R² 0.034 (ministry model) and 0.053 (policy-area model); AUC "
        "0.634 and 0.667; N=3,091 with cluster-robust standard errors.",
    ),
    caveats=(
        "The 3,091 cases are a census of 2019-2021 proposals, not a random sample: rates are "
        "descriptive for that period and are used here as priors, not as forecasts.",
        "Legal form is the norm the proposal asks to change, not the procedure actually used; "
        "the dissertation notes some statute-level requests were settled by lower rules.",
        "Rejection-type composition (수용곤란/중장기검토/기시행/대안제시/회신미확인) is reported "
        "for the pool only. Applying it to a single track is an allocation assumption.",
        "Only aggregate published statistics are embedded here; no proposal text, row-level "
        "record or institution-level identifier is included.",
    ),
    logit_effects=(
        EffectEstimate(
            model="ministry", outcome_key="ministry:mcst",
            label="Ministry of Culture, Sports and Tourism", label_ko="문화체육관광부",
            reference="Ministry of Land, Infrastructure and Transport", reference_ko="국토교통부",
            odds_ratio=2.74, p_text="<.001", significant=True,
        ),
        EffectEstimate(
            model="ministry", outcome_key="ministry:mois",
            label="Ministry of the Interior and Safety", label_ko="행정안전부",
            reference="Ministry of Land, Infrastructure and Transport", reference_ko="국토교통부",
            odds_ratio=1.80, p_text=".002", significant=True,
        ),
        EffectEstimate(
            model="ministry", outcome_key="ministry:mohw",
            label="Ministry of Health and Welfare", label_ko="보건복지부",
            reference="Ministry of Land, Infrastructure and Transport", reference_ko="국토교통부",
            odds_ratio=0.85, p_text=".59-.65", significant=False,
            note="Not distinguishable from the reference ministry; the source reports p=.59~.65 "
            "for this group of ministries.",
        ),
        EffectEstimate(
            model="ministry", outcome_key="ministry:motie",
            label="Ministry of Trade, Industry and Energy", label_ko="산업통상자원부",
            reference="Ministry of Land, Infrastructure and Transport", reference_ko="국토교통부",
            odds_ratio=0.85, p_text=".59-.65", significant=False,
        ),
        EffectEstimate(
            model="ministry", outcome_key="ministry:moel",
            label="Ministry of Employment and Labour", label_ko="고용노동부",
            reference="Ministry of Land, Infrastructure and Transport", reference_ko="국토교통부",
            odds_ratio=0.79, p_text=".59-.65", significant=False,
        ),
        EffectEstimate(
            model="policy_area", outcome_key="policy_area:land",
            label="Land and urban development", label_ko="국토도시개발",
            reference="Housing and construction", reference_ko="주택건축",
            odds_ratio=0.41, p_text="<.05", significant=True,
        ),
        EffectEstimate(
            model="policy_area", outcome_key="policy_area:transport",
            label="Transport and logistics", label_ko="교통·물류",
            reference="Housing and construction", reference_ko="주택건축",
            odds_ratio=0.45, p_text="<.01", significant=True,
        ),
        EffectEstimate(
            model="policy_area", outcome_key="policy_area:welfare",
            label="Welfare", label_ko="복지",
            reference="Housing and construction", reference_ko="주택건축",
            odds_ratio=0.48, p_text="<.05", significant=True,
        ),
        EffectEstimate(
            model="policy_area", outcome_key="policy_area:livestock",
            label="Livestock", label_ko="축산",
            reference="Housing and construction", reference_ko="주택건축",
            odds_ratio=2.67, p_text="<.01", significant=True,
        ),
        EffectEstimate(
            model="policy_area", outcome_key="policy_area:tourism",
            label="Tourism", label_ko="관광",
            reference="Housing and construction", reference_ko="주택건축",
            odds_ratio=2.48, p_text="<.01", significant=True,
        ),
        EffectEstimate(
            model="framing", outcome_key="framing:unclassified",
            label="No discovery area recorded (미분류)", label_ko="발굴영역 미분류",
            reference="Other", reference_ko="기타",
            odds_ratio=0.28, p_text="<.001", significant=True,
            note="Framing works through its presence, not its type: an unlabelled proposal "
            "was the least likely to be accepted.",
        ),
        EffectEstimate(
            model="salience", outcome_key="salience:high",
            label="High salience", label_ko="고현저성",
            reference="Low salience", reference_ko="저현저성",
            odds_ratio=0.78, p_text=".040", significant=True,
            note="Negative, the opposite of the Gormley/Neshkova expectation (H1 rejected).",
        ),
        EffectEstimate(
            model="salience", outcome_key="salience:complexity",
            label="High complexity", label_ko="고복잡성",
            reference="Low complexity", reference_ko="저복잡성",
            odds_ratio=0.79, p_text=".032", significant=True,
        ),
        EffectEstimate(
            model="salience", outcome_key="salience:interaction",
            label="High salience × high complexity", label_ko="현저성×복잡성 상호작용",
            reference="Low salience, low complexity", reference_ko="저현저·저복잡",
            odds_ratio=2.70, p_text="<.001", significant=True,
            note="The complexity effect holds only where salience is low (H2 supported "
            "conditionally, in Board Room Politics).",
        ),
        EffectEstimate(
            model="controls", outcome_key="controls:tier",
            label="Basic local government (vs metropolitan)", label_ko="기초자치단체",
            reference="Metropolitan government", reference_ko="광역자치단체",
            odds_ratio=0.84, p_text=".408/.416", significant=False,
            note="Model 1 OR=0.84 (p=.408); model 2 OR=0.85 (p=.416). Fiscal independence "
            "(p=.343/.375) and population (p=.545/.587) were also non-significant.",
        ),
    ),
    joint_tests=(
        JointTest("ministry", "ministry", "소관부처", 38.2, 20, ".008", True),
        JointTest("ministry", "legal_form", "법령형식", 5.7, 4, ".225", False),
        JointTest("ministry", "framing", "발굴영역", 46.9, 6, "<.001", True),
        JointTest("ministry", "year", "연도", 10.1, 2, ".006", True),
        JointTest("policy_area", "policy_area", "정책영역", 164.3, 34, "<.001", True),
        JointTest("policy_area", "legal_form", "법령형식", 6.2, 4, ".183", False),
        JointTest("policy_area", "framing", "발굴영역", 53.8, 6, "<.001", True),
        JointTest("policy_area", "year", "연도", 12.4, 2, ".002", True),
    ),
    model_fit=(
        ("N", "3,091"),
        ("McFadden R2 (ministry model)", "0.034"),
        ("McFadden R2 (policy-area model)", "0.053"),
        ("AUC (ministry model)", "0.634"),
        ("AUC (policy-area model)", "0.667"),
        ("-2 log likelihood (ministry model)", "2,336.2"),
        ("-2 log likelihood (policy-area model)", "2,291.3"),
    ),
)


def empirical_baseline() -> EmpiricalBaseline:
    """The embedded 3,091-case baseline."""
    return EMPIRICAL_BASELINE


def empirical_track(key: str) -> TrackDefinition:
    """Return one of the three legal-form tracks."""
    for track in EMPIRICAL_TRACKS:
        if track.key == key:
            return track
    options = ", ".join(track.key for track in EMPIRICAL_TRACKS)
    raise KeyError(f"unknown empirical track {key!r}; available: {options}")


def acceptance_prior(track_key: str, prior_strength: float = 2.0) -> AcceptancePrior:
    """Beta prior for one legal-form track, from the 3,091-case counts."""
    return EMPIRICAL_BASELINE.track_prior(
        empirical_track(track_key), prior_strength=prior_strength
    )


def prior_from_counts(
    accepted: int,
    count: int,
    *,
    prior_strength: float = 2.0,
    source: str = SOURCE_CITATION,
) -> AcceptancePrior:
    """Beta prior from any reported ``(accepted, count)`` pair.

    The pseudo-count keeps the prior inside (0, 1) when a subset accepted no
    proposal at all, which is a real row in the data (0 of 36).
    """
    stat = CategoryStat(
        key="custom",
        label="custom subset",
        label_ko="직접 입력",
        count=count,
        accepted=accepted,
    )
    return _prior_from_stat(stat, prior_strength, source=source)


def baseline_summary() -> dict[str, Any]:
    """Everything the empirical banner needs, as plain data."""
    baseline = EMPIRICAL_BASELINE
    return {
        "baseline": baseline.as_dict(),
        "tracks": [
            {
                **baseline.track_stat(track).as_dict(),
                "description": track.description,
                "legal_forms": list(track.legal_forms),
            }
            for track in EMPIRICAL_TRACKS
        ],
        "outcome_mix": {key: round(share, 6) for key, share in outcome_mix()},
    }
