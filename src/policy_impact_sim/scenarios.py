"""Built-in scenarios: three illustrative, one empirical.

Every scenario is a *model*, not an official estimate.  The three illustrative
scenarios contain expert-elicited, made-up numbers used for demonstration.  The
fourth, :data:`EMPIRICAL_3091`, keeps made-up benefit magnitudes but takes its
acceptance probabilities from a published empirical study of 3,091 local
government regulatory reform proposals (2019-2021), cited in
:mod:`policy_impact_sim.empirical_priors`.

1. :data:`LOCAL_BUSINESS_REFORM` -- a city weighs a negative-list reform of its
   permit and location rules for neighbourhood businesses.
2. :data:`SANDBOX_PILOT` -- a national regulator tests time-limited waivers for
   innovative services.
3. :data:`PLATFORM_CO_REGULATION` -- penalties and co-regulation for large
   digital platforms and their dependent sellers.
4. :data:`EMPIRICAL_3091` -- the same reform pursued by statute, by decree and by
   administrative rule, priced with the 3,091-case acceptance baseline.

Each scenario compares the status quo with two or more reforms, describes every
alternative for the same four stakeholder groups, and states its caveats so a
reader can see exactly what the model does and does not claim.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .empirical_priors import EMPIRICAL_BASELINE, empirical_track
from .models import (
    ConflictProfile,
    PolicyAlternative,
    PolicyScenario,
    Stakeholder,
    StakeholderProfile,
    beta,
    constant,
    lognormal,
    triangular,
)

__all__ = [
    "LOCAL_BUSINESS_REFORM",
    "SANDBOX_PILOT",
    "PLATFORM_CO_REGULATION",
    "EMPIRICAL_3091",
    "SCENARIOS",
    "available_scenarios",
    "get_scenario",
    "load_scenarios",
]

_CBA_REFERENCES = (
    "HM Treasury (2022). The Green Book: Central Government Guidance on "
    "Appraisal and Evaluation.",
    "Australian Government, Department of the Prime Minister and Cabinet (2020). "
    "Cost-Benefit Analysis: Guidance Note.",
    "OECD (2009). Regulatory Impact Analysis: A Tool for Policy Coherence.",
)


def _profile(
    stakeholder: Stakeholder,
    benefit: tuple[float, float, float],
    cost: tuple[float, float, float] | None,
    *,
    compliance: float,
    concentration: float = 30.0,
    conflict_probability: float = 0.0,
    conflict_median: float = 0.0,
    conflict_sigma: float = 0.7,
    setup: float = 0.0,
    fixed_benefit: bool = False,
    description: str = "",
) -> StakeholderProfile:
    """Build a stakeholder profile from three-point elicitations.

    ``benefit`` and ``cost`` are ``(low, mode, high)`` in the scenario's currency
    unit per year; ``compliance`` is the mean adherence rate with the given
    beta concentration.  ``fixed_benefit`` marks benefits that do not depend on
    the group's own adherence (for example incumbency rents).
    """
    conflict = None
    if conflict_probability > 0 and conflict_median > 0:
        conflict = ConflictProfile(
            probability=beta(conflict_probability, 30.0),
            cost_if_triggered=lognormal(conflict_median, conflict_sigma),
        )
    return StakeholderProfile(
        stakeholder=stakeholder,
        annual_benefit=triangular(*benefit),
        annual_cost=triangular(*cost) if cost else None,
        setup_cost=constant(setup),
        compliance_rate=(
            constant(1.0) if compliance >= 1.0 else beta(compliance, concentration)
        ),
        benefit_scales_with_compliance=not fixed_benefit,
        conflict=conflict,
        description=description,
    )


# ---------------------------------------------------------------------------
# 1. local business regulation reform
# ---------------------------------------------------------------------------
LOCAL_BUSINESS_REFORM = PolicyScenario(
    key="local_business_reform",
    title="Local Business Regulation Reform",
    summary=(
        "A city compares its permit-and-location regime for neighbourhood "
        "businesses with a negative-list reform and with a time-limited pilot. "
        "The reform lowers compliance costs and opens entry, but changes who "
        "bears the risk of an unsafe or noisy neighbour."
    ),
    context=(
        "About 48,000 restaurants, private academies, clinics and small retailers "
        "operate under case-by-case permit review and location rules written for "
        "an earlier retail era. Applicants report document-heavy procedures and "
        "long lead times; incumbents value the protection those rules provide; "
        "officials worry about safety incidents and complaints if entry is eased."
    ),
    jurisdiction="Illustrative mid-sized metropolitan municipality, Republic of Korea",
    regulated_entities=48_000,
    alternatives=(
        PolicyAlternative(
            key="baseline",
            name="Status quo: permit and location review",
            summary=(
                "Keep case-by-case permit review, location rules and annual "
                "inspections. Compliance costs stay where they are."
            ),
            mechanism=(
                "Ex ante permit review with document checklists, location "
                "screening, and periodic on-site inspection."
            ),
            admin_burden=triangular(5.2, 6.0, 7.2),
            profiles=(
                _profile(
                    Stakeholder.BUSINESS,
                    (10, 14, 19),
                    (54, 62, 72),
                    compliance=0.88,
                    concentration=40,
                    conflict_probability=0.04,
                    conflict_median=3.0,
                    fixed_benefit=True,
                    description=(
                        "Incumbency protection and predictable demand; permit and "
                        "facility compliance costs across roughly 22,000 firms."
                    ),
                ),
                _profile(
                    Stakeholder.SME,
                    (6, 9, 13),
                    (28, 34, 41),
                    compliance=0.82,
                    concentration=35,
                    conflict_probability=0.05,
                    conflict_median=2.0,
                    fixed_benefit=True,
                    description=(
                        "Small shops, self-employed owners and would-be entrants; "
                        "compliance cost is a larger share of turnover."
                    ),
                ),
                _profile(
                    Stakeholder.CITIZENS,
                    (24, 30, 37),
                    None,
                    compliance=0.93,
                    concentration=50,
                    conflict_probability=0.08,
                    conflict_median=1.5,
                    description=(
                        "Safety, hygiene and neighbourhood order; residents bear "
                        "higher prices and thinner local choice."
                    ),
                ),
                _profile(
                    Stakeholder.REGULATOR,
                    (9, 12, 15),
                    None,
                    compliance=1.0,
                    conflict_probability=0.03,
                    conflict_median=4.0,
                    description=(
                        "Enforcement capacity and institutional legitimacy from a "
                        "well-understood procedure."
                    ),
                ),
            ),
            phase_in=(1.0, 1.0, 1.0, 1.0, 1.0),
            tags=("status quo", "permit", "location rules"),
        ),
        PolicyAlternative(
            key="deregulation",
            name="Negative-list reform with single-window registration",
            summary=(
                "Entry is allowed unless an activity is on a short negative list; "
                "registration moves online; inspections become risk-based while "
                "safety standards stay in force."
            ),
            mechanism=(
                "Negative list plus online single-window registration, published "
                "service standards, risk-based inspection and a complaint channel."
            ),
            admin_burden=triangular(3.6, 4.2, 5.0),
            profiles=(
                _profile(
                    Stakeholder.BUSINESS,
                    (104, 128, 155),
                    (29, 34, 40),
                    compliance=0.78,
                    setup=2.0,
                    conflict_probability=0.22,
                    conflict_median=9.0,
                    conflict_sigma=0.8,
                    description=(
                        "Faster openings, store remodelling and new service lines; "
                        "incumbents lose protection and some contest the change."
                    ),
                ),
                _profile(
                    Stakeholder.SME,
                    (36, 46, 58),
                    (21, 26, 32),
                    compliance=0.70,
                    setup=3.0,
                    conflict_probability=0.14,
                    conflict_median=5.0,
                    conflict_sigma=0.8,
                    description=(
                        "New entrants and micro-businesses gain the most, but must "
                        "meet standards without the old advisory process."
                    ),
                ),
                _profile(
                    Stakeholder.CITIZENS,
                    (60, 74, 90),
                    None,
                    compliance=0.92,
                    concentration=45,
                    conflict_probability=0.10,
                    conflict_median=2.0,
                    description=(
                        "Lower prices, longer opening hours and more local choice; "
                        "a share of residents still expects visible enforcement."
                    ),
                ),
                _profile(
                    Stakeholder.REGULATOR,
                    (14, 18, 23),
                    None,
                    compliance=1.0,
                    conflict_probability=0.12,
                    conflict_median=6.0,
                    description=(
                        "Regulatory quality and trust from a simpler, published "
                        "process; political exposure if an incident follows."
                    ),
                ),
            ),
            phase_in=(0.35, 0.75, 0.95, 1.0, 1.0),
            tags=("deregulation", "negative list", "single window"),
        ),
        PolicyAlternative(
            key="sandbox",
            name="Pilot: time-limited waivers for 300 businesses",
            summary=(
                "A pilot waives selected requirements for up to 300 businesses "
                "for two years, with safety conditions, monitoring and a path to "
                "permanent change."
            ),
            mechanism=(
                "Application-based waivers inside a defined testbed, conditions "
                "attached, monitoring data published, scale-up only after review."
            ),
            admin_burden=triangular(7.8, 8.6, 9.8),
            profiles=(
                _profile(
                    Stakeholder.BUSINESS,
                    (40, 52, 66),
                    (25, 30, 36),
                    compliance=0.62,
                    concentration=25,
                    setup=1.2,
                    conflict_probability=0.10,
                    conflict_median=5.0,
                    description=(
                        "Limited scope: only applicants inside the testbed gain "
                        "flexibility, and only for the pilot period."
                    ),
                ),
                _profile(
                    Stakeholder.SME,
                    (18, 24, 31),
                    (15, 18, 22),
                    compliance=0.68,
                    concentration=25,
                    setup=1.5,
                    conflict_probability=0.07,
                    conflict_median=3.0,
                    description=(
                        "Small participants gain a low-risk route to test a new "
                        "format; selection limits who benefits."
                    ),
                ),
                _profile(
                    Stakeholder.CITIZENS,
                    (26, 33, 41),
                    None,
                    compliance=0.85,
                    concentration=40,
                    conflict_probability=0.06,
                    conflict_median=1.5,
                    description=(
                        "Modest gains in choice and service quality inside pilot "
                        "areas, with conditions protecting consumers."
                    ),
                ),
                _profile(
                    Stakeholder.REGULATOR,
                    (17, 22, 28),
                    None,
                    compliance=1.0,
                    setup=4.0,
                    conflict_probability=0.08,
                    conflict_median=3.0,
                    description=(
                        "Evidence for later rule-making and staff capability; the "
                        "pilot itself consumes review capacity."
                    ),
                ),
            ),
            phase_in=(0.20, 0.60, 0.90, 1.0, 1.0),
            tags=("pilot", "waiver", "testbed"),
        ),
    ),
    caveats=(
        "All values are illustrative three-point elicitations, not statistics.",
        "General-equilibrium effects (rents, wages, land prices) are not modelled.",
        "One-off setup costs are treated as certain; benefits and recurring costs "
        "are uncertain and drawn independently by group.",
    ),
    references=_CBA_REFERENCES,
)


# ---------------------------------------------------------------------------
# 2. regulatory sandbox pilot
# ---------------------------------------------------------------------------
SANDBOX_PILOT = PolicyScenario(
    key="sandbox_pilot",
    title="Regulatory Sandbox Pilot",
    summary=(
        "A national regulator weighs whether to keep full ex-ante licensing for "
        "an emerging digital service, run a two-year waiver programme, or expand "
        "the sandbox with statutory safeguards and consumer redress."
    ),
    context=(
        "Around 120 firms are ready to launch services that cut across existing "
        "licensing categories, while about 4,000 incumbents operate under full "
        "licensing. Licensing protects consumers but delays market entry by "
        "12-24 months, and the regulator is judged on both safety and innovation."
    ),
    jurisdiction="Illustrative national ICT and financial services regulator",
    regulated_entities=120,
    alternatives=(
        PolicyAlternative(
            key="baseline",
            name="No sandbox: full ex-ante licensing",
            summary=(
                "Services may launch only after full licensing. Consumer "
                "protection is strong; entry is slow and expensive."
            ),
            mechanism="Licence application, fit-and-proper review, capital and reporting duties.",
            admin_burden=triangular(20, 22, 25),
            profiles=(
                _profile(
                    Stakeholder.BUSINESS,
                    (20, 25, 31),
                    (145, 165, 190),
                    compliance=0.84,
                    concentration=35,
                    conflict_probability=0.06,
                    conflict_median=8.0,
                    fixed_benefit=True,
                    description="Incumbents keep a protected market; licensing costs are heavy.",
                ),
                _profile(
                    Stakeholder.SME,
                    (9, 12, 16),
                    (68, 78, 90),
                    compliance=0.76,
                    concentration=30,
                    conflict_probability=0.05,
                    conflict_median=4.0,
                    conflict_sigma=0.8,
                    fixed_benefit=True,
                    description=(
                        "Start-ups wait out a long queue; a few are acquired while "
                        "waiting."
                    ),
                ),
                _profile(
                    Stakeholder.CITIZENS,
                    (76, 88, 102),
                    None,
                    compliance=0.90,
                    concentration=45,
                    conflict_probability=0.07,
                    conflict_median=3.0,
                    description="Consumer safeguards and stable service quality.",
                ),
                _profile(
                    Stakeholder.REGULATOR,
                    (28, 34, 41),
                    None,
                    compliance=1.0,
                    conflict_probability=0.04,
                    conflict_median=5.0,
                    description="Clear legal basis and a defensible approval record.",
                ),
            ),
            phase_in=(1.0, 1.0, 1.0, 1.0, 1.0),
            tags=("status quo", "licensing"),
        ),
        PolicyAlternative(
            key="time_limited_waiver",
            name="Time-limited waiver (24 months) for approved experiments",
            summary=(
                "Approved firms test services for 24 months under conditions. "
                "Benefits taper in year 5 because the waiver sunsets without a "
                "statutory basis to continue."
            ),
            mechanism=(
                "Waiver decision inside 60 days, conditions and monitoring data, "
                "consumer notice duties, automatic expiry."
            ),
            admin_burden=triangular(17, 19, 22),
            profiles=(
                _profile(
                    Stakeholder.BUSINESS,
                    (78, 96, 115),
                    (50, 58, 68),
                    compliance=0.72,
                    setup=6.0,
                    conflict_probability=0.09,
                    conflict_median=12.0,
                    conflict_sigma=0.8,
                    description="Faster launch and validated demand; legal uncertainty at expiry.",
                ),
                _profile(
                    Stakeholder.SME,
                    (33, 42, 52),
                    (28, 34, 41),
                    compliance=0.68,
                    setup=2.0,
                    conflict_probability=0.07,
                    conflict_median=6.0,
                    conflict_sigma=0.8,
                    description="Entry becomes possible for smaller teams with thinner buffers.",
                ),
                _profile(
                    Stakeholder.CITIZENS,
                    (104, 120, 138),
                    None,
                    compliance=0.88,
                    concentration=45,
                    conflict_probability=0.08,
                    conflict_median=4.0,
                    description="New services at lower prices, with limited consumer track record.",
                ),
                _profile(
                    Stakeholder.REGULATOR,
                    (56, 66, 78),
                    None,
                    compliance=1.0,
                    setup=9.0,
                    conflict_probability=0.10,
                    conflict_median=8.0,
                    conflict_sigma=0.8,
                    description="Regulatory learning and evidence; reputational risk if a test fails.",
                ),
            ),
            phase_in=(0.30, 0.75, 0.95, 1.00, 0.85),
            tags=("sandbox", "waiver", "sunset"),
        ),
        PolicyAlternative(
            key="expanded_sandbox",
            name="Expanded sandbox with statutory safeguards and consumer redress",
            summary=(
                "A standing sandbox with statutory authority, mandatory consumer "
                "redress, published test results and a duty to convert successful "
                "tests into rules."
            ),
            mechanism=(
                "Standing legal basis, tiered waiver scales, consumer redress fund, "
                "public register of tests and outcomes."
            ),
            admin_burden=triangular(23, 26, 30),
            profiles=(
                _profile(
                    Stakeholder.BUSINESS,
                    (142, 168, 196),
                    (64, 74, 86),
                    compliance=0.80,
                    setup=7.0,
                    conflict_probability=0.11,
                    conflict_median=14.0,
                    conflict_sigma=0.8,
                    description="Scale-up path and predictable rules; higher compliance duties.",
                ),
                _profile(
                    Stakeholder.SME,
                    (50, 61, 74),
                    (35, 42, 50),
                    compliance=0.74,
                    setup=2.5,
                    conflict_probability=0.08,
                    conflict_median=7.0,
                    conflict_sigma=0.8,
                    description="Durable route to market without a full licence.",
                ),
                _profile(
                    Stakeholder.CITIZENS,
                    (128, 148, 170),
                    None,
                    compliance=0.92,
                    concentration=45,
                    conflict_probability=0.06,
                    conflict_median=3.5,
                    description="Innovation plus enforceable redress when a test goes wrong.",
                ),
                _profile(
                    Stakeholder.REGULATOR,
                    (72, 84, 98),
                    None,
                    compliance=1.0,
                    setup=11.0,
                    conflict_probability=0.13,
                    conflict_median=10.0,
                    conflict_sigma=0.8,
                    description="Standing capability, but heavier casework and public scrutiny.",
                ),
            ),
            phase_in=(0.25, 0.65, 0.90, 1.0, 1.0),
            tags=("sandbox", "statutory", "redress"),
        ),
    ),
    caveats=(
        "All values are illustrative; no regulator's actual case data is used.",
        "Fines and fees are transfers between groups and are excluded; only "
        "administrative cost is counted.",
        "The waiver alternative models the sunset as a year-5 benefit taper rather "
        "than a separate structural break.",
    ),
    references=_CBA_REFERENCES,
)


# ---------------------------------------------------------------------------
# 3. digital platform penalty and co-regulation
# ---------------------------------------------------------------------------
PLATFORM_CO_REGULATION = PolicyScenario(
    key="platform_co_regulation",
    title="Digital Platform Penalty and Co-Regulation",
    summary=(
        "A competition authority weighs self-regulation against administrative "
        "fines, and against a combination of a risk-based penalty schedule with a "
        "certified co-regulatory code for large platforms and their sellers."
    ),
    context=(
        "Twelve platforms intermediate most online commerce and shape terms for "
        "roughly 180,000 dependent sellers. Complaints concern opaque fees, "
        "self-preferencing and redress delays. Enforcement is slow and contested; "
        "platforms argue that prescriptive rules freeze product design."
    ),
    jurisdiction="Illustrative national competition and consumer authority",
    regulated_entities=12,
    alternatives=(
        PolicyAlternative(
            key="baseline",
            name="Self-regulation under general fair-trade rules",
            summary=(
                "Keep general fair-trade prohibitions and platform-run dispute "
                "processes; enforcement only after harm becomes visible."
            ),
            mechanism="Case-by-case enforcement under general prohibitions; platform terms and internal appeals.",
            admin_burden=triangular(4.5, 6.0, 8.0),
            profiles=(
                _profile(
                    Stakeholder.BUSINESS,
                    (180, 210, 245),
                    (38, 45, 54),
                    compliance=0.58,
                    concentration=30,
                    conflict_probability=0.10,
                    conflict_median=15.0,
                    conflict_sigma=0.8,
                    fixed_benefit=True,
                    description="Design freedom and low compliance cost; weak deterrence.",
                ),
                _profile(
                    Stakeholder.SME,
                    (30, 40, 52),
                    (20, 26, 33),
                    compliance=0.72,
                    concentration=25,
                    conflict_probability=0.16,
                    conflict_median=9.0,
                    conflict_sigma=0.8,
                    description="Dependent sellers carry fee and visibility risk with little leverage.",
                ),
                _profile(
                    Stakeholder.CITIZENS,
                    (50, 62, 76),
                    (120, 150, 185),
                    compliance=0.90,
                    concentration=45,
                    conflict_probability=0.14,
                    conflict_median=6.0,
                    description=(
                        "Convenience and low prices, offset by consumer harm from "
                        "unfair terms and slow redress."
                    ),
                ),
                _profile(
                    Stakeholder.REGULATOR,
                    (8, 12, 17),
                    None,
                    compliance=0.90,
                    concentration=40,
                    conflict_probability=0.08,
                    conflict_median=4.0,
                    description="Low caseload but weak deterrent credibility.",
                ),
            ),
            phase_in=(1.0, 1.0, 1.0, 1.0, 1.0),
            tags=("status quo", "self-regulation"),
        ),
        PolicyAlternative(
            key="penalty",
            name="Administrative fines for a listed set of practices",
            summary=(
                "A schedule of fines for specific practices, backed by document "
                "requests and case teams. Deterrence rises, and so does litigation."
            ),
            mechanism="Listed prohibitions, turnover-based fines, investigation powers, judicial review.",
            admin_burden=triangular(13, 16, 20),
            profiles=(
                _profile(
                    Stakeholder.BUSINESS,
                    (115, 140, 168),
                    (80, 95, 112),
                    compliance=0.82,
                    setup=3.0,
                    conflict_probability=0.34,
                    conflict_median=22.0,
                    conflict_sigma=0.9,
                    description="Compliance systems and legal defence; product flexibility narrows.",
                ),
                _profile(
                    Stakeholder.SME,
                    (42, 52, 64),
                    (18, 22, 27),
                    compliance=0.78,
                    conflict_probability=0.20,
                    conflict_median=11.0,
                    conflict_sigma=0.8,
                    description="More predictable platform terms, with some pass-through of platform costs.",
                ),
                _profile(
                    Stakeholder.CITIZENS,
                    (100, 120, 143),
                    (34, 45, 58),
                    compliance=0.92,
                    concentration=45,
                    conflict_probability=0.12,
                    conflict_median=5.0,
                    description="Lower fees and faster redress; residual harm remains.",
                ),
                _profile(
                    Stakeholder.REGULATOR,
                    (20, 26, 33),
                    None,
                    compliance=0.94,
                    setup=2.0,
                    conflict_probability=0.18,
                    conflict_median=9.0,
                    conflict_sigma=0.8,
                    description="Deterrent authority; heavy casework and appeal exposure.",
                ),
            ),
            phase_in=(0.40, 0.80, 1.0, 1.0, 1.0),
            tags=("penalty", "enforcement"),
        ),
        PolicyAlternative(
            key="co_regulation",
            name="Risk-based penalty schedule plus certified co-regulatory code",
            summary=(
                "Fines stay as a backstop, while platforms that adopt a certified "
                "code -- audited terms, redress standards, data access for sellers "
                "-- face lighter supervision."
            ),
            mechanism=(
                "Risk-based penalties, code certification with independent audit, "
                "seller data-access duties, accelerated redress, published metrics."
            ),
            admin_burden=triangular(9, 11, 13.5),
            profiles=(
                _profile(
                    Stakeholder.BUSINESS,
                    (150, 178, 208),
                    (62, 74, 88),
                    compliance=0.88,
                    setup=5.0,
                    conflict_probability=0.16,
                    conflict_median=9.0,
                    conflict_sigma=0.8,
                    description="Regulatory certainty and lighter supervision in exchange for audited standards.",
                ),
                _profile(
                    Stakeholder.SME,
                    (56, 68, 82),
                    (14, 18, 23),
                    compliance=0.84,
                    conflict_probability=0.12,
                    conflict_median=6.0,
                    conflict_sigma=0.8,
                    description="Data access and transparent terms improve bargaining position.",
                ),
                _profile(
                    Stakeholder.CITIZENS,
                    (142, 165, 190),
                    (20, 28, 37),
                    compliance=0.94,
                    concentration=45,
                    conflict_probability=0.08,
                    conflict_median=3.5,
                    description="Faster redress and clearer terms; small residual harm.",
                ),
                _profile(
                    Stakeholder.REGULATOR,
                    (27, 34, 42),
                    None,
                    compliance=1.0,
                    setup=3.0,
                    conflict_probability=0.10,
                    conflict_median=5.0,
                    description="Steadier outcomes and fewer contested cases than pure penalty enforcement.",
                ),
            ),
            phase_in=(0.35, 0.75, 0.95, 1.0, 1.0),
            tags=("co-regulation", "certification", "penalty backstop"),
        ),
    ),
    caveats=(
        "All values are illustrative; no firm-level data is used.",
        "Market concentration and entry effects are not modelled dynamically.",
        "Fines are transfers and are excluded; only administrative cost is counted.",
        "Consumer harm is entered as a cost borne by citizens, so the baseline is "
        "not assumed to be 'free' merely because it is current policy.",
    ),
    references=_CBA_REFERENCES,
)


# ---------------------------------------------------------------------------
# 4. the same reform through three legal routes, priced with the 3,091-case baseline
# ---------------------------------------------------------------------------
def _empirical_profiles() -> tuple[StakeholderProfile, ...]:
    """One illustrative reform, described for all four stakeholder groups.

    The magnitudes are made-up elicitations (as in every other scenario).  They
    are held identical across the three legal-form tracks on purpose, so that the
    difference in expected NPV comes only from the empirical acceptance priors.
    """
    return (
        _profile(
            Stakeholder.BUSINESS,
            (2.60, 3.40, 4.40),
            (1.00, 1.30, 1.70),
            compliance=0.85,
            conflict_probability=0.03,
            conflict_median=6.0,
            description=(
                "Firms in the regulated activity gain from a lighter rule and "
                "carry the remaining compliance cost."
            ),
        ),
        _profile(
            Stakeholder.SME,
            (1.40, 1.90, 2.50),
            (0.50, 0.70, 1.00),
            compliance=0.78,
            conflict_probability=0.02,
            conflict_median=3.0,
            description="Small businesses and would-be entrants gain the most per unit of turnover.",
        ),
        _profile(
            Stakeholder.CITIZENS,
            (1.80, 2.40, 3.10),
            None,
            compliance=0.92,
            conflict_probability=0.02,
            conflict_median=2.0,
            description="Residents gain choice and lower prices; a safety complaint channel stays open.",
        ),
        _profile(
            Stakeholder.REGULATOR,
            (0.50, 0.70, 1.00),
            None,
            compliance=1.0,
            conflict_probability=0.01,
            conflict_median=3.0,
            description="The ministry gains a simpler rule to administer and a defensible record.",
        ),
    )


def _empirical_alternative(
    track_key: str,
    *,
    name: str,
    summary: str,
    mechanism: str,
    tags: tuple[str, ...],
) -> PolicyAlternative:
    """Build one legal-form track with its empirical acceptance prior."""
    track = empirical_track(track_key)
    stat = EMPIRICAL_BASELINE.track_stat(track)
    return PolicyAlternative(
        key=track.key,
        name=name,
        summary=summary,
        mechanism=mechanism,
        admin_burden=triangular(0.30, 0.45, 0.70),
        profiles=_empirical_profiles(),
        phase_in=(0.50, 0.85, 1.00, 1.00, 1.00),
        tags=(
            *tags,
            f"acceptance {stat.acceptance_rate * 100:.2f}% ({stat.accepted:,}/{stat.count:,})",
        ),
        acceptance=EMPIRICAL_BASELINE.track_prior(track),
    )


EMPIRICAL_3091 = PolicyScenario(
    key="empirical_3091",
    title="Empirical Reform Tracks (3,091-case baseline)",
    summary=(
        "The same regulatory reform pursued through three legal routes -- a statute, "
        "a decree or ministerial rule, and an administrative rule -- priced with the "
        "observed acceptance rates of 3,091 local-government reform proposals "
        "(2019-2021, 이기영 2026 박사학위논문)."
    ),
    context=(
        "Between 2019 and 2021 local governments submitted 3,091 regulatory reform "
        "proposals to central ministries; 410 (13.26%) were accepted, 1,534 (49.63%) "
        "were not acceptable, 347 (11.23%) were referred to medium/long-term review and "
        "377 (12.20%) were already in force. Acceptance rose as the legal form fell: "
        "12.64% for statutes, 12.84% for decrees, 14.90% for ministerial rules and "
        "14.25% for directives and below -- a descriptive gradient the dissertation's "
        "logistic models could not distinguish from zero (χ²=5.7, df=4, p=.225)."
    ),
    jurisdiction="Republic of Korea: local proposals reviewed by central ministries, 2019-2021",
    regulated_entities=1_200,
    baseline_key="no_proposal",
    alternatives=(
        PolicyAlternative(
            key="no_proposal",
            name="No proposal: the current rule stands",
            summary=(
                "The local government does not submit the reform. Nothing is spent and "
                "nothing changes, so this is the reference case against which a proposal "
                "is weighed."
            ),
            mechanism="No submission; the existing rule and its burden continue.",
            admin_burden=constant(0.0),
            profiles=tuple(
                _profile(
                    stakeholder,
                    (0.0, 0.0, 0.0),
                    None,
                    compliance=1.0,
                    description="No change from the current situation.",
                )
                for stakeholder in Stakeholder
            ),
            phase_in=(1.0, 1.0, 1.0, 1.0, 1.0),
            tags=("reference case", "no submission"),
        ),
        _empirical_alternative(
            "statute",
            name="Statute amendment (법률 개정)",
            summary=(
                "The reform is written into an Act and needs a National Assembly vote. "
                "143 of 1,131 statute-level proposals were accepted (12.64%)."
            ),
            mechanism="Government bill, standing-committee review, plenary vote, promulgation.",
            tags=("statute", "highest procedural hurdle"),
        ),
        _empirical_alternative(
            "subordinate_statute",
            name="Decree or ministerial rule (시행령·시행규칙)",
            summary=(
                "The reform is made by amending an enforcement decree or a ministerial "
                "rule. 194 of 1,418 such proposals were accepted (13.68%)."
            ),
            mechanism=(
                "Legislative-review screening and a Cabinet meeting for a decree; "
                "ministerial approval for a ministerial rule."
            ),
            tags=("decree", "ministerial rule"),
        ),
        _empirical_alternative(
            "administrative_rule",
            name="Administrative rule or procedure (훈령·고시·예규·지침)",
            summary=(
                "The reform is made inside the ministry's own guidance -- a notice, a "
                "directive or a procedure change. 61 of 428 such proposals were accepted "
                "(14.25%)."
            ),
            mechanism="Ministry-internal amendment of a notice, directive, example or guidance.",
            tags=("administrative rule", "procedure simplification"),
        ),
    ),
    caveats=(
        "Acceptance probabilities come from the 3,091-proposal census (2019-2021) and "
        "are priors, not forecasts; benefit and cost magnitudes are illustrative "
        "elicitations, as in every other scenario.",
        "All three tracks describe the same reform at the same assumed scale, so the "
        "only difference between them is the empirical acceptance prior. In practice a "
        "statute usually reaches further than a notice.",
        "The logistic models in the source found no statistically significant difference "
        "in acceptance across legal forms (χ²=5.7, df=4, p=.225). The track ordering is "
        "descriptive and the priors overlap substantially.",
        "Rejection types (수용곤란/중장기검토/기시행/대안제시/회신미확인) are reported for "
        "the pool of 2,681 non-accepted proposals only; applying the mix to one track is "
        "an allocation assumption.",
        "A proposal that is not accepted is modelled as a run with zero benefit and zero "
        "cost. Drafting, lobbying and delay costs are not counted.",
    ),
    references=(
        "이기영 (2026). 상향식 규제개혁 거버넌스에 관한 연구: 지방자치단체의 규제개혁을 "
        "중심으로 [박사학위논문, 서울대학교 행정대학원].",
        "Gormley, W. T. (1986). Regulatory issue networks in a federal system. Polity, 18(4), "
        "595-620.",
        "Neshkova, M. I. (2014). Salience and complexity in supranational policymaking. "
        "Policy Studies Journal.",
    ),
)


SCENARIOS: Mapping[str, PolicyScenario] = {
    scenario.key: scenario
    for scenario in (
        LOCAL_BUSINESS_REFORM,
        SANDBOX_PILOT,
        PLATFORM_CO_REGULATION,
        EMPIRICAL_3091,
    )
}


def available_scenarios() -> tuple[str, ...]:
    """Keys of the built-in scenarios, in presentation order."""
    return tuple(SCENARIOS)


def get_scenario(key: str) -> PolicyScenario:
    """Return one built-in scenario by key."""
    try:
        return SCENARIOS[key]
    except KeyError:
        options = ", ".join(SCENARIOS)
        raise KeyError(f"unknown scenario {key!r}; available: {options}") from None


def load_scenarios(keys: Iterable[str] | None = None) -> tuple[PolicyScenario, ...]:
    """Return the requested built-in scenarios, or all of them."""
    if keys is None:
        return tuple(SCENARIOS.values())
    selected = []
    for key in keys:
        scenario = get_scenario(key)
        if scenario not in selected:
            selected.append(scenario)
    return tuple(selected)
