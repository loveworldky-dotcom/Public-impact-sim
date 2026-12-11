"""policy-impact-sim -- a Monte Carlo policy and regulatory impact simulator.

Quick start::

    from policy_impact_sim import SimulationConfig, get_scenario, simulate_scenario

    result = simulate_scenario(get_scenario("sandbox_pilot"), SimulationConfig(runs=2000))
    print(result.best.name, round(result.best.npv.mean))
"""

from __future__ import annotations

from .empirical_priors import (
    EMPIRICAL_BASELINE,
    EMPIRICAL_TRACKS,
    acceptance_prior,
    baseline_summary,
    empirical_track,
    outcome_mix,
    prior_from_counts,
)
from .models import (
    AcceptancePrior,
    ConflictProfile,
    Distribution,
    DistributionKind,
    PolicyAlternative,
    PolicyScenario,
    Stakeholder,
    StakeholderProfile,
    beta,
    constant,
    lognormal,
    normal,
    triangular,
    uniform,
)
from .scenarios import (
    EMPIRICAL_3091,
    LOCAL_BUSINESS_REFORM,
    PLATFORM_CO_REGULATION,
    SANDBOX_PILOT,
    SCENARIOS,
    available_scenarios,
    get_scenario,
    load_scenarios,
)
from .simulator import (
    AlternativeResult,
    Estimate,
    ScenarioResult,
    SimulationConfig,
    StakeholderResult,
    simulate_scenario,
    simulate_scenarios,
    summarise,
)

__version__ = "0.2.1"

__all__ = [
    "__version__",
    # models
    "AcceptancePrior",
    "ConflictProfile",
    "Distribution",
    "DistributionKind",
    "PolicyAlternative",
    "PolicyScenario",
    "Stakeholder",
    "StakeholderProfile",
    "beta",
    "constant",
    "lognormal",
    "normal",
    "triangular",
    "uniform",
    # scenarios
    "LOCAL_BUSINESS_REFORM",
    "SANDBOX_PILOT",
    "PLATFORM_CO_REGULATION",
    "EMPIRICAL_3091",
    "SCENARIOS",
    "available_scenarios",
    "get_scenario",
    "load_scenarios",
    # empirical priors
    "EMPIRICAL_BASELINE",
    "EMPIRICAL_TRACKS",
    "acceptance_prior",
    "baseline_summary",
    "empirical_track",
    "outcome_mix",
    "prior_from_counts",
    # simulation
    "AlternativeResult",
    "Estimate",
    "ScenarioResult",
    "SimulationConfig",
    "StakeholderResult",
    "simulate_scenario",
    "simulate_scenarios",
    "summarise",
]
