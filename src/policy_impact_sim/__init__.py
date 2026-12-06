"""policy-impact-sim -- a Monte Carlo policy and regulatory impact simulator.

Quick start::

    from policy_impact_sim import SimulationConfig, get_scenario, simulate_scenario

    result = simulate_scenario(get_scenario("sandbox_pilot"), SimulationConfig(runs=2000))
    print(result.best.name, round(result.best.npv.mean))
"""

from __future__ import annotations

from .models import (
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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # models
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
    "SCENARIOS",
    "available_scenarios",
    "get_scenario",
    "load_scenarios",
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
