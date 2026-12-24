"""
SolareX -- Solar Resource eXchange

A Python library for solar PV resource assessment, irradiance analysis,
temperature modeling, shading/bifacial analysis, MCDA site scoring, and
capacity factor computation.

Modules:
- solarex.core: Irradiance, temperature, shading, bifacial, capacity factor
- solarex.data: Open-Meteo, NASA POWER, ERA5, terrain, LULC, module DB
- solarex.economics: Financial analysis and LCOE sensitivity
- solarex.analysis: MCDA engine and grid evaluation
- solarex.regional: Regional analyzer and zone generation
"""

__version__ = "0.2.0"
__author__ = "SolareX Development Team"

from .config import (
    DEFAULT_LULC_SCORES,
    CriterionConfig,
    MCDAConfig,
    ModuleSpec,
    SolarConfig,
)
from .core.bifacial import compute_bifacial_gain
from .core.irradiance import (
    compute_clearness_index,
    compute_diurnal_irradiance,
    compute_monthly_irradiance,
    compute_peak_sun_hours,
    compute_performance_ratio,
)
from .core.shading import compute_gcr_curve, compute_gcr_shading_loss
from .core.temperature import compute_temp_analysis

__all__ = [
    "__version__",
    # Config
    "CriterionConfig",
    "DEFAULT_LULC_SCORES",
    "MCDAConfig",
    "ModuleSpec",
    "SolarConfig",
    # Irradiance
    "compute_peak_sun_hours",
    "compute_clearness_index",
    "compute_diurnal_irradiance",
    "compute_monthly_irradiance",
    "compute_performance_ratio",
    # Temperature
    "compute_temp_analysis",
    # Shading
    "compute_gcr_shading_loss",
    "compute_gcr_curve",
    # Bifacial
    "compute_bifacial_gain",
]


def __getattr__(name):
    """Lazy import for heavy modules."""
    if name == "compute_solar_hourly_cf":
        from .core.capacity_factor import compute_solar_hourly_cf
        return compute_solar_hourly_cf
    if name == "SolarPVAnalyzer":
        from .regional.analyzer import SolarPVAnalyzer
        return SolarPVAnalyzer
    if name in ("compute_pv_financials", "SolarFinancialInputs", "SolarFinancialResults"):
        from .economics import financial
        return getattr(financial, name)
    if name in ("default_tilt", "panel_cf", "panel_orientation"):
        from .core import panel
        return getattr(panel, name)
    if name == "fetch_solar":
        from .data.sources import fetch_solar
        return fetch_solar
    if name == "compute_pv_lcoe_sensitivity":
        from .economics.sensitivity import compute_pv_lcoe_sensitivity
        return compute_pv_lcoe_sensitivity
    if name == "compute_mcda_scores":
        from .analysis.mcda import compute_mcda_scores
        return compute_mcda_scores
    if name == "load_module_database":
        from .data.module_db import load_module_database
        return load_module_database
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
