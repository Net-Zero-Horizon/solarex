"""Core solar PV computation modules."""

from .bifacial import compute_bifacial_gain
from .capacity_factor import compute_solar_hourly_cf, normalize_to_8760
from .irradiance import (
    compute_clearness_index,
    compute_diurnal_irradiance,
    compute_monthly_irradiance,
    compute_peak_sun_hours,
    compute_performance_ratio,
)
from .panel import default_tilt, panel_cf, panel_orientation
from .shading import compute_gcr_curve, compute_gcr_shading_loss
from .temperature import compute_temp_analysis

__all__ = [
    "compute_peak_sun_hours",
    "compute_clearness_index",
    "compute_diurnal_irradiance",
    "compute_monthly_irradiance",
    "compute_performance_ratio",
    "compute_temp_analysis",
    "compute_gcr_shading_loss",
    "compute_gcr_curve",
    "compute_bifacial_gain",
    "compute_solar_hourly_cf",
    "normalize_to_8760",
    "default_tilt",
    "panel_cf",
    "panel_orientation",
]
