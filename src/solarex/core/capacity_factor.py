"""Solar PV hourly capacity factor computation.

Computes hourly CF time series of a tilted or tracking panel from weather
reanalysis data (:mod:`solarex.core.panel`), with the NOCT cell temperature
model and temperature-corrected power output.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_HOURS_PER_YEAR = 8760
_FEB29_START = 24 * (31 + 28)  # hour index where Feb 29 starts (1416)
_FEB29_END = _FEB29_START + 24  # hour index where Feb 29 ends (1440)


def compute_solar_hourly_cf(
    lat: float,
    lon: float,
    year: int,
    data_source: str = "open_meteo",
    efficiency: float = 0.20,
    gamma_pmax: float = -0.40,
    t_noct: float = 45.0,
    tilt: float | None = None,
    azimuth: float | None = None,
    tracking: str = "none",
) -> np.ndarray:
    """Hourly capacity factor of a PV panel at one place, from the weather of
    one year.

    Parameters
    ----------
    lat, lon : float
        Geographic coordinates (WGS84).
    year : int
        Calendar year of the weather.
    data_source : str
        ``"open_meteo"``, ``"era5"``, ``"nasa_power"`` or ``"era5_atlite"``
        (:mod:`solarex.data.sources`). Any other name is a ``ValueError``.
    efficiency : float
        Module STC efficiency (0-1), default 0.20.
    gamma_pmax : float
        Temperature coefficient of power (%/C), typically negative.
    t_noct : float
        Nominal operating cell temperature (C).
    tilt : float or None
        Panel tilt in degrees. None: the default orientation of the place,
        :func:`solarex.core.panel.default_tilt` towards the equator, whatever
        the azimuth.
    azimuth : float or None
        Panel azimuth in degrees (180 = south); with horizontal tracking, the
        direction of the axis. None: towards the equator.
    tracking : str
        Tracking mode: ``"none"``, ``"horizontal"``, ``"vertical"``, ``"dual"``.

    Returns
    -------
    np.ndarray
        8760 values in [0, 1], without 29 February, in the source's own time
        (:func:`solarex.data.sources.source_time_zone`): value *h* is the hour
        from *h* to *h* + 1. All zeros when the download failed.
    """
    from ..data.sources import fetch_solar
    from .panel import check_tracking, panel_cf

    check_tracking(tracking)
    weather = fetch_solar(lat, lon, year, data_source)
    if weather is None:
        logger.warning(
            "Failed to fetch %s solar data for (%.4f, %.4f) year %d, "
            "returning zeros.", data_source, lat, lon, year,
        )
        return np.zeros(_HOURS_PER_YEAR)
    ghi, temperature, stamps = weather
    if tilt is None and tracking != "horizontal":
        azimuth = None
    return panel_cf(
        ghi, temperature, lat, lon, year, data_source, stamps=stamps,
        tilt=tilt, azimuth=azimuth, tracking=tracking,
        efficiency=efficiency, gamma_pmax=gamma_pmax, t_noct=t_noct)


def _irradiance_to_hourly_cf(
    ghi_w: np.ndarray,
    temp_c: np.ndarray,
    efficiency: float,
    gamma_pmax: float,
    t_noct: float,
) -> np.ndarray:
    """Convert hourly irradiance on the panel and temperature to hourly
    capacity factors.

    Uses the NOCT cell temperature model with temperature derating.
    """
    ghi = np.asarray(ghi_w, dtype=float)
    temp = np.asarray(temp_c, dtype=float)

    # Cell temperature using NOCT model
    t_cell = temp + (t_noct - 20.0) / 800.0 * ghi

    # Temperature correction factor (gamma_pmax in %/C)
    temp_factor = 1.0 + (gamma_pmax / 100.0) * (t_cell - 25.0)
    temp_factor = np.clip(temp_factor, 0.0, 1.5)

    # CF = GHI/1000 * temp_factor (at STC, 1000 W/m2 gives CF=1)
    cf = (ghi / 1000.0) * temp_factor
    return np.clip(cf, 0.0, 1.0)


def normalize_to_8760(cf: np.ndarray) -> np.ndarray:
    """Ensure output has exactly 8760 hours (remove Feb 29 for leap years)."""
    n = len(cf)
    if n == _HOURS_PER_YEAR:
        return cf
    if n == 8784:
        return np.concatenate([cf[:_FEB29_START], cf[_FEB29_END:]])
    if n > _HOURS_PER_YEAR:
        return cf[:_HOURS_PER_YEAR]
    padded = np.zeros(_HOURS_PER_YEAR)
    padded[:n] = cf
    return padded
