"""The weather sources and what each one's hourly values mean.

=============== ===================================================== =========
name            data                                                  hours
=============== ===================================================== =========
``open_meteo``  Open-Meteo's best match: ERA5 up to 2016, ECMWF IFS   UTC
                (9 km) from 2017
``era5``        ERA5 (0.25 degrees) served by Open-Meteo, no account  UTC
``nasa_power``  NASA POWER (MERRA-2)                                  solar
``era5_atlite`` ERA5 from the Copernicus Climate Data Store through   UTC
                atlite; needs an account (``~/.cdsapirc``)
=============== ===================================================== =========

Open-Meteo and ERA5 stamp a radiation mean with the *end* of its hour, NASA
POWER with its start. Temperature is the value at the stamp in all of them.
"""

from __future__ import annotations

import math

import numpy as np

SOURCES = ("open_meteo", "era5", "nasa_power", "era5_atlite")

#: Sources that stamp a radiation mean with the end of its hour.
END_STAMPED = ("open_meteo", "era5", "era5_atlite")


def check_source(name: str) -> str:
    """*name* if it is a weather source, else a ``ValueError``."""
    if name not in SOURCES:
        raise ValueError(f"Unknown weather source {name!r}: use one of {', '.join(SOURCES)}.")
    return name


def source_time_zone(source: str, lon: float) -> str:
    """Time zone of a source's hourly values at longitude *lon*.

    NASA POWER answers in local solar time: the fixed offset of the 15 degree
    band of longitude (``Etc/GMT+5`` is UTC-5)."""
    if check_source(source) != "nasa_power":
        return "UTC"
    hours = max(-12, min(12, math.floor((float(lon) + 7.5) / 15.0)))
    return f"Etc/GMT{-hours:+d}" if hours else "UTC"


def fetch_solar(
    lat: float, lon: float, year: int, source: str = "open_meteo",
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """``(ghi, temperature, timestamps)`` of one place and year from *source*:
    global horizontal irradiance (W/m2), air temperature (degrees C) and the
    ISO stamps in the source's own time. None when the download failed."""
    check_source(source)
    if source == "nasa_power":
        from .nasa_power import fetch_nasa_power_solar
        return fetch_nasa_power_solar(lat, lon, year)
    if source == "era5_atlite":
        from .era5 import fetch_era5_solar
        return fetch_era5_solar(lat, lon, year)
    from .open_meteo import fetch_open_meteo_solar
    if source == "era5":
        return fetch_open_meteo_solar(lat, lon, year, model="era5")
    return fetch_open_meteo_solar(lat, lon, year)
