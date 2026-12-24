# SolareX - Solar Resource eXchange

[![Tests](https://github.com/msotocalvo/solarex/actions/workflows/tests.yml/badge.svg)](https://github.com/msotocalvo/solarex/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/1175040710.svg)](https://doi.org/10.5281/zenodo.18898422)
[![Downloads](https://img.shields.io/pypi/dm/solarex)](https://pypi.org/project/solarex/)

A Python library for solar PV resource assessment, irradiance analysis,
temperature modeling, shading/bifacial analysis, MCDA site scoring, and
capacity factor computation.

## Installation

```bash
pip install solarex
```

With optional dependencies:

```bash
pip install solarex[regional]  # Results table and development zones
pip install solarex[era5]      # ERA5 from Copernicus, through atlite
pip install solarex[all]       # Everything
```

## Quick Start

```python
from solarex import (
    compute_peak_sun_hours,
    compute_gcr_shading_loss,
    compute_bifacial_gain,
    compute_pv_financials,
    SolarFinancialInputs,
)

# Financial analysis
inputs = SolarFinancialInputs(capacity_mw=50, capacity_factor=0.22)
result = compute_pv_financials(inputs)
print(f"LCOE: ${result.lcoe:.1f}/MWh, NPV: ${result.npv:,.0f}")

# Shading analysis
loss = compute_gcr_shading_loss(latitude=30, tilt=25, gcr=0.4)
print(f"Shading loss: {loss:.1%}")

# Bifacial gain
gain = compute_bifacial_gain(albedo=0.25, gcr=0.4, module_height=2.0, tilt=25)
print(f"Bifacial gain: {gain:.1%}")
```

Hourly profile of a panel:

```python
from solarex import compute_solar_hourly_cf

# Tilt and azimuth default to the latitude; tracking="horizontal" for one axis
cf = compute_solar_hourly_cf(23.1, -82.4, 2022, "era5", tilt=20, azimuth=180)
```

Every source uses the same panel: the horizontal radiation is split into its
direct and diffuse parts (Erbs) and taken to the panel (Hay-Davies).

## Weather sources

| `data_source` | Data | Account |
|---|---|---|
| `open_meteo` | Open-Meteo's best match: ERA5 up to 2016, ECMWF IFS (9 km) from 2017 | no |
| `era5` | ERA5 (0.25°), served by Open-Meteo | no |
| `nasa_power` | NASA POWER (MERRA-2) | no |
| `era5_atlite` | ERA5 from the Copernicus Climate Data Store, through atlite | yes |

Use `era5` for several years that cross 2016 and 2017: with `open_meteo` the
weather model changes between them. `era5_atlite` makes one request for the box
that holds all the places (`solarex.data.era5.download_era5`) and keeps the file
in `~/.cache/solarex/era5` (`SOLAREX_ERA5_DIR` changes it). Open-Meteo's free API is
for non-commercial use, with limits per minute, hour and day.

## Modules

- `solarex.core` - Irradiance, temperature, shading, bifacial, capacity factor
- `solarex.data` - Open-Meteo, NASA POWER, ERA5, terrain, LULC, module DB
- `solarex.economics` - Financial analysis and LCOE sensitivity
- `solarex.analysis` - MCDA engine and grid evaluation
- `solarex.regional` - Regional analyzer and zone generation

## License

MIT
