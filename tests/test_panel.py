"""The PV panel is the same with every weather source, and at the right hour."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib
import pytest

from solarex import compute_solar_hourly_cf
from solarex.core import panel as sp
from solarex.core.capacity_factor import _irradiance_to_hourly_cf
from solarex.data.sources import source_time_zone

LAT, LON = 35.0, 137.0


def _clear_sky(lat, lon, year, zone, ends):
    """``(ghi, temperature)`` of a cloudless year, hourly means in *zone*
    stamped with the end or the start of their hour."""
    hours = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h", tz=zone)
    first = hours[0] - pd.Timedelta(hours=1 if ends else 0)
    fine = pd.date_range(first + pd.Timedelta(minutes=5), periods=6 * len(hours),
                         freq="10min")
    sun = pvlib.solarposition.get_solarposition(fine, lat, lon)
    ghi = pvlib.clearsky.haurwitz(sun["apparent_zenith"])["ghi"].to_numpy()
    return ghi.reshape(-1, 6).mean(axis=1), np.full(len(hours), 15.0)


def _weather(source, lat=LAT, lon=LON, year=2023):
    ends = source != "nasa_power"
    return _clear_sky(lat, lon, year, "UTC" if ends else source_time_zone("nasa_power", lon), ends)


def _day_centre(cf):
    day = cf.reshape(365, 24).mean(axis=0)
    return float((day * (np.arange(24) + 0.5)).sum() / day.sum())


# ── Orientation ─────────────────────────────────────────────────────────


def test_default_tilt_is_atlites_rule():
    orientation = pytest.importorskip("atlite.pv.orientation")
    xr = pytest.importorskip("xarray")
    lats = np.array([-60.0, -33.0, -10.0, 0.0, 22.5, 25.0, 25.5, 43.0, 50.0, 51.0])
    rule = orientation.make_latitude_optimal()(
        None, xr.DataArray(np.radians(lats), dims="y", coords={"y": lats}), None)
    np.testing.assert_allclose([sp.default_tilt(v) for v in lats],
                               np.degrees(rule["slope"].values), atol=1e-9)
    np.testing.assert_allclose([sp.panel_orientation(v)[1] for v in lats],
                               np.degrees(rule["azimuth"].values))


def test_each_angle_is_as_given_or_its_default():
    assert sp.panel_orientation(20.0) == (pytest.approx(17.4), 180.0)
    assert sp.panel_orientation(-20.0) == (pytest.approx(17.4), 0.0)
    assert sp.panel_orientation(20.0, tilt=0.0) == (0.0, 180.0)
    assert sp.panel_orientation(20.0, azimuth=90.0) == (pytest.approx(17.4), 90.0)


# ── Irradiance on the panel ─────────────────────────────────────────────


@pytest.mark.parametrize("source", ["open_meteo", "nasa_power"])
def test_a_flat_panel_gets_the_horizontal_radiation(source):
    ghi, temp = _weather(source)
    cf = sp.panel_cf(ghi, temp, LAT, LON, 2023, source, tilt=0.0)
    if source == "open_meteo":
        ghi = np.roll(ghi, -1)
    np.testing.assert_allclose(
        cf, _irradiance_to_hourly_cf(ghi, temp, 0.20, -0.40, 45.0), atol=1e-9)


def test_the_hourly_plane_follows_the_sun_inside_the_hour():
    """Hourly means taken to the panel with the mid-hour sun, against the mean
    of the same split and transposition every ten minutes."""
    ghi, _ = _weather("nasa_power")
    zone = source_time_zone("nasa_power", LON)
    mid = pd.date_range("2023-01-01 00:30", periods=8760, freq="h", tz=zone)
    fine = pd.date_range("2023-01-01 00:05", periods=6 * 8760, freq="10min", tz=zone)
    sun = pvlib.solarposition.get_solarposition(fine, LAT, LON)
    ghi_fine = pvlib.clearsky.haurwitz(sun["apparent_zenith"])["ghi"].to_numpy()
    hourly = sp.plane_irradiance(ghi, LAT, LON, mid, 27.0, 180.0)
    means = sp.plane_irradiance(ghi_fine, LAT, LON, fine, 27.0, 180.0)
    means = means.reshape(-1, 6).mean(axis=1)
    assert hourly.sum() == pytest.approx(means.sum(), rel=0.01)
    noon = np.arange(8760) % 24 == 12
    np.testing.assert_allclose(hourly[noon], means[noon], rtol=0.02)


@pytest.mark.parametrize("source", ["open_meteo", "nasa_power"])
def test_orientation_and_tracking_change_the_factor(source):
    ghi, temp = _weather(source)

    def annual(**k):
        return sp.panel_cf(ghi, temp, LAT, LON, 2023, source, **k).mean()

    flat, default = annual(tilt=0.0), annual()
    north, east = annual(azimuth=0.0), annual(azimuth=90.0)
    assert north < east < default and default > 1.05 * flat
    one_axis, vertical, dual = (annual(tracking=t)
                                for t in ("horizontal", "vertical", "dual"))
    assert default < one_axis < dual and default < vertical < dual
    # An axis along the parallel follows the sun's height, not its course.
    assert annual(tracking="horizontal", azimuth=90.0) < one_axis


def test_the_southern_hemisphere_faces_north():
    ghi, temp = _weather("open_meteo", lat=-LAT)
    default = sp.panel_cf(ghi, temp, -LAT, LON, 2023, "open_meteo")
    south = sp.panel_cf(ghi, temp, -LAT, LON, 2023, "open_meteo", azimuth=180.0)
    assert default.mean() > 1.2 * south.mean()


def test_unknown_names_are_refused():
    with pytest.raises(ValueError, match="tracking"):
        sp.panel_cf(np.zeros(8760), np.zeros(8760), 0, 0, 2023, "open_meteo",
                    tracking="tilted")
    with pytest.raises(ValueError, match="source"):
        compute_solar_hourly_cf(0, 0, 2023, "openmeteo")


# ── Hour ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("lon", [-79.5, 0.0, 137.0, 178.0])
def test_the_day_is_centred_on_solar_noon_with_each_source(lon):
    noon = 12.0 - (lon - 15.0 * round(lon / 15.0)) / 15.0
    shift = round(lon / 15.0)            # from UTC to the solar band of NASA POWER
    local = {}
    for source in ("open_meteo", "nasa_power"):
        cf = sp.panel_cf(*_weather(source, lon=lon), LAT, lon, 2023, source)
        local[source] = np.roll(cf, shift) if source == "open_meteo" else cf
        assert _day_centre(local[source]) == pytest.approx(noon, abs=0.05)
    # The same weather, whichever way it is stamped. The ends of the year
    # differ: a UTC year is not a year of local time.
    a, b = (local[s][24:-24] for s in ("open_meteo", "nasa_power"))
    np.testing.assert_allclose(a, b, atol=1e-3)


@pytest.mark.parametrize("year,hours", [(2023, 8760), (2024, 8784)])
def test_the_ends_of_the_year_and_the_leap_day(year, hours):
    """Radiation stamped ``k`` fills hour ``k - 1``; temperature stays."""
    ghi = np.zeros(hours)
    ghi[0], ghi[59 * 24], ghi[-1] = 100.0, 200.0, 300.0
    cf = sp.panel_cf(ghi, np.full(hours, 25.0), 0.0, 180.0, year, "open_meteo",
                     tilt=0.0, gamma_pmax=0.0)
    assert len(cf) == 8760
    at = {int(k): round(float(cf[k]), 6) for k in np.flatnonzero(cf)}
    assert at == {8759: 0.1, 59 * 24 - 1: 0.2, 8758: 0.3}

    cold = np.full(hours, 25.0)
    cold[12] = -15.0
    ghi = np.zeros(hours)
    ghi[13] = 500.0
    cf = sp.panel_cf(ghi, cold, 0.0, 0.0, year, "open_meteo", tilt=0.0)
    assert cf[12] == pytest.approx(
        _irradiance_to_hourly_cf([500.0], [-15.0], 0.20, -0.40, 45.0)[0])


def test_hours_left_out_by_the_source_stay_empty():
    """NASA POWER's fetch leaves out the hours without data."""
    ghi, temp = _weather("nasa_power")
    stamps = [t.strftime("%Y-%m-%dT%H:%M")
              for t in pd.date_range("2023-01-01", periods=8760, freq="h")]
    whole = sp.panel_cf(ghi, temp, LAT, LON, 2023, "nasa_power", stamps=stamps)
    keep = np.ones(8760, bool)
    keep[1000:1030] = False
    cf = sp.panel_cf(ghi[keep], temp[keep], LAT, LON, 2023, "nasa_power",
                     stamps=[s for s, k in zip(stamps, keep) if k])
    assert not cf[1000:1030].any()
    np.testing.assert_allclose(cf[keep], whole[keep])


# ── A place ─────────────────────────────────────────────────────────────


@pytest.fixture
def cloudless(monkeypatch):
    """The downloads answer with a cloudless year."""
    import solarex.data.sources as sources

    def fetch(lat, lon, year, source):
        ghi, temp = _weather(source, lat, lon, year)
        stamps = pd.date_range(f"{year}-01-01", periods=len(ghi), freq="h")
        return ghi, temp, stamps.strftime("%Y-%m-%dT%H:%M").tolist()

    monkeypatch.setattr(sources, "fetch_solar", fetch)


@pytest.mark.parametrize("source", ["open_meteo", "era5", "nasa_power", "era5_atlite"])
def test_a_place_gets_the_panel_with_every_source(cloudless, source):
    given = {"tilt": 60.0, "azimuth": 150.0, "efficiency": 0.2, "gamma_pmax": -0.3, "t_noct": 44.0}
    ghi, temp = _weather(source)
    np.testing.assert_allclose(
        compute_solar_hourly_cf(LAT, LON, 2023, source, **given),
        sp.panel_cf(ghi, temp, LAT, LON, 2023, source, **given))
    one_axis = compute_solar_hourly_cf(LAT, LON, 2023, source, tracking="horizontal")
    assert one_axis.mean() > 1.1 * compute_solar_hourly_cf(LAT, LON, 2023, source).mean()


def test_without_a_tilt_the_panel_faces_the_equator(cloudless):
    """An azimuth of 180 is the default of many callers: alone it must not turn
    a panel of the southern hemisphere away from the sun."""
    default = compute_solar_hourly_cf(-LAT, LON, 2023)
    np.testing.assert_array_equal(
        default, compute_solar_hourly_cf(-LAT, LON, 2023, azimuth=180.0))
    np.testing.assert_allclose(default, compute_solar_hourly_cf(
        -LAT, LON, 2023, tilt=sp.default_tilt(-LAT), azimuth=0.0))


def test_a_failed_download_is_all_zeros(monkeypatch):
    import solarex.data.sources as sources

    monkeypatch.setattr(sources, "fetch_solar", lambda *a: None)
    cf = compute_solar_hourly_cf(LAT, LON, 2023)
    assert cf.shape == (8760,) and not cf.any()
