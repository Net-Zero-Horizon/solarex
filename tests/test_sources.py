"""Each weather source asks for its own data."""

import numpy as np
import pytest

from solarex.data import era5
from solarex.data.sources import SOURCES, check_source, fetch_solar, source_time_zone


class _Answer:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_names():
    assert [check_source(s) for s in SOURCES] == list(SOURCES)
    for bad in ("era5_cds", "openmeteo", ""):
        with pytest.raises(ValueError, match="source"):
            fetch_solar(0.0, 0.0, 2023, bad)


@pytest.mark.parametrize("lon,zone", [(0.0, "UTC"), (-82.4, "Etc/GMT+5"), (139.7, "Etc/GMT-9")])
def test_nasa_power_is_in_solar_time_and_the_others_in_utc(lon, zone):
    assert source_time_zone("nasa_power", lon) == zone
    assert {source_time_zone(s, lon) for s in SOURCES if s != "nasa_power"} == {"UTC"}


@pytest.mark.parametrize("source,model", [("open_meteo", None), ("era5", "era5")])
def test_open_meteo_serves_its_best_match_and_era5(monkeypatch, source, model):
    import requests

    asked = {}

    def get(url, params, timeout):
        asked.update(params)
        return _Answer({"hourly": {"shortwave_radiation": [0.0, 5.0],
                                   "temperature_2m": [20.0, 21.0],
                                   "time": ["2022-01-01T00:00", "2022-01-01T01:00"]}})

    monkeypatch.setattr(requests, "get", get)
    ghi, temperature, stamps = fetch_solar(23.1, -82.4, 2022, source)
    assert asked.get("models") == model and asked["timezone"] == "UTC"
    assert ghi.tolist() == [0.0, 5.0] and stamps[1] == "2022-01-01T01:00"


@pytest.mark.parametrize("place,cell", [
    ((23.13, -82.38), (23.25, -82.5)), ((18.0, -76.8), (18.0, -76.75)),
    ((-33.0, 179.95), (-33.0, -180.0)), ((89.99, 0.0), (89.75, 0.0))])
def test_the_nearest_grid_point(place, cell):
    assert era5.era5_cell(*place) == cell


def test_copernicus_gives_the_nearest_cell(copernicus):
    # No grid point lies within 0.05 degrees of Havana
    ghi, temperature, stamps = fetch_solar(23.13, -82.38, 2022, "era5_atlite")
    hour = np.arange(8760) % 24
    np.testing.assert_allclose(ghi, 11.0 * hour + 23.25 - 82.5)
    np.testing.assert_allclose(temperature, hour, atol=1e-9)
    assert (stamps[0], stamps[-1]) == ("2022-01-01T00:00", "2022-12-31T23:00")


def test_one_request_for_all_the_places_and_the_file_is_kept(copernicus):
    places = [(20.0, -76.0), (23.13, -82.38), (21.4, -79.0)]
    path = era5.download_era5(places, 2022)
    for lat, lon in places:
        assert era5.download_era5([(lat, lon)], 2022) == path
        fetch_solar(lat, lon, 2022, "era5_atlite")
    assert len(copernicus) == 1
    south, west, north, east = copernicus[0]
    assert south < 20.0 and west < -82.5 and north > 23.25 and east > -76.0
    era5.download_era5([(18.0, -76.8)], 2022)      # out of the kept box
    era5.download_era5([places[0]], 2021)          # another year
    assert len(copernicus) == 3


def test_copernicus_without_atlite_says_what_to_install(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "atlite", None)
    with pytest.raises(ImportError, match=r"solarex\[era5\]"):
        era5.download_era5([(0.0, 0.0)], 2022)
