"""The regional analysis: the panel of the configuration in each cell of the
domain, and a table that the development zones are made of."""

import numpy as np
import pytest

from solarex.config import CriterionConfig, MCDAConfig, SolarConfig
from solarex.core.panel import panel_cf
from solarex.regional.analyzer import SolarPVAnalyzer

shapely = pytest.importorskip("shapely")
pytest.importorskip("geopandas")

BOUNDS = (18.0, -78.0, 19.0, -76.0)
HOUR = np.arange(8760) % 24
STAMPS = (np.datetime64("2023-01-01T00") + np.arange(8760).astype("timedelta64[h]")).astype(
    str).tolist()


def _weather(lat, lon, year, source):
    ghi = np.clip(np.sin((HOUR - 12) / 12 * np.pi), 0, None) * (900 + 100 * (lat - 18))
    return ghi, np.full(8760, 25.0), STAMPS


@pytest.fixture
def world(monkeypatch):
    import solarex.data.lulc
    import solarex.data.sources
    import solarex.data.terrain

    monkeypatch.setattr(solarex.data.sources, "fetch_solar", _weather)
    monkeypatch.setattr(solarex.data.terrain, "fetch_terrain",
                        lambda pts, *a: ([10.0] * len(pts), [2.0] * len(pts)))
    monkeypatch.setattr(solarex.data.lulc, "fetch_lulc",
                        lambda pts, *a, scores: [0.9] * len(pts))


def test_each_cell_has_the_panel_and_its_row(world):
    cfg = SolarConfig(year=2023, grid_resolution=0.5, orientation="custom", tilt=40.0,
                      azimuth=150.0, tracking="none", data_source="era5")
    summary = SolarPVAnalyzer(BOUNDS, cfg).run()
    table = summary.results_gdf
    assert summary.total_cells == len(table) == 8 == len(summary.hourly_data)
    row = table.iloc[0]
    assert (row.geometry.x, row.geometry.y) == (row.lon, row.lat) == (-77.75, 18.25)
    want = panel_cf(*_weather(row.lat, row.lon, 2023, "era5")[:2], row.lat, row.lon, 2023,
                    "era5", tilt=40.0, azimuth=150.0)
    assert row.capacity_factor == pytest.approx(want.mean())
    assert {"elevation", "slope", "lulc_score", "dist_grid_km", "mcda_score",
            "ghi_kwh_m2"} <= set(table.columns)


def test_only_the_cells_of_the_polygon(world):
    triangle = shapely.Polygon([(-78.0, 18.0), (-76.0, 18.0), (-78.0, 19.0)])
    summary = SolarPVAnalyzer(BOUNDS, SolarConfig(year=2023, grid_resolution=0.5),
                              polygon=triangle).run()
    assert 0 < summary.total_cells < 8
    assert summary.results_gdf.within(triangle).all()
    empty = SolarPVAnalyzer(BOUNDS, SolarConfig(year=2023), polygon=shapely.Polygon()).run()
    assert empty.total_cells == 0


def test_the_criteria_order_the_cells(world):
    only = MCDAConfig(criteria={"capacity_factor": CriterionConfig(True, 1.0, "maximize"),
                                "slope": CriterionConfig(False)})
    table = SolarPVAnalyzer(BOUNDS, SolarConfig(year=2023, grid_resolution=0.5),
                            only).run().results_gdf
    assert table.loc[table.mcda_score.idxmax(), "lat"] == table.lat.max()


def test_the_zones_come_out_of_the_table(world):
    pytest.importorskip("sklearn")
    from solarex.regional.zones import generate_development_zones

    table = SolarPVAnalyzer(BOUNDS, SolarConfig(year=2023, grid_resolution=0.5)).run().results_gdf
    zones = generate_development_zones(table, 0.0, 0.0, 5.0, grid_resolution_deg=0.5)
    assert len(zones) >= 1 and zones.num_sites.sum() == len(table)


def test_copernicus_is_asked_once_for_the_domain(world, monkeypatch):
    import solarex.data.era5 as era5

    asked = []
    monkeypatch.setattr(era5, "download_era5", lambda cells, year: asked.append(list(cells)))
    SolarPVAnalyzer(BOUNDS, SolarConfig(year=2023, grid_resolution=0.5,
                                        data_source="era5_atlite")).run()
    assert [len(cells) for cells in asked] == [8]


def test_an_unknown_source_is_an_error(world):
    with pytest.raises(ValueError, match="source"):
        SolarPVAnalyzer(BOUNDS, SolarConfig(data_source="merra")).run()
