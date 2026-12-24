"""Land cover of the cells, read from simulated WorldCover tiles of 3 degrees."""

import numpy as np
import pytest

from solarex.data.lulc import fetch_land_cover

rasterio = pytest.importorskip("rasterio")
requests = pytest.importorskip("requests")

GRASS, TOWN, WATER, NO_DATA = 30, 50, 80, 0


@pytest.fixture
def tiles(monkeypatch, tmp_path):
    """N18W078: a town in its south-west quarter, the sea without data in the
    north, grass elsewhere. N18W075 is open sea; N18W072 cannot be read."""
    classes = np.full((300, 300), GRASS, dtype="uint8")
    classes[150:, :150] = TOWN
    classes[:75] = NO_DATA
    path = tmp_path / "tile.tif"
    with rasterio.open(path, "w", driver="GTiff", width=300, height=300, count=1, dtype="uint8",
                       crs="EPSG:4326", transform=rasterio.transform.from_origin(
                           -78, 21, 0.01, 0.01)) as dst:
        dst.write(classes, 1)

    class Response:
        def __init__(self, url):
            self.status_code = 404 if "N18W075" in url else 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            return [path.read_bytes()]

    asked = []

    def get(url, **k):
        asked.append(url.split("_")[-2])
        if "N18W072" in url:
            raise requests.ConnectionError("no network")
        return Response(url)

    monkeypatch.setattr(requests, "get", get)
    return asked


def _read(*cells, resolution=1.0, **k):
    return fetch_land_cover([{"lat": a, "lon": o} for a, o in cells], resolution, **k)


def test_the_share_of_each_cell_with_a_suitable_class(tiles):
    centre, share = _read((18.5, -77.5), (18.5, -76.6), (19.75, -76.5), (20.5, -75.5))
    grass = 0.9
    assert centre == [0.0, 0.0, grass, 0.0]
    np.testing.assert_allclose(share, [0.0, 0.4, 0.875, 0.25], atol=0.02)
    assert tiles == ["N18W078"]


def test_only_water_is_suitable_floating(tiles):
    centre, share = _read((19.75, -76.5), (20.5, -75.5), (19.5, -73.5), installation="floating")
    assert centre == [0.0, 0.8, 0.8]
    np.testing.assert_allclose(share, [0.0, 0.75, 1.0], atol=0.02)


def test_a_cell_over_two_tiles(tiles):
    """Half of it on the grass of a tile, half on the open sea of the next."""
    centre, share = _read((19.5, -75.0))
    assert centre == [0.0] and share == [pytest.approx(0.5, abs=0.02)]
    assert sorted(tiles) == ["N18W075", "N18W078"]


def test_an_unread_tile_counts_as_suitable(tiles, caplog):
    assert _read((19.5, -70.5)) == ([0.5], [1.0])
    assert "N18W072" not in caplog.text and "not available" in caplog.text


def test_the_scores_given_decide(tiles):
    assert _read((18.5, -77.5), scores={TOWN: 0.3, GRASS: 0.0}) == ([0.3], [1.0])
