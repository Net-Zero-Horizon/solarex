"""Land cover from ESA WorldCover 2021 (10 m).

The class at the centre of each cell gives its suitability score, and the
classes over the whole cell the share of it where a plant can be built.
"""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path

import numpy as np

from solarex.config import DEFAULT_LULC_SCORES, FLOATING_LULC_OVERRIDES

logger = logging.getLogger(__name__)

TILE_DEG = 3
TILE_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
            "ESA_WorldCover_10m_2021_v200_{}_Map.tif")
SEA = 0                # no data in the tiles, and no tile at all far from land
WATER = 80
DEFAULT_SCORE = 0.5    # where the land cover could not be read
SAMPLES = 300          # pixels read along each side of a cell, at most


def fetch_land_cover(
    grid_points: list[dict],
    resolution: float,
    scores: dict[int, float] | None = None,
    installation: str = "ground",
    max_workers: int = 4,
) -> tuple[list[float], list[float]]:
    """Suitability of the land cover of each cell.

    Parameters
    ----------
    grid_points : list[dict]
        The centres of the cells, with 'lat' and 'lon' keys.
    resolution : float
        Side of a cell in degrees.
    scores : dict or None
        Suitability (0-1) of each WorldCover class. None: the default scores.
    installation : str
        'ground' or 'floating' (only water is suitable).
    max_workers : int
        Tiles downloaded at the same time.

    Returns
    -------
    tuple[list[float], list[float]]
        The score of the class at the centre of each cell, and the share (0-1)
        of its area with a class that scores above zero. A tile that cannot be
        read counts as suitable, with a score of 0.5.
    """
    from concurrent.futures import ThreadPoolExecutor

    scores = dict(DEFAULT_LULC_SCORES if scores is None else scores)
    if installation == "floating":
        scores.update(FLOATING_LULC_OVERRIDES)
    scores[SEA] = scores.get(WATER, 0.0)
    suitable = [code for code, score in scores.items() if score > 0]

    half = resolution / 2
    by_tile: dict[tuple[int, int], list] = {}
    for i, pt in enumerate(grid_points):
        lat, lon = pt["lat"], pt["lon"]
        for south in _tiles(lat - half, lat + half):
            for west in _tiles(lon - half, lon + half):
                box = (max(lon - half, west), max(lat - half, south),
                       min(lon + half, west + TILE_DEG), min(lat + half, south + TILE_DEG))
                inside = south <= lat < south + TILE_DEG and west <= lon < west + TILE_DEG
                by_tile.setdefault((south, west), []).append(
                    (i, box, (lon, lat) if inside else None))

    def read(tile):
        try:
            return _read_tile(*tile, by_tile[tile], suitable)
        except Exception as exc:
            logger.warning("Land cover of the tile at %s not available, all of it "
                           "counts as suitable: %s", tile, exc)
            return [(1.0, None)] * len(by_tile[tile])

    centre = [DEFAULT_SCORE] * len(grid_points)
    share = [0.0] * len(grid_points)
    with ThreadPoolExecutor(max(1, min(max_workers, len(by_tile)))) as pool:
        for cells, values in zip(by_tile.values(), pool.map(read, by_tile)):
            for (i, box, _), (part, code) in zip(cells, values):
                share[i] += part * (box[2] - box[0]) * (box[3] - box[1]) / resolution ** 2
                if code is not None:
                    centre[i] = scores.get(code, DEFAULT_SCORE)
    return centre, [min(s, 1.0) for s in share]


def _tiles(low: float, high: float) -> range:
    """South or west edges of the tiles between two coordinates."""
    first = math.floor(low / TILE_DEG) * TILE_DEG
    return range(first, max(math.ceil(high / TILE_DEG) * TILE_DEG, first + TILE_DEG), TILE_DEG)


def _read_tile(south: int, west: int, cells: list, suitable: list[int]) -> list[tuple]:
    """For each ``(_, box, centre)`` of a tile, the share of the box
    (west, south, east, north) with a suitable class, and the class at the
    centre, None where the centre is in another tile."""
    import rasterio
    import requests
    from rasterio.windows import from_bounds

    name = (f"{'N' if south >= 0 else 'S'}{abs(south):02d}"
            f"{'E' if west >= 0 else 'W'}{abs(west):03d}")
    with tempfile.TemporaryDirectory(prefix="solarex_lulc_") as folder:
        path = Path(folder, f"{name}.tif")
        with requests.get(TILE_URL.format(name), timeout=60, stream=True) as resp:
            if resp.status_code == 404:
                return [(float(SEA in suitable), SEA if centre else None)
                        for _, _, centre in cells]
            resp.raise_for_status()
            with open(path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        with rasterio.open(path) as src:
            read = []
            for _, box, centre in cells:
                window = from_bounds(*box, src.transform)
                shape = tuple(max(1, min(SAMPLES, round(n))) for n in (window.height, window.width))
                classes = src.read(1, window=window, out_shape=shape)
                read.append((float(np.isin(classes, suitable).mean()),
                             int(next(src.sample([centre]))[0]) if centre else None))
            return read
