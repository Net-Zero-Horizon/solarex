"""Regional solar PV resource assessment — SolarPVAnalyzer.

No Qt dependency. Uses threading + callbacks for async operation.

Phases:
1. Solar CF computation (0-30%)
2. DEM -> elevation + slope (30-50%)
3. LULC suitability (50-65%)
4. Distance to grid (65-70%)
5. MCDA scoring (70-90%)
6. Zone generation (90-100%)
"""

from __future__ import annotations

import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import numpy as np

from ..config import FLOATING_LULC_OVERRIDES, MCDAConfig, SolarConfig
from ..results import HourlyIrradianceData, SolarAnalysisSummary

logger = logging.getLogger(__name__)


class SolarPVAnalyzer:
    """Run solar PV resource assessment.

    Parameters
    ----------
    bounds : tuple
        (south, west, north, east) bounding box.
    solar_config : SolarConfig
        Assessment configuration.
    mcda_config : MCDAConfig
        MCDA configuration.
    transmission_lines : list or None
        Transmission line geometries for distance computation.
    polygon : shapely geometry or None
        Only the cells inside it are evaluated (needs shapely). None: the
        whole bounding box.
    """

    def __init__(
        self,
        bounds: tuple[float, float, float, float],
        solar_config: SolarConfig | None = None,
        mcda_config: MCDAConfig | None = None,
        transmission_lines: list | None = None,
        polygon: Any = None,
    ):
        self.south, self.west, self.north, self.east = bounds
        self.solar_config = solar_config or SolarConfig()
        self.mcda_config = mcda_config or MCDAConfig()
        self.transmission_lines = transmission_lines or []
        self.polygon = polygon
        self._cancelled = False
        self._hourly_data: dict = {}

    def cancel(self):
        """Request cancellation of a running analysis."""
        self._cancelled = True

    def run(
        self,
        on_progress: Callable[[int, str], None] | None = None,
        on_finished: Callable[[SolarAnalysisSummary], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> SolarAnalysisSummary:
        """Run analysis synchronously. Returns result directly."""
        try:
            result = self._analyze(on_progress)
            if on_finished:
                on_finished(result)
            return result
        except Exception as exc:
            logger.exception("SolarPVAnalyzer error")
            if on_error:
                on_error(str(exc))
            raise

    def run_async(
        self,
        on_progress: Callable[[int, str], None] | None = None,
        on_finished: Callable[[SolarAnalysisSummary], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> threading.Thread:
        """Run analysis in a background thread. Returns thread handle."""
        t = threading.Thread(
            target=self._run_impl,
            args=(on_progress, on_finished, on_error),
            daemon=True,
        )
        t.start()
        return t

    def _run_impl(self, on_progress, on_finished, on_error):
        try:
            result = self._analyze(on_progress)
            if not self._cancelled and on_finished:
                on_finished(result)
        except Exception as exc:
            logger.exception("SolarPVAnalyzer error")
            if on_error:
                on_error(str(exc))

    def _analyze(
        self, on_progress: Callable | None = None,
    ) -> SolarAnalysisSummary:
        cfg = self.solar_config
        mcda = self.mcda_config

        def _progress(pct, msg):
            if on_progress:
                on_progress(pct, msg)

        # -- Phase 1: Solar capacity factors --
        _progress(2, "Computing solar PV capacity factors...")
        grid_points = self._compute_capacity_factors(_progress)
        if self._cancelled:
            return self._empty_summary()

        if not grid_points:
            _progress(100, "No valid grid points in domain")
            return self._empty_summary()

        _progress(30, f"Computed CF for {len(grid_points)} grid points")
        if self._cancelled:
            return self._empty_summary()

        # -- Phase 2: Terrain (elevation + slope) --
        _progress(32, "Fetching terrain data...")
        try:
            from ..data.terrain import fetch_terrain
            elevations, slopes = fetch_terrain(
                grid_points, self.south, self.west, self.north, self.east,
                cfg.grid_resolution,
            )
        except Exception as exc:
            logger.warning("Terrain fetch failed: %s. Using defaults.", exc)
            elevations = [0.0] * len(grid_points)
            slopes = [0.0] * len(grid_points)

        for i, pt in enumerate(grid_points):
            pt["elevation"] = elevations[i]
            pt["slope"] = slopes[i]

        if self._cancelled:
            return self._empty_summary()
        _progress(50, "Terrain data processed")

        # -- Phase 3: LULC suitability --
        _progress(52, "Fetching LULC data...")
        try:
            from ..data.lulc import fetch_lulc
            scores_map = dict(mcda.lulc_scores)
            if cfg.installation == "floating":
                scores_map.update(FLOATING_LULC_OVERRIDES)
            lulc_scores = fetch_lulc(
                grid_points, self.south, self.west, self.north, self.east,
                scores=scores_map,
            )
        except Exception as exc:
            logger.warning("LULC fetch failed: %s. Using defaults.", exc)
            lulc_scores = [0.5] * len(grid_points)

        for i, pt in enumerate(grid_points):
            pt["lulc_score"] = lulc_scores[i]

        if self._cancelled:
            return self._empty_summary()
        _progress(65, "LULC data processed")

        # -- Phase 4: Distance to grid --
        _progress(67, "Computing distance to transmission grid...")
        from ..analysis.grid import compute_dist_to_grid
        for pt in grid_points:
            pt["dist_grid_km"] = compute_dist_to_grid(
                pt["lat"], pt["lon"],
                self.transmission_lines,
                self.south, self.north,
            )

        if self._cancelled:
            return self._empty_summary()
        _progress(70, "Grid distance computed")

        # -- Phase 5: MCDA scoring --
        _progress(72, f"Running MCDA ({mcda.method} weighting)...")
        from ..analysis.mcda import compute_mcda_scores

        criteria_dict = {
            name: {
                "enabled": c.enabled,
                "weight": c.weight,
                "direction": c.direction,
            }
            for name, c in mcda.criteria.items()
        }
        scores, weights = compute_mcda_scores(grid_points, criteria_dict, mcda.method)

        computed_weights = {}
        enabled_names = [n for n, c in mcda.criteria.items() if c.enabled]
        for j, name in enumerate(enabled_names):
            if j < len(weights):
                computed_weights[name] = float(weights[j])

        for i, pt in enumerate(grid_points):
            pt["mcda_score"] = float(scores[i]) if i < len(scores) else 0.0

        _progress(90, "MCDA scoring complete")

        # -- Build summary --
        cf_vals = np.array([pt["capacity_factor"] for pt in grid_points])
        ghi_vals = np.array([pt["ghi_kwh_m2"] for pt in grid_points])
        mcda_vals = np.array([pt["mcda_score"] for pt in grid_points])
        feasible_mask = cf_vals >= cfg.min_capacity_factor

        if feasible_mask.any():
            cell_area_km2 = (
                cfg.grid_resolution * 111.32
                * cfg.grid_resolution * 111.32
                * math.cos(math.radians((self.south + self.north) / 2))
            )
            total_cap = int(feasible_mask.sum()) * cell_area_km2 * 30.0  # MW
        else:
            total_cap = 0.0

        feasible_mcda = mcda_vals[feasible_mask] if feasible_mask.any() else mcda_vals

        _progress(
            100,
            f"Analysis complete: {int(feasible_mask.sum())} feasible cells "
            f"(CF >= {cfg.min_capacity_factor:.0%})",
        )

        return SolarAnalysisSummary(
            total_cells=len(grid_points),
            feasible_cells=int(feasible_mask.sum()),
            cf_min=float(cf_vals.min()),
            cf_max=float(cf_vals.max()),
            cf_avg=float(cf_vals.mean()),
            ghi_avg=float(ghi_vals.mean()) if len(ghi_vals) > 0 else 0.0,
            mcda_score_min=float(feasible_mcda.min()) if len(feasible_mcda) > 0 else 0,
            mcda_score_max=float(feasible_mcda.max()) if len(feasible_mcda) > 0 else 0,
            total_capacity_mw=total_cap,
            computed_weights=computed_weights,
            results_gdf=self._results_table(grid_points),
            hourly_data=self._hourly_data if self._hourly_data else None,
        )

    # ------------------------------------------------------------------
    # Phase 1: Solar PV capacity factors
    # ------------------------------------------------------------------

    def _cells(self) -> list[tuple[float, float]]:
        """``(lat, lon)`` of the cells to evaluate: those of the bounding box,
        inside the polygon if there is one."""
        from ..analysis.grid import build_evaluation_grid

        lats, lons = build_evaluation_grid(
            self.south, self.west, self.north, self.east,
            self.solar_config.grid_resolution)
        cells = [(float(lat), float(lon)) for lat in lats for lon in lons]
        if self.polygon is None:
            return cells
        from shapely import contains_xy
        return [c for c in cells if contains_xy(self.polygon, c[1], c[0])]

    def _compute_capacity_factors(self, _progress) -> list[dict]:
        """One dict per cell with weather data: ``lat``, ``lon``, its mean
        ``capacity_factor`` and the yearly ``ghi_kwh_m2``."""
        from ..core.panel import check_tracking, panel_cf
        from ..data.sources import check_source, fetch_solar

        cfg = self.solar_config
        source = check_source(cfg.data_source)
        check_tracking(cfg.tracking)
        panel = cfg.panel
        cells = self._cells()
        if not cells:
            return []

        _progress(5, f"Fetching solar data ({source})...")
        if source == "era5_atlite":
            from ..data.era5 import download_era5
            download_era5(cells, cfg.year)

        def _one(cell):
            weather = fetch_solar(*cell, cfg.year, source)
            if weather is None:
                return cell, None, None
            ghi, temperature, stamps = weather
            cf = panel_cf(ghi, temperature, *cell, cfg.year, source,
                          stamps=stamps, **panel)
            return cell, float(cf.mean()), weather

        points: dict[tuple[float, float], dict] = {}
        with ThreadPoolExecutor(max_workers=min(cfg.effective_workers, len(cells))) as pool:
            futures = [pool.submit(_one, c) for c in cells]
            for done, future in enumerate(as_completed(futures), start=1):
                if self._cancelled:
                    pool.shutdown(wait=False, cancel_futures=True)
                    return []
                cell, cf, weather = future.result()
                if weather is not None:
                    ghi, temperature, stamps = weather
                    points[cell] = {
                        "lat": cell[0], "lon": cell[1], "capacity_factor": cf,
                        "ghi_kwh_m2": float(np.nansum(ghi)) / 1000.0}
                    self._hourly_data[cell] = HourlyIrradianceData(
                        timestamps=stamps, ghi=ghi, temperature=temperature)
                if done % max(1, len(cells) // 20) == 0:
                    _progress(5 + int(25 * done / len(cells)),
                              f"{source}: {done}/{len(cells)} points...")
        return [points[c] for c in cells if c in points]

    @staticmethod
    def _results_table(points: list[dict]):
        """The cells as a GeoDataFrame, or None without geopandas."""
        try:
            import geopandas as gpd
        except ImportError:
            logger.warning("No table of results per cell: it needs geopandas "
                           "(pip install solarex[regional]).")
            return None
        return gpd.GeoDataFrame(
            points, crs="EPSG:4326",
            geometry=gpd.points_from_xy([p["lon"] for p in points],
                                        [p["lat"] for p in points]))

    @staticmethod
    def _empty_summary() -> SolarAnalysisSummary:
        return SolarAnalysisSummary()
