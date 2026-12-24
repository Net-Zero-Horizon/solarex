import sys
import types

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def copernicus(monkeypatch, tmp_path):
    """A stand-in for atlite's ERA5 downloads. Every grid point has its own
    values; ``requests`` lists the boxes asked for."""
    xr = pytest.importorskip("xarray")
    requests = []

    class Cutout:
        def __init__(self, path, module, time, x, y):
            self.path, self.time, self.x, self.y = path, time, x, y
            self.data = types.SimpleNamespace(close=lambda: None)

        def prepare(self, features):
            if self.path.exists():
                return
            requests.append((self.y.start, self.x.start, self.y.stop, self.x.stop))
            grid = np.round(np.arange(-180, 180, 0.25), 9)
            x = grid[(grid >= self.x.start) & (grid <= self.x.stop)]
            y = grid[(grid >= self.y.start) & (grid <= self.y.stop)]
            assert len(x) > 1 and len(y) > 1       # atlite needs the grid's step
            time = pd.date_range(f"{self.time}-01-01", f"{self.time}-12-31 23:00", freq="h")
            shape = (len(time), len(y), len(x))
            value = lambda v: (("time", "y", "x"), np.broadcast_to(v, shape).copy())  # noqa: E731
            xr.Dataset({k: value(v) for k, v in self.values(features, time, y, x).items()},
                       coords={"time": time, "y": y, "x": x}).to_netcdf(self.path)

        @staticmethod
        def values(features, time, y, x):
            assert set(features) == {"influx", "temperature"}
            hour = time.hour.to_numpy()[:, None, None]
            return {"influx_direct": 10.0 * hour + y[:, None],
                    "influx_diffuse": 1.0 * hour + x,
                    "temperature": 273.15 + hour}

    monkeypatch.setitem(sys.modules, "atlite", types.SimpleNamespace(Cutout=Cutout))
    monkeypatch.setenv("SOLAREX_ERA5_DIR", str(tmp_path / "era5"))
    return requests
