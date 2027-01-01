"""specmod.inversion.geo: projections, against geodesics on WGS84.

Voronoi cells, kriging and path lengths measure straight-line distance in a
projection. The reference is the distance along the WGS84 ellipsoid
(pyproj.Geod). An azimuthal equidistant projection centred on the data
keeps projected distances close to it over a few hundred km; scaling
degrees by a fixed number of km per degree does not. The tests measure both,
so the default is chosen on numbers rather than by assumption.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyproj", reason="optional extra: specmod[inversion]")
pytest.importorskip("jax", reason="optional extra: specmod[inversion]")
import pyproj

from specmod.inversion import (
    Projection,
    VoronoiCells,
    geodesic_distance_km,
    limit_per_cell,
)

MAGNA = (-112.08, 40.75)


def _around(centre: tuple[float, float], radius_km: float, n: int, seed: int):  # type: ignore[no-untyped-def]
    """``n`` points within ``radius_km`` of ``centre``, uniform in area, placed
    along geodesics."""
    rng = np.random.default_rng(seed)
    azimuth = rng.uniform(0, 360, n)
    distance = radius_km * np.sqrt(rng.uniform(0, 1, n)) * 1000.0
    lon, lat, _ = pyproj.Geod(ellps="WGS84").fwd(
        np.full(n, centre[0]), np.full(n, centre[1]), azimuth, distance
    )
    return np.asarray(lon), np.asarray(lat)


def _flat_km(lon, lat, lon0, lat0):  # type: ignore[no-untyped-def]
    """The flat scaling the projection replaces: 111.19 km per degree, the
    longitude scaled by cos(latitude of the centre)."""
    k = 2 * np.pi * 6371.0 / 360.0
    return (lon - lon0) * k * np.cos(np.radians(lat0)), (lat - lat0) * k


class TestDistances:
    """Projected distance minus geodesic distance, between random pairs of
    points within 400 km of Magna."""

    @pytest.fixture(scope="class")
    @staticmethod
    def pairs():  # type: ignore[no-untyped-def]
        lon1, lat1 = _around(MAGNA, 400.0, 3000, seed=1)
        lon2, lat2 = _around(MAGNA, 400.0, 3000, seed=2)
        return lon1, lat1, lon2, lat2, geodesic_distance_km(lon1, lat1, lon2, lat2)

    def _error(self, pairs, forward) -> float:  # type: ignore[no-untyped-def]
        lon1, lat1, lon2, lat2, truth = pairs
        x1, y1 = forward(lon1, lat1)
        x2, y2 = forward(lon2, lat2)
        return float(np.max(np.abs(np.hypot(x2 - x1, y2 - y1) - truth)))

    def test_the_centred_equidistant_projection(self, pairs) -> None:  # type: ignore[no-untyped-def]
        """The default: largest error under 0.3 km over pairs up to 800 km
        apart."""
        lon1, lat1, lon2, lat2, _ = pairs
        p = Projection.centred_on(np.r_[lon1, lon2], np.r_[lat1, lat2])
        assert self._error(pairs, p.forward) < 0.3

    def test_a_named_crs(self) -> None:
        """UTM zone 12N, by EPSG code, converts from metres to km."""
        p = Projection("EPSG:32612")
        x, _ = p.forward([-111.0], [0.0])
        assert x[0] == pytest.approx(500.0, abs=1e-6)  # the zone's false easting

    def test_flat_scaling_is_much_worse(self, pairs) -> None:  # type: ignore[no-untyped-def]
        """Degrees times a fixed km per degree: errors of more than 10 km at
        this size, which is why it is not used."""
        lon1, lat1, lon2, lat2, _ = pairs
        lon0, lat0 = np.mean(np.r_[lon1, lon2]), np.mean(np.r_[lat1, lat2])
        error = self._error(pairs, lambda lo, la: _flat_km(lo, la, lon0, lat0))
        assert error > 10.0


class TestProjection:
    def test_the_round_trip_is_exact(self) -> None:
        """Forward then inverse returns the longitudes and latitudes to 1e-9
        degrees."""
        lon, lat = _around(MAGNA, 300.0, 200, seed=3)
        p = Projection.centred_on(lon, lat)
        back = p.inverse(*p.forward(lon, lat))
        assert back[0] == pytest.approx(lon, abs=1e-9)
        assert back[1] == pytest.approx(lat, abs=1e-9)

    def test_the_centre_maps_to_the_origin(self) -> None:
        p = Projection.centred_on([-112.0, -112.0], [40.0, 42.0])
        x, y = p.forward([-112.0], [41.0])
        assert (abs(x[0]), abs(y[0])) == pytest.approx((0.0, 0.0), abs=0.2)

    def test_points_across_the_antimeridian_are_centred_on_it(self) -> None:
        """Points at 179 E and 179 W are centred near 180, not on 0."""
        p = Projection.centred_on([179.0, -179.0], [0.0, 0.0])
        x, _ = p.forward([179.0, -179.0], [0.0, 0.0])
        assert np.abs(x).max() < 200.0

    def test_other_units_are_converted(self) -> None:
        """A projection in km gives the same numbers as one in metres."""
        metres = Projection("+proj=aeqd +lat_0=40 +lon_0=-112 +datum=WGS84 +units=m")
        km = Projection("+proj=aeqd +lat_0=40 +lon_0=-112 +datum=WGS84 +units=km")
        a, b = metres.forward([-111.0], [41.0]), km.forward([-111.0], [41.0])
        assert a[0] == pytest.approx(b[0])

    def test_a_geographic_crs_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a projected CRS"):
            Projection("EPSG:4326")

    def test_the_crs_is_kept_as_wkt(self) -> None:
        assert "PROJCRS" in Projection("EPSG:32612").to_wkt()


class TestVoronoiInKilometres:
    """Voronoi cells measure Euclidean distance, so they work in a projection."""

    def _events(self) -> pd.DataFrame:
        lon, lat = _around(MAGNA, 100.0, 60, seed=4)
        depth = np.random.default_rng(5).uniform(0, 15, 60)
        return pd.DataFrame(
            {
                "event": [f"e{i}" for i in range(60)],
                "longitude": lon,
                "latitude": lat,
                "depth_km": depth,
            }
        )

    def test_even_cells_over_longitude_and_latitude(self) -> None:
        """Cells built from longitude and latitude keep their projection, and
        their seeds convert back to points near the data."""
        events = self._events()
        cells = VoronoiCells.even_over(
            events["longitude"], events["latitude"], 6, seed=0
        )
        assert cells.projection is not None
        lon, lat = cells.centres_lonlat()
        assert np.all(np.abs(lon - MAGNA[0]) < 2)
        assert np.all(np.abs(lat - MAGNA[1]) < 2)

    def test_limit_per_cell_projects_first(self) -> None:
        """With a projection on the cells, the fit table's longitude, latitude
        and depth are projected to km and every event lands in a cell."""
        events = self._events()
        cells = VoronoiCells.even_over(
            events["longitude"],
            events["latitude"],
            6,
            depth_km=events["depth_km"],
            seed=0,
        )
        selection = limit_per_cell(events, cells, 3)
        assert (selection.events["cell"] >= 0).all()
        assert selection.events.groupby("cell")["kept"].sum().max() <= 3

    def test_longitude_and_latitude_without_a_projection_are_refused(self) -> None:
        """Seeds in km and coordinates in degrees would mix a degree with a km
        of depth; that raises."""
        events = self._events()
        cells = VoronoiCells(np.zeros((2, 3)))
        with pytest.raises(ValueError, match="longitude and latitude"):
            limit_per_cell(events, cells, 3)

    def test_degree_like_values_warn(self) -> None:
        """Unnamed coordinates whose values fit degrees over a small area warn."""
        events = self._events().rename(columns={"longitude": "a", "latitude": "b"})
        cells = VoronoiCells(np.array([[-112.0, 40.0], [-111.0, 41.0]]))
        with pytest.warns(UserWarning, match="longitude and latitude"):
            limit_per_cell(events, cells, 3, coordinates=("a", "b"))

    def test_kilometres_pass_quietly(self) -> None:
        """Coordinates already in km, spanning more than degrees could, do not
        warn."""
        events = pd.DataFrame(
            {"event": ["a", "b"], "x": [0.0, 300.0], "y": [0.0, 250.0]}
        )
        cells = VoronoiCells(np.array([[0.0, 0.0], [300.0, 250.0]]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            limit_per_cell(events, cells, 1, coordinates=("x", "y"))


def test_yellowstone_paths_against_geodesics() -> None:
    """The 7,728 Yellowstone event-to-station paths (the reference data's
    events and stations): in the centred equidistant projection the largest
    difference from the WGS84 geodesic is under 0.01 km; UTM zone 12N is
    under 0.1 km; flat km-per-degree scaling is over 1 km."""
    from pathlib import Path  # noqa: PLC0415

    reference = (
        Path(__file__).resolve().parents[1] / "studies/ypml_recalibration/reference"
    )
    rows = (
        pd.read_csv(reference / "amplitudes.csv")
        .merge(pd.read_csv(reference / "events.csv"), on="Evid")
        .merge(pd.read_csv(reference / "stations.csv"), on=["Net", "Sta"])
    )
    truth = geodesic_distance_km(
        rows["EqLon"], rows["EqLat"], rows["SLon"], rows["SLat"]
    )
    lon = np.r_[rows["EqLon"], rows["SLon"]]
    lat = np.r_[rows["EqLat"], rows["SLat"]]

    def error(forward) -> float:  # type: ignore[no-untyped-def]
        x1, y1 = forward(rows["EqLon"].to_numpy(), rows["EqLat"].to_numpy())
        x2, y2 = forward(rows["SLon"].to_numpy(), rows["SLat"].to_numpy())
        return float(np.max(np.abs(np.hypot(x2 - x1, y2 - y1) - truth)))

    assert error(Projection.centred_on(lon, lat).forward) < 0.01
    assert error(Projection("EPSG:32612").forward) < 0.1
    assert error(lambda lo, la: _flat_km(lo, la, lon.mean(), lat.mean())) > 1.0
