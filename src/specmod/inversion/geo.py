"""Map projections for cells, kriging and ray paths, with pyproj.

Voronoi cells, kriging and path lengths measure straight-line distance, so
they need coordinates in km, not longitude and latitude. :class:`Projection`
converts between the two: by default an azimuthal equidistant projection on
WGS84 centred on the data, which keeps distances from the centre exact and
others close over a few hundred km; or any projected CRS pyproj accepts.

Source-station distances and azimuths stay geodesic
(:func:`geodesic_distance_km`, and :func:`specmod.preprocess.with_distance`):
a projection's grid north is not true north away from its centre.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["Projection", "geodesic_distance_km"]


def _require_pyproj() -> Any:
    try:
        import pyproj  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "projections need pyproj. Install it with `pip install specmod[inversion]`."
        ) from error
    return pyproj


def _centre(lon: NDArray[np.float64], lat: NDArray[np.float64]) -> tuple[float, float]:
    """The mean direction of the points on the sphere, as longitude and latitude,
    so a set straddling the antimeridian is centred correctly."""
    lam, phi = np.radians(lon), np.radians(lat)
    x = np.mean(np.cos(phi) * np.cos(lam))
    y = np.mean(np.cos(phi) * np.sin(lam))
    z = np.mean(np.sin(phi))
    return float(np.degrees(np.arctan2(y, x))), float(
        np.degrees(np.arctan2(z, np.hypot(x, y)))
    )


@dataclass(frozen=True)
class Projection:
    """Longitude and latitude (WGS84) to east and north in km, and back.

    ``crs`` is anything :class:`pyproj.CRS` accepts for a projected system:
    ``"EPSG:32612"``, a PROJ string, WKT. A geographic CRS, in degrees, is
    refused. :meth:`centred_on` builds the default, an azimuthal equidistant
    projection on WGS84 centred on the data.
    """

    crs: Any
    _forward: Any = field(init=False, repr=False, compare=False)
    _inverse: Any = field(init=False, repr=False, compare=False)
    _to_km: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pyproj = _require_pyproj()
        crs = pyproj.CRS.from_user_input(self.crs)
        if not crs.is_projected:
            raise ValueError(
                f"{crs.name} is not a projected CRS; distances need a projection in "
                f"metres or km, such as Projection.centred_on(lon, lat)"
            )
        factor = crs.axis_info[0].unit_conversion_factor
        object.__setattr__(self, "crs", crs)
        object.__setattr__(self, "_to_km", float(factor) / 1000.0)
        wgs84 = pyproj.CRS.from_epsg(4326)
        object.__setattr__(
            self, "_forward", pyproj.Transformer.from_crs(wgs84, crs, always_xy=True)
        )
        object.__setattr__(
            self, "_inverse", pyproj.Transformer.from_crs(crs, wgs84, always_xy=True)
        )

    @classmethod
    def centred_on(cls, lon: ArrayLike, lat: ArrayLike) -> Projection:
        """Azimuthal equidistant on WGS84, centred on the points' mean direction."""
        lon0, lat0 = _centre(
            np.asarray(lon, dtype=np.float64).ravel(),
            np.asarray(lat, dtype=np.float64).ravel(),
        )
        return cls(
            f"+proj=aeqd +lat_0={lat0:.8f} +lon_0={lon0:.8f} "
            f"+datum=WGS84 +units=m +no_defs"
        )

    def forward(
        self, lon: ArrayLike, lat: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """East and north in km."""
        a, b = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
        x, y = self._forward.transform(np.atleast_1d(a), np.atleast_1d(b))
        shape = np.broadcast(a, b).shape
        return (
            np.asarray(x).reshape(shape) * self._to_km,
            np.asarray(y).reshape(shape) * self._to_km,
        )

    def inverse(
        self, east_km: ArrayLike, north_km: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Longitude and latitude, degrees."""
        a = np.asarray(east_km, dtype=np.float64) / self._to_km
        b = np.asarray(north_km, dtype=np.float64) / self._to_km
        lon, lat = self._inverse.transform(np.atleast_1d(a), np.atleast_1d(b))
        shape = np.broadcast(a, b).shape
        return np.asarray(lon).reshape(shape), np.asarray(lat).reshape(shape)

    def points(
        self, lon: ArrayLike, lat: ArrayLike, depth_km: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """One row per point: east and north in km, and depth in km if given."""
        east, north = self.forward(lon, lat)
        columns = [east, north]
        if depth_km is not None:
            columns.append(np.asarray(depth_km, dtype=np.float64))
        return np.stack(columns, axis=-1)

    def to_wkt(self) -> str:
        """The CRS as WKT, to store with results."""
        return str(self.crs.to_wkt())


def geodesic_distance_km(
    lon1: ArrayLike, lat1: ArrayLike, lon2: ArrayLike, lat2: ArrayLike
) -> NDArray[np.float64]:
    """Distance along the WGS84 ellipsoid, km."""
    pyproj = _require_pyproj()
    geod = pyproj.Geod(ellps="WGS84")
    arrays = [np.asarray(v, dtype=np.float64) for v in (lon1, lat1, lon2, lat2)]
    shape = np.broadcast(*arrays).shape
    flat = [np.broadcast_to(v, shape).ravel() for v in arrays]
    _, _, metres = geod.inv(*flat)
    return np.asarray(metres, dtype=np.float64).reshape(shape) / 1000.0
