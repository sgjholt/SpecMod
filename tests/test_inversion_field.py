"""specmod.inversion.field, and the matrix-free solve.

A field q (attenuation, say) takes one value per cell. Each observation is
the field integrated along its straight path,

    d_r = Σ_c L_rc * q_c,

L_rc the length of path r in cell c. The tests check the path lengths by
geometry, the covariance and kriging against their definitions, and the
recovery of known fields (checkerboards and smooth random fields) from
synthetic d.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax", reason="optional extra: specmod[inversion]")
import jax.numpy as jnp

from specmod.inversion import (
    Problem,
    Projection,
    RegularGrid,
    Term,
    VoronoiCells,
    geodesic_distance_km,
    hard,
    soft,
)
from specmod.inversion.field import (
    Covariance,
    covariance_prior,
    field_table,
    geodesic_paths,
    krige,
    mean_field,
    path_integral,
    path_lengths,
)


class TestPathLengths:
    """L_rc on a 3 x 2 grid of unit cells, against lengths worked out by geometry."""

    grid = RegularGrid(((0.0, 1.0, 2.0, 3.0), (0.0, 1.0, 2.0)))

    def test_a_ray_along_a_row(self) -> None:
        """A path along y = 0.5 from x = 0 to 3 crosses cells 0, 2 and 4 (row 0),
        1 km in each.
        """
        lengths = path_lengths(self.grid, [[0.0, 0.5]], [[3.0, 0.5]], 6, step=0.1)
        assert lengths[0].tolist() == pytest.approx([1, 0, 1, 0, 1, 0])

    def test_rows_sum_to_the_length_inside(self) -> None:
        """For paths wholly inside the grid, each row of L sums to the path's length."""
        rng = np.random.default_rng(0)
        a = rng.uniform(0.01, 3, (50, 2)) * [1, 2 / 3]
        b = rng.uniform(0.01, 3, (50, 2)) * [1, 2 / 3]
        lengths = path_lengths(self.grid, a, b, 6, step=0.01)
        assert lengths.sum(axis=1) == pytest.approx(np.linalg.norm(b - a, axis=1))

    def test_pieces_outside_are_not_counted(self) -> None:
        """A path from x = -1 to 1 has 1 km inside the grid; only that is counted."""
        lengths = path_lengths(self.grid, [[-1.0, 0.5]], [[1.0, 0.5]], 6, step=0.01)
        assert lengths.sum() == pytest.approx(1.0, abs=0.01)

    def test_three_dimensions(self) -> None:
        """A vertical path through a 2 x 2 x 2 grid has 1 km in each of the two cells
        above its start.
        """
        cube = RegularGrid.from_bounds([(0, 2), (0, 2), (0, 2)], [3, 3, 3])
        lengths = path_lengths(
            cube, [[0.5, 0.5, 0.001]], [[0.5, 0.5, 2.0]], 8, step=0.01
        )
        assert lengths[0][[0, 1]].tolist() == pytest.approx([1.0, 1.0], abs=0.01)


class TestCovarianceAndKriging:
    """Covariance functions and kriging, against their definitions."""

    def test_kinds(self) -> None:
        """At a separation of one correlation length: sill*exp(-1)
        (exponential), exp(-1) (Gaussian), (1 + sqrt(3))*exp(-sqrt(3))
        (Matérn 3/2). An unknown kind raises.
        """
        assert Covariance(10.0, 2.0)(10.0) == pytest.approx(2 * np.exp(-1))
        assert Covariance(10.0, kind="gaussian")(10.0) == pytest.approx(np.exp(-1))
        m = Covariance(10.0, kind="matern32")(10.0)
        assert m == pytest.approx((1 + np.sqrt(3)) * np.exp(-np.sqrt(3)))
        with pytest.raises(ValueError, match="kind"):
            Covariance(1.0, kind="spherical")  # type: ignore[arg-type]

    def test_kriging_honours_the_data_and_reverts_far_away(self) -> None:
        """Without variances, kriging returns the data at the data points, with zero
        variance there. Far from every point, simple kriging returns its mean with
        the full sill as variance.
        """
        points = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        values = np.array([1.0, 2.0, 3.0])
        cov = Covariance(5.0)
        at_points, variance = krige(points, values, points, cov)
        assert at_points == pytest.approx(values, abs=1e-6)
        assert variance == pytest.approx(np.zeros(3), abs=1e-6)
        far, far_variance = krige(points, values, [[1e4, 1e4]], cov, mean=0.5)
        assert far[0] == pytest.approx(0.5)
        assert far_variance[0] == pytest.approx(1.0)

    def test_uncertain_values_are_trusted_less(self) -> None:
        """Values given a large variance pull the estimate less than exact ones."""
        points = np.array([[0.0], [1.0]])
        exact, _ = krige(points, [1.0, 1.0], [[0.0]], Covariance(1.0), mean=0.0)
        loose, _ = krige(
            points,
            [1.0, 1.0],
            [[0.0]],
            Covariance(1.0),
            mean=0.0,
            variances=[10.0, 10.0],
        )
        assert abs(loose[0]) < abs(exact[0])

    def test_the_prior_rows_give_the_inverse_covariance(self) -> None:
        """The prior's rows W*q satisfy |W*q|² = qᵀC⁻¹q, so as a soft constraint they
        add the Gaussian prior's cost.
        """
        centres = np.random.default_rng(1).uniform(0, 10, (12, 2))
        cov = Covariance(3.0, 2.0)
        rows = covariance_prior("q", centres, cov)
        q = np.random.default_rng(2).normal(size=12)
        white = np.asarray(rows({"q": jnp.asarray(q)}))
        c = cov.matrix(centres) + 1e-8 * 2.0 * np.eye(12)
        assert white @ white == pytest.approx(q @ np.linalg.solve(c, q), rel=1e-6)

    def test_mean_field_without_a_covariance_needs_layouts(self) -> None:
        """Without a covariance each target takes its cell's value, which needs the
        layouts; without them, mean_field raises.
        """
        layout = RegularGrid(((0.0, 1.0, 2.0),))
        field = mean_field(
            [(layout.centres, [1.0, 3.0])], [[0.5], [1.5]], layouts=[layout]
        )
        assert field.tolist() == [1.0, 3.0]
        with pytest.raises(ValueError, match="layout"):
            mean_field([(layout.centres, [1.0, 3.0])], [[0.5]])


class TestGeodesicPaths:
    """Paths sampled on the WGS84 ellipsoid and then projected, against straight
    lines drawn in the projection.

    A straight line between two projected points is not the projected geodesic:
    in an azimuthal equidistant projection centred on the data the two part by
    up to 0.2 km within 400 km of the centre, 3 km within 1,000 km and 24 km
    within 2,000 km. geodesic_paths cuts each path along the geodesic (or, in
    3D, the chord through the Earth), so its pieces lie on the path and carry
    its true length.
    """

    CENTRE = (10.0, 45.0)

    @staticmethod
    def _stray(radius_km: float, n: int = 60) -> float:
        """Largest distance, km, between the straight projected line and the
        projected geodesic, over ``n`` random pairs within ``radius_km`` of the
        centre, at 41 points along each."""
        import pyproj  # noqa: PLC0415

        geod = pyproj.Geod(ellps="WGS84")
        rng = np.random.default_rng(0)
        azimuth = rng.uniform(-180, 180, (2, n))
        distance = np.sqrt(rng.uniform(0, radius_km**2, (2, n))) * 1000
        lon, lat, _ = geod.fwd(
            np.full((2, n), TestGeodesicPaths.CENTRE[0]),
            np.full((2, n), TestGeodesicPaths.CENTRE[1]),
            azimuth,
            distance,
        )
        projection = Projection.centred_on(lon.ravel(), lat.ravel())
        paths = geodesic_paths(projection, lon[0], lat[0], lon[1], lat[1], step_km=10)
        ends = [projection.points(lon[k], lat[k]) for k in (0, 1)]
        worst = 0.0
        for i in range(n):
            on = paths.midpoints[paths.path == i]
            a, b = ends[0][i], ends[1][i]
            direction = (b - a) / np.linalg.norm(b - a)
            offset = on - a
            across = offset - np.outer(offset @ direction, direction)
            worst = max(worst, float(np.linalg.norm(across, axis=1).max()))
        return worst

    def test_straight_lines_stray_from_the_geodesic_with_distance(self) -> None:
        """Within 400 km the straight line stays within 0.3 km of the geodesic;
        within 2,000 km it strays by more than 15 km: why long paths are sampled
        on the ellipsoid."""
        assert self._stray(400.0) < 0.3
        assert self._stray(2000.0) > 15.0

    def test_pieces_add_up_to_the_geodesic(self) -> None:
        """Each path's pieces sum to its geodesic length, and no piece is longer
        than step_km."""
        lon1, lat1, lon2, lat2 = [5.0, 2.0], [44.0, 40.0], [20.0, 12.0], [47.0, 52.0]
        projection = Projection.centred_on([*lon1, *lon2], [*lat1, *lat2])
        paths = geodesic_paths(projection, lon1, lat1, lon2, lat2, step_km=5.0)
        assert paths.total_km() == pytest.approx(
            geodesic_distance_km(lon1, lat1, lon2, lat2), rel=1e-12
        )
        assert paths.length_km.max() <= 5.0

    def test_cells_are_counted_along_the_geodesic(self) -> None:
        """A 1,660 km east-west path at 60N, in a projection centred 1,100 km away
        at 50N: the projected geodesic bows more than 5 km from the straight line
        between its projected ends, and the straight line is about 10 km too long.
        On 5 km cells the geodesic crosses cells the straight line misses, and its
        lengths add up to the geodesic distance."""
        projection = Projection.centred_on([15.0], [50.0])
        paths = geodesic_paths(projection, [0.0], [60.0], [30.0], [60.0], step_km=1)
        a, b = projection.points([0.0, 30.0], [60.0, 60.0])
        unit = (b - a) / np.linalg.norm(b - a)
        offset = paths.midpoints - a
        assert np.abs(offset[:, 0] * unit[1] - offset[:, 1] * unit[0]).max() > 5.0

        grid = RegularGrid([np.arange(-1200, 1201, 5.0), np.arange(0, 1500, 5.0)])
        n = int(np.prod(grid.shape))
        along_geodesic = paths.lengths(grid, n)
        along_line = path_lengths(grid, a[None, :], b[None, :], n, step=1)
        geodesic = float(geodesic_distance_km(0.0, 60.0, 30.0, 60.0))
        assert along_geodesic.sum() == pytest.approx(geodesic, rel=1e-9)
        assert along_line.sum() - geodesic > 5.0
        assert ((along_geodesic > 0) & (along_line == 0)).sum() > 20

    def test_a_chord_passes_below_the_surface(self) -> None:
        """A straight 3D path between two surface points 1,000 km apart passes
        about L²/8R = 19.6 km below the surface half-way, and is shorter than
        the geodesic."""
        projection = Projection.centred_on([0.0, 12.0], [45.0, 45.0])
        surface = float(geodesic_distance_km(0.0, 45.0, 12.0, 45.0))
        chord = geodesic_paths(
            projection,
            [0.0],
            [45.0],
            [12.0],
            [45.0],
            start_depth_km=0.0,
            end_depth_km=0.0,
            step_km=1.0,
        )
        sag = surface**2 / (8 * 6371.0)
        assert chord.midpoints[:, 2].max() == pytest.approx(sag, rel=0.03)
        assert chord.total_km()[0] < surface

    def test_a_surface_path_keeps_depth_linear(self) -> None:
        """through="surface": depth runs linearly from 10 to 30 km along the
        geodesic, and the length combines the two."""
        projection = Projection.centred_on([0.0, 3.0], [45.0, 45.0])
        surface = float(geodesic_distance_km(0.0, 45.0, 3.0, 45.0))
        path = geodesic_paths(
            projection,
            [0.0],
            [45.0],
            [3.0],
            [45.0],
            start_depth_km=10.0,
            end_depth_km=30.0,
            step_km=1.0,
            through="surface",
        )
        depth = path.midpoints[:, 2]
        assert depth[0] == pytest.approx(10.0, abs=0.1)
        assert depth[-1] == pytest.approx(30.0, abs=0.1)
        assert np.diff(depth) == pytest.approx(
            np.full(depth.size - 1, depth[1] - depth[0])
        )
        assert path.total_km()[0] == pytest.approx(np.hypot(surface, 20.0), rel=1e-12)


def test_a_field_converts_back_to_longitude_and_latitude() -> None:
    """field_table inverts the projection: the origin of a projection centred
    on (-112, 41) is (-112, 41), and the CRS is kept with the values."""
    projection = Projection("+proj=aeqd +lat_0=41 +lon_0=-112 +datum=WGS84 +units=m")
    table = field_table(
        projection, [[0.0, 0.0], [10.0, 0.0]], [1.0, 2.0], variance=[0.1, 0.2]
    )
    assert table.loc[0, "lon"] == pytest.approx(-112.0)
    assert table.loc[0, "lat"] == pytest.approx(41.0)
    assert table.loc[1, "lon"] > -112.0
    assert table["value"].tolist() == [1.0, 2.0]
    assert "PROJCRS" in table.attrs["crs"]


class TestConjugateGradients:
    """The matrix-free solve on a linear problem with a ridge, y = X*b + ε."""

    def _problem(self, **kw: object) -> Problem:
        rng = np.random.default_rng(3)
        x = rng.normal(size=(40, 5))
        y = x @ np.arange(5.0) + rng.normal(0, 0.1, 40)
        return Problem(
            parameters={"b": list(range(5))},
            terms=[Term("linear", lambda p, d: jnp.asarray(x) @ p["b"])],
            data={"y": y},
            observed=y,
            **kw,  # type: ignore[arg-type]
        )

    def test_it_matches_the_dense_solve(self) -> None:
        """Conjugate gradients reach the direct solve's answer to 1e-8; they give no
        standard errors and skip the identifiability check.
        """
        ridge = [soft("ridge", lambda p: p["b"], 10.0)]
        dense = self._problem(constraints=ridge).solve()
        cg = self._problem(constraints=ridge).solve(algorithm="cg")
        assert cg.parameters["b"] == pytest.approx(dense.parameters["b"], abs=1e-8)
        assert np.isnan(cg.stderr["b"]).all()
        assert cg.identifiability is None

    def test_hard_constraints_are_refused(self) -> None:
        """A hard constraint is refused by name, never dropped."""
        problem = self._problem(constraints=[hard("fix", lambda p: p["b"][:1])])
        with pytest.raises(ValueError, match="cannot hold exact constraints"):
            problem.solve(algorithm="cg")


def _random_rays(n: int, size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` straight paths between uniformly random points in a square."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0, size, (n, 2)), rng.uniform(0, size, (n, 2))


class TestCheckerboards:
    """A known alternating pattern, synthetic data through the same paths, and the
    recovered pattern compared cell by cell. If the paths resolve the cells, the
    pattern comes back; if they smear it, the signs and the correlation drop.
    """

    @pytest.mark.parametrize("squares", [2, 4])
    def test_a_regular_grid_recovers_a_checkerboard(self, squares: int) -> None:
        """±1 squares of 8 or 4 cells across on a 16 x 16 grid of 5 km cells, 1,500
        random paths, noise 0.5. The recovered values correlate with the pattern
        above 0.9 and have its sign in more than 90% of cells.
        """
        grid = RegularGrid.from_bounds([(0, 80), (0, 80)], [17, 17])
        i, j = np.divmod(np.arange(256), 16)
        truth = np.where(
            ((i // (16 // squares)) + (j // (16 // squares))) % 2, 1.0, -1.0
        )
        a, b = _random_rays(1500, 80.0, seed=squares)
        lengths = path_lengths(grid, a, b, 256, step=0.5)
        rng = np.random.default_rng(0)
        data = lengths @ truth + rng.normal(0, 0.5, 1500)
        solution = Problem(
            parameters={"q": list(range(256))},
            terms=[Term("path", path_integral("q", lengths))],
            data={"y": data},
            observed=data,
            sigma=0.5,
            constraints=[soft("damping", lambda p: p["q"], 1.0)],
        ).solve()
        recovered = solution.parameters["q"]
        assert np.corrcoef(recovered, truth)[0, 1] > 0.9
        assert np.mean(np.sign(recovered) == truth) > 0.9

    def test_voronoi_cells_recover_a_checkerboard_of_their_own(self) -> None:
        """Thirty Voronoi cells, ±1 by quadrant, 800 paths, no noise: solved on the
        same cells, the pattern is recovered exactly.
        """
        cells = VoronoiCells.even([(0, 80), (0, 80)], 30, seed=4)
        truth = np.where(cells.centres[:, 0] > 40, 1.0, -1.0) * np.where(
            cells.centres[:, 1] > 40, 1.0, -1.0
        )
        a, b = _random_rays(800, 80.0, seed=5)
        lengths = path_lengths(cells, a, b, 30, step=0.5)
        data = lengths @ truth
        solution = Problem(
            parameters={"q": list(range(30))},
            terms=[Term("path", path_integral("q", lengths))],
            data={"y": data},
            observed=data,
        ).solve()
        assert solution.parameters["q"] == pytest.approx(truth, abs=1e-6)


def test_layout_means_and_the_prior_beat_one_layout() -> None:
    """The ways of recovering a smooth field, ranked.

    A Matérn 3/2 field (correlation length 20 km) on a 3 km grid, 600 random
    paths, noise 10% of the data. The error, relative to the field's standard
    deviation, is compared for one layout of 25 Voronoi cells kriged to the
    grid, the mean of eight such layouts, and the grid itself with the
    covariance as a prior. Each averages away more of the cell shapes' error
    than the one before, so the prior must beat the mean of layouts, and the
    mean must beat one layout.
    """
    size, n_fine = 60.0, 20
    fine = RegularGrid.from_bounds([(0, size), (0, size)], [n_fine + 1, n_fine + 1])
    centres = fine.centres
    cov = Covariance(length=20.0, kind="matern32")
    rng = np.random.default_rng(7)
    c = cov.matrix(centres) + 1e-8 * np.eye(centres.shape[0])
    truth = np.linalg.cholesky(c) @ rng.standard_normal(centres.shape[0])
    a, b = _random_rays(600, size, seed=8)
    lengths = path_lengths(fine, a, b, centres.shape[0], step=0.5)
    sigma = 0.1 * (lengths @ truth).std()
    data = lengths @ truth + rng.normal(0, sigma, 600)

    def error(estimate: np.ndarray) -> float:
        return float(np.sqrt(np.mean((estimate - truth) ** 2)) / truth.std())

    def on_cells(seed: int) -> tuple[np.ndarray, np.ndarray]:
        cells = VoronoiCells.even([(0, size), (0, size)], 25, seed=seed)
        matrix = path_lengths(cells, a, b, 25, step=0.5)
        values = Problem(
            parameters={"q": list(range(25))},
            terms=[Term("path", path_integral("q", matrix))],
            data={"y": data},
            observed=data,
            sigma=sigma,
            constraints=[soft("damping", lambda p: p["q"], 0.5)],
        ).solve(scale_covariance=False)
        return cells.centres, values.parameters["q"]

    one = error(krige(*on_cells(0), centres, cov)[0])
    several = error(
        mean_field([on_cells(s) for s in range(8)], centres, covariance=cov)
    )
    prior = Problem(
        parameters={"q": list(range(centres.shape[0]))},
        terms=[Term("path", path_integral("q", lengths))],
        data={"y": data},
        observed=data,
        sigma=sigma,
        constraints=[soft("prior", covariance_prior("q", centres, cov), 1.0)],
    ).solve(algorithm="cg")
    with_prior = error(prior.parameters["q"])
    assert with_prior < several < one
