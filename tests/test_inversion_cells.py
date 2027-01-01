"""specmod.inversion.cells: layouts, and the per-cell event limit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jax", reason="optional extra: specmod[inversion]")

from specmod.inversion.cells import (
    CellLayout,
    RegularGrid,
    VoronoiCells,
    limit_per_cell,
)


class TestRegularGrid:
    def test_cells_are_open_below_and_closed_above(self) -> None:
        grid = RegularGrid(((0.0, 1.0, 2.0), (0.0, 10.0)))
        labels = grid.assign(
            [[0.5, 5.0], [1.0, 5.0], [1.5, 10.0], [0.0, 5.0], [3.0, 5.0]]
        )
        assert labels.tolist() == [0, 0, 1, -1, -1]
        assert grid.shape == (2, 1)
        assert grid.centres.tolist() == [[0.5, 5.0], [1.5, 5.0]]

    def test_spanning_covers_every_point(self) -> None:
        rng = np.random.default_rng(0)
        points = rng.uniform(-5, 5, (200, 3))
        grid = RegularGrid.spanning(points, [4, 4, 2])
        labels = grid.assign(points)
        assert (labels >= 0).all()
        assert labels.max() < 32

    def test_the_axes_must_match(self) -> None:
        with pytest.raises(ValueError, match="3 coordinates"):
            RegularGrid(((0.0, 1.0), (0.0, 1.0))).assign([[0.5, 0.5, 0.5]])


class TestVoronoiCells:
    def test_points_go_to_the_nearest_seed(self) -> None:
        cells = VoronoiCells(np.array([[0.0, 0.0], [10.0, 0.0]]))
        assert cells.assign([[1.0, 1.0], [9.0, -1.0]]).tolist() == [0, 1]

    def test_even_cells_have_similar_areas(self) -> None:
        cells = VoronoiCells.even([(0.0, 1.0), (0.0, 1.0)], 16, seed=1)
        grid = np.stack(np.meshgrid(*[np.linspace(0, 1, 200)] * 2), axis=-1).reshape(
            -1, 2
        )
        counts = np.bincount(cells.assign(grid), minlength=16)
        assert counts.max() / counts.min() < 2.0
        rough = VoronoiCells.random([(0.0, 1.0), (0.0, 1.0)], 16, seed=1)
        random_counts = np.bincount(rough.assign(grid), minlength=16)
        assert counts.std() < random_counts.std()

    def test_seeds_give_different_layouts(self) -> None:
        a = VoronoiCells.even([(0.0, 1.0), (0.0, 1.0)], 8, seed=1)
        b = VoronoiCells.even([(0.0, 1.0), (0.0, 1.0)], 8, seed=2)
        assert not np.allclose(a.seeds, b.seeds)

    def test_both_are_layouts(self) -> None:
        assert isinstance(RegularGrid(((0.0, 1.0),)), CellLayout)
        assert isinstance(VoronoiCells(np.zeros((1, 2))), CellLayout)


def _observations() -> pd.DataFrame:
    """Three events in cell 0 with 3, 2 and 1 observations, one in cell 1."""
    rows = []
    for event, x, n in (("a", 0.2, 3), ("b", 0.4, 2), ("c", 0.6, 1), ("d", 1.5, 1)):
        rows.extend({"event": event, "x": x, "station": f"S{i}"} for i in range(n))
    return pd.DataFrame(rows)


class TestLimitPerCell:
    grid = RegularGrid(((0.0, 1.0, 2.0),))

    def test_events_with_most_observations_are_kept(self) -> None:
        selection = limit_per_cell(_observations(), self.grid, 2, coordinates=("x",))
        assert sorted(selection.table["event"].unique()) == ["a", "b", "d"]
        assert len(selection.table) == 6
        events = selection.events.set_index("event")
        assert events.loc["c", "kept"] == False  # noqa: E712
        assert events.loc["a", "rank"] == 3

    def test_a_rank_column(self) -> None:
        table = _observations().assign(
            quality=lambda t: t["event"].map({"a": 1, "b": 2, "c": 3, "d": 0})
        )
        selection = limit_per_cell(
            table, self.grid, 1, coordinates=("x",), rank="quality"
        )
        assert sorted(selection.table["event"].unique()) == ["c", "d"]

    def test_ties_go_to_the_first_label(self) -> None:
        table = pd.DataFrame({"event": ["q", "p"], "x": [0.5, 0.6]})
        selection = limit_per_cell(table, self.grid, 1, coordinates=("x",))
        assert selection.table["event"].tolist() == ["p"]

    def test_kept_events_stay(self) -> None:
        selection = limit_per_cell(
            _observations(), self.grid, 1, coordinates=("x",), keep=["c"]
        )
        assert sorted(selection.table["event"].unique()) == ["a", "c", "d"]

    def test_events_outside_are_dropped_or_kept(self) -> None:
        table = pd.concat([_observations(), pd.DataFrame({"event": ["z"], "x": [9.0]})])
        dropped = limit_per_cell(table, self.grid, 5, coordinates=("x",))
        kept = limit_per_cell(table, self.grid, 5, coordinates=("x",), outside="keep")
        assert "z" not in set(dropped.table["event"])
        assert "z" in set(kept.table["event"])

    def test_cells_from_a_column_or_a_function(self) -> None:
        table = _observations().assign(zone=lambda t: (t["x"] > 1).astype(int))
        by_column = limit_per_cell(table, "zone", 1)
        by_function = limit_per_cell(
            table, lambda points: (points[:, 0] > 1).astype(int), 1, coordinates=("x",)
        )
        assert (
            set(by_column.table["event"])
            == set(by_function.table["event"])
            == {"a", "d"}
        )

    def test_voronoi_cells_work_the_same_way(self) -> None:
        cells = VoronoiCells(np.array([[0.0], [1.5]]))
        selection = limit_per_cell(_observations(), cells, 1, coordinates=("x",))
        assert set(selection.table["event"]) == {"a", "d"}

    def test_missing_coordinates_are_named(self) -> None:
        with pytest.raises(ValueError, match="olon"):
            limit_per_cell(_observations(), self.grid, 1)
