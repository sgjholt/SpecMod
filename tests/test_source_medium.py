"""V_S and rho at each source depth, from the Western-US model, for Magna.

The Magna paper takes the medium in its moment equation from the WUS model of
Herrmann *et al.* (2011) at each event's depth. These tests pin the copy of
that model in ``studies/magna_2020/model/``, the ``model96`` reader, the depth
lookup with its fallback, and that the lookup reaches the event Mw.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from specmod.magnitude import (
    LayeredMedium,
    MediumConstants,
    event_magnitude,
    source_constants,
)

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studies" / "magna_2020"
MODEL = STUDY / "model" / "WUS.model96"
CATALOGUE = STUDY / "reference" / "CombinedCatalogFinal.csv"


def _study() -> ModuleType:
    spec = importlib.util.spec_from_file_location("magna_medium", STUDY / "medium.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _staged() -> Any:
    table = pd.DataFrame(
        {
            "id": ("UU.AAA..HHT", "UU.BBB..HHT", "UU.CCC..HHT"),
            "llpsp": (-6.0, -6.3, -6.5),
            "rhyp": (10.0, 20.0, 40.0),
        }
    )
    return SimpleNamespace(table=table, contributing=())


class TestTheModelFile:
    def test_it_is_the_copy_its_readme_pins(self) -> None:
        digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
        readme = (MODEL.parent / "README.md").read_text()
        assert f"`{digest}` | `WUS.model96`" in readme

    def test_it_reads_as_five_layers_over_a_half_space(self) -> None:
        wus = LayeredMedium.from_model96(MODEL)
        assert wus.name == "WUS"
        assert wus.tops_km == (0.0, 1.9, 8.0, 21.0, 40.0)
        assert wus.velocity == (2008.9, 3295.3, 3739.6, 3768.0, 4620.0)
        assert wus.density == (2215.0, 2608.9, 2781.2, 2822.3, 3276.0)

    def test_the_readme_table_is_the_file(self) -> None:
        wus = LayeredMedium.from_model96(MODEL)
        readme = (MODEL.parent / "README.md").read_text()
        for top, v, rho in zip(wus.tops_km, wus.velocity, wus.density, strict=True):
            assert f"| {top:.1f} | {v:.1f} | {rho:.1f} |" in readme


class TestTheReader:
    HEADER = (
        "MODEL.01\ntitle\n{symmetry}\n{units}\n{earth}\n1-D\nCONSTANT VELOCITY\n"
        "LINE08\nLINE09\nLINE10\nLINE11\n"
        "  H(KM) VP(KM/S) VS(KM/S) RHO(GM/CC) QP QS ETAP ETAS FREFP FREFS\n"
    )

    def _write(
        self,
        tmp_path: Path,
        rows: str,
        *,
        symmetry: str = "ISOTROPIC",
        units: str = "KGS",
        earth: str = "FLAT EARTH",
    ) -> Path:
        path = tmp_path / "test.model96"
        header = self.HEADER.format(symmetry=symmetry, units=units, earth=earth)
        path.write_text(header + rows)
        return path

    ROWS = "  2.0 5.0 3.0 2.5 0 0 0 0 1 1\n  0.0 8.0 4.5 3.3 0 0 0 0 1 1\n"

    def test_thickness_becomes_layer_tops_and_units_become_si(
        self, tmp_path: Path
    ) -> None:
        model = LayeredMedium.from_model96(self._write(tmp_path, self.ROWS))
        assert model.tops_km == (0.0, 2.0)
        assert model.velocity == (3000.0, 4500.0)
        assert model.density == (2500.0, 3300.0)
        assert model.name == "test"

    def test_the_name_can_be_given(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, self.ROWS)
        assert LayeredMedium.from_model96(path, name="mine").name == "mine"

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("units", "MKS", "KGS"),
            ("symmetry", "TRANSVERSE ISOTROPIC", "ISOTROPIC"),
            ("earth", "SPHERICAL EARTH", "spherical earth model"),
        ],
    )
    def test_it_refuses_what_it_cannot_read_as_depths(
        self, tmp_path: Path, field: str, value: str, match: str
    ) -> None:
        path = self._write(tmp_path, self.ROWS, **{field: value})
        with pytest.raises(ValueError, match=match):
            LayeredMedium.from_model96(path)

    def test_only_the_last_layer_may_have_zero_thickness(self, tmp_path: Path) -> None:
        rows = "  0.0 5.0 3.0 2.5\n  0.0 8.0 4.5 3.3\n"
        with pytest.raises(ValueError, match="zero thickness"):
            LayeredMedium.from_model96(self._write(tmp_path, rows))

    def test_a_file_without_layers_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no layers"):
            LayeredMedium.from_model96(self._write(tmp_path, ""))

    def test_a_file_without_the_column_header_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "bare.model96"
        path.write_text("MODEL.01\nt\nISOTROPIC\nKGS\nFLAT EARTH\n2.0 5.0 3.0 2.5\n")
        with pytest.raises(ValueError, match="header"):
            LayeredMedium.from_model96(path)


class TestTheLookup:
    WUS = LayeredMedium.from_model96(MODEL)

    @pytest.mark.parametrize(
        ("depth_km", "velocity", "density"),
        [
            (-0.5, 2008.9, 2215.0),  # above the datum: the top layer
            (1.55, 2008.9, 2215.0),  # the catalogue's shallowest event
            (1.9, 3295.3, 2608.9),  # on a top: the layer below
            (7.99, 3295.3, 2608.9),
            (8.0, 3739.6, 2781.2),  # one catalogue event sits here
            (11.9, 3739.6, 2781.2),  # the mainshock
            (100.0, 4620.0, 3276.0),  # the half-space
        ],
    )
    def test_the_layer_at_a_depth(
        self, depth_km: float, velocity: float, density: float
    ) -> None:
        constants, source = source_constants(self.WUS, depth_km)
        assert (constants.velocity, constants.density) == (velocity, density)
        assert source == f"WUS at {depth_km:g} km"

    def test_the_fallback_supplies_the_other_constants(self) -> None:
        fallback = MediumConstants(
            density=2800.0,
            velocity=3500.0,
            radiation_pattern=0.6,
            free_surface=1.8,
            reference_distance_m=500.0,
        )
        constants, _ = source_constants(self.WUS, 11.9, fallback=fallback)
        assert constants == MediumConstants(
            density=2781.2,
            velocity=3739.6,
            radiation_pattern=0.6,
            free_surface=1.8,
            reference_distance_m=500.0,
        )

    @pytest.mark.parametrize("depth_km", [None, float("nan")])
    def test_a_missing_depth_falls_back(self, depth_km: float | None) -> None:
        fallback = MediumConstants(density=2800.0, velocity=3500.0)
        constants, source = source_constants(self.WUS, depth_km, fallback=fallback)
        assert constants is fallback
        assert source == "constant (no source depth)"

    def test_no_medium_is_the_constants(self) -> None:
        assert source_constants(None, None) == (MediumConstants(), "constant")

    def test_a_depth_without_a_medium_is_refused(self) -> None:
        with pytest.raises(ValueError, match="would be ignored"):
            source_constants(None, 5.0)


class TestTheEventMagnitude:
    WUS = LayeredMedium.from_model96(MODEL)
    FALLBACK = MediumConstants(density=2800.0, velocity=3500.0)

    def test_it_uses_the_layer_at_the_source(self) -> None:
        event = event_magnitude(
            _staged(), constants=self.FALLBACK, medium=self.WUS, source_depth_km=11.9
        )
        direct = event_magnitude(_staged(), constants=self.WUS.at(11.9))
        assert event.value == pytest.approx(direct.value)
        assert event.constants == self.WUS.at(11.9)
        assert event.medium == "WUS at 11.9 km"
        assert event.source_depth_km == 11.9

    def test_the_shift_from_the_fallback_is_rho_beta_cubed(self) -> None:
        layered = event_magnitude(
            _staged(), constants=self.FALLBACK, medium=self.WUS, source_depth_km=11.9
        )
        constant = event_magnitude(_staged(), constants=self.FALLBACK)
        ratio = (2781.2 * 3739.6**3) / (2800.0 * 3500.0**3)
        assert layered.value - constant.value == pytest.approx(
            (2.0 / 3.0) * math.log10(ratio)
        )

    def test_without_a_depth_it_uses_the_fallback_and_says_so(self) -> None:
        event = event_magnitude(
            _staged(), constants=self.FALLBACK, medium=self.WUS, source_depth_km=None
        )
        assert event.constants == self.FALLBACK
        assert event.medium == "constant (no source depth)"
        assert math.isnan(event.source_depth_km)

    def test_the_default_is_unchanged(self) -> None:
        event = event_magnitude(_staged())
        assert event.constants == MediumConstants()
        assert event.medium == "constant"
        assert math.isnan(event.source_depth_km)


class TestTheMagnaStudy:
    def test_the_fallback_is_the_april_2020_draft(self) -> None:
        study = _study()
        assert study.FALLBACK.density == 2800.0
        assert study.FALLBACK.velocity == 3500.0
        assert study.constants_at(None) == study.FALLBACK

    def test_the_paper_constants_are_the_defaults(self) -> None:
        fallback = _study().FALLBACK
        assert fallback.reference_distance_m == 1000.0
        assert fallback.free_surface == 2.0
        assert fallback.radiation_pattern == 0.55

    def test_every_catalogue_event_has_a_layer(self) -> None:
        study = _study()
        depths = pd.read_csv(CATALOGUE)["dep[km]"].to_numpy(dtype=np.float64)
        assert depths.size == 635
        assert np.isfinite(depths).all()
        velocities = {study.constants_at(float(d)).velocity for d in depths}
        assert velocities == {2008.9, 3295.3, 3739.6}

    def test_its_event_magnitude_is_the_paper_recipe(self) -> None:
        study = _study()
        event = study.event_magnitude(_staged(), depth_km=11.9)
        assert event.statistic == "median"
        assert event.medium == "WUS at 11.9 km"
        assert event.constants == study.wus().at(11.9)
        assert len(event.stations) == 3
