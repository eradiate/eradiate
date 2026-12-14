from __future__ import annotations

from abc import ABC

import attrs

from ._core import Accumulator
from ..core import BoundingBox
from ... import converters, validators
from ...attrs import AUTO, AutoType, define, documented
from ...units import symbol
from ...units import unit_context_kernel as uck


def _flux_units() -> str:
    # Accumulated fluxes are spectral: irradiance integrated over an area
    return symbol(uck.get("irradiance") * uck.get("length") ** 2)


@define(eq=False, slots=False)
class VoxelGridAccumulator(Accumulator, ABC):
    """
    Abstract base class for accumulators recording quantities in a regular voxel
    grid. The grid boundary is defined by :attr:`bounding_box` and the number of
    voxels along each axis by :attr:`voxel_resolution`.
    """

    voxel_resolution: tuple[int, int, int] = documented(
        attrs.field(
            default=(1, 1, 1),
            converter=tuple,
            validator=attrs.validators.deep_iterable(
                member_validator=attrs.validators.instance_of(int),
                iterable_validator=validators.has_len(3),
            ),
        ),
        doc="A 3-vector specifying the number of voxels along each axis. "
        "This vector must contain positive integers.",
        type="tuple[int, int, int]",
        init_type="array-like",
        default="(1, 1, 1)",
    )

    @voxel_resolution.validator
    def _voxel_resolution_validator(self, attribute, value):
        if any(v <= 0 for v in value):
            raise ValueError(
                f"while validating {attribute.name}: voxel resolution must be "
                f"positive, got {value}"
            )

    bounding_box: BoundingBox | None = documented(
        attrs.field(
            default=None,
            converter=attrs.converters.optional(BoundingBox.convert),
            validator=attrs.validators.optional(
                attrs.validators.instance_of(BoundingBox)
            ),
        ),
        doc="Outer boundary of the voxel grid. The :attr:`voxel_resolution` "
        "field divides this bounding box along each axis in a regular grid. "
        "If unset, the scene's bounding box is used, clipped laterally to "
        ":attr:`periodic_box` if one is used.",
        type=":class:`.BoundingBox` or None",
        init_type=":class:`.BoundingBox`, dict, tuple, or array-like, optional",
        default="None",
    )

    periodic_box: BoundingBox | AutoType | None = documented(
        attrs.field(
            default=AUTO,
            converter=converters.auto_or(
                attrs.converters.optional(BoundingBox.convert)
            ),
            validator=validators.auto_or(
                attrs.validators.optional(attrs.validators.instance_of(BoundingBox))
            ),
        ),
        doc="Lateral period of the recorded positions. Positions are folded "
        "laterally into this box, and the grid must lie inside it laterally "
        "Its z extent is ignored. If ``None``, positions are recorded as they "
        "are (world positions). If :data:`.AUTO`, the experiments sets it to "
        "its own periodic box, and it is ``None`` otherwise. ",
        type=":class:`.BoundingBox` or None or AUTO",
        init_type=":class:`.BoundingBox`, dict, tuple, array-like, None or AUTO, "
        "optional",
        default="AUTO",
    )

    @property
    def template(self) -> dict:
        result = super().template

        for axis, resolution in zip("xyz", self.voxel_resolution):
            result[f"res_{axis}"] = resolution

        if self.bounding_box is not None:
            result["bbox_min"] = self.bounding_box.min.m_as(uck.get("length"))
            result["bbox_max"] = self.bounding_box.max.m_as(uck.get("length"))

        if isinstance(self.periodic_box, BoundingBox):
            result["pbox_min"] = self.periodic_box.min.m_as(uck.get("length"))
            result["pbox_max"] = self.periodic_box.max.m_as(uck.get("length"))

        return result

    @property
    def tensor_to_dataarray(self) -> dict:
        return {
            "x_index": ("x_index", range(self.voxel_resolution[0])),
            "y_index": ("y_index", range(self.voxel_resolution[1])),
            "z_index": ("z_index", range(self.voxel_resolution[2])),
            "channel": ("channel", range(1)),
        }


@define(eq=False, slots=False)
class CountAccumulator(VoxelGridAccumulator):
    """
    Count accumulator [``count``].

    This accumulator counts the number of interactions, both with surfaces and
    media, in a voxel grid.
    """

    @property
    def kernel_type(self) -> str:
        return "count"

    @property
    def var(self) -> tuple[str, dict]:
        # Inherit docstring
        return "count", {
            "standard_name": "count",
            "long_name": "count",
            "units": symbol(uck.get("dimensionless")),
        }


@define(eq=False, slots=False)
class AbsorbedFluxAccumulator(VoxelGridAccumulator):
    """
    Absorbed flux accumulator [``absorbedflux``].

    This accumulator records the flux absorbed by surface interactions in a
    voxel grid.
    """

    @property
    def kernel_type(self) -> str:
        return "absorbedflux"

    @property
    def var(self) -> tuple[str, dict]:
        # Inherit docstring
        return "absorbed_flux", {
            "standard_name": "absorbed_flux",
            "long_name": "absorbed flux",
            "units": _flux_units(),
        }


@define(eq=False, slots=False)
class VoxelFluxAccumulator(VoxelGridAccumulator):
    """
    Voxel flux accumulator [``voxelflux``].

    This accumulator records the flux that traverses the faces of a voxel grid,
    keeping track of its direction.
    """

    surface_flux: bool = documented(
        attrs.field(default=False, converter=bool),
        doc="If ``True``, the foreshortening factor is multiplied to the "
        "accumulated flux.",
        type="bool",
        init_type="bool",
        default="False",
    )

    @property
    def kernel_type(self) -> str:
        return "voxelflux"

    @property
    def template(self) -> dict:
        return {**super().template, "surface_flux": self.surface_flux}

    @property
    def var(self) -> tuple[str, dict]:
        # Inherit docstring
        return "flux", {
            "standard_name": "flux",
            "long_name": "flux",
            "units": _flux_units(),
        }

    @property
    def tensor_to_dataarray(self) -> dict:
        # Face indices: one more than voxels along each axis
        return {
            "direction": ("direction", ["negative", "positive"]),
            "face": ("face", ["x", "y", "z"]),
            "x_index": ("x_index", range(self.voxel_resolution[0] + 1)),
            "y_index": ("y_index", range(self.voxel_resolution[1] + 1)),
            "z_index": ("z_index", range(self.voxel_resolution[2] + 1)),
            "channel": ("channel", range(1)),
        }
