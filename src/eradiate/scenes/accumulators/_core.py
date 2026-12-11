from __future__ import annotations

import itertools
from abc import ABC, abstractmethod

import attrs

from ..core import NodeSceneElement
from ..._factory import Factory
from ...attrs import define, documented, get_doc

accumulator_factory = Factory()
accumulator_factory.register_lazy_batch(
    [
        ("_voxel_grid.AbsorbedFluxAccumulator", "absorbedflux", {}),
        ("_voxel_grid.CountAccumulator", "count", {}),
        ("_voxel_grid.VoxelFluxAccumulator", "voxelflux", {}),
    ],
    cls_prefix="eradiate.scenes.accumulators",
)


@define(eq=False, slots=False)
class Accumulator(NodeSceneElement, ABC):
    """
    Abstract base class for all accumulator elements. An accumulator records a
    quantity along the light paths traced by an integrator.

    See Also
    --------
    :class:`.PAccumulatorIntegrator`
    """

    id: str | None = documented(
        attrs.field(
            default=None,
            validator=attrs.validators.optional(attrs.validators.instance_of(str)),
        ),
        doc=get_doc(NodeSceneElement, "id", "doc"),
        type=get_doc(NodeSceneElement, "id", "type"),
        init_type=get_doc(NodeSceneElement, "id", "init_type"),
        default="None",
    )

    lpe: str = documented(
        attrs.field(
            default=".*L",
            validator=attrs.validators.instance_of(str),
        ),
        doc="Light path expression selecting what is recorded, written from the "
        "camera to the light. Tags declared by the experiment may be used, "
        'e.g. ``"<S,leaf>.*L"``. The default value records everything.',
        type="str",
        init_type="str, optional",
        default='".*L"',
    )

    min_depth: int = documented(
        attrs.field(default=0, converter=int),
        doc="Minimum recorded depth, *i.e.* number of scattering events before "
        "the recorded item.",
        type="int",
        init_type="int, optional",
        default="0",
    )

    max_depth: int = documented(
        attrs.field(default=-1, converter=int),
        doc="Depth up to which items are recorded (excluded, -1 corresponds to ∞).",
        type="int",
        init_type="int, optional",
        default="-1",
    )

    @property
    @abstractmethod
    def kernel_type(self) -> str:
        """
        str: Kernel plugin identifier. Also used to group results by type.
        """

    @property
    @abstractmethod
    def var(self) -> tuple[str, dict]:
        """
        str, dict: Post-processing variable field name and metadata.
        """

    @property
    @abstractmethod
    def tensor_to_dataarray(self) -> dict:
        """
        dict: Coordinates of the raw accumulator data, in dimension order.
        """

    @property
    def template(self) -> dict:
        result = {
            "type": self.kernel_type,
            "lpe": self.lpe,
            "min_depth": self.min_depth,
            "max_depth": self.max_depth,
        }

        if self.id is not None:
            result["id"] = self.id

        return result


def normalize_accumulator_ids(accumulators: list[Accumulator]) -> None:
    ids = [x.id for x in accumulators if x.id is not None]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate accumulator ids: {ids}")

    for acc in accumulators:
        if acc.id is None:
            candidates = (f"{acc.kernel_type}_{i}" for i in itertools.count())
            acc.id = next(x for x in candidates if x not in ids)
            ids.append(acc.id)
