from __future__ import annotations

import logging
import typing as t
import warnings

import attrs
import mitsuba as mi
import numpy as np
import pint
import pinttr
import xarray as xr

import eradiate

from ._core import EarthObservationExperiment, Experiment, MeasureRegistry
from ._helpers import (
    check_geometry_atmosphere,
    surface_converter,
)
from ..attrs import AUTO, define, documented, get_doc
from ..frame import AzimuthConvention
from ..pipelines.accumulator import build_pipeline
from ..pipelines.engine import Pipeline
from ..scenes.accumulators import (
    Accumulator,
    CountAccumulator,
    VoxelGridAccumulator,
    accumulator_factory,
    normalize_accumulator_ids,
)
from ..scenes.atmosphere import (
    Atmosphere,
    HeterogeneousAtmosphere,
    HomogeneousAtmosphere,
    MolecularAtmosphere,
    atmosphere_factory,
)
from ..scenes.biosphere import Canopy, biosphere_factory
from ..scenes.bsdfs import LambertianBSDF
from ..scenes.core import BoundingBox, SceneElement
from ..scenes.geometry import (
    PlaneParallelGeometry,
    SceneGeometry,
)
from ..scenes.illumination import (
    AbstractDirectionalIllumination,
    ConstantIllumination,
    DirectionalPatchIllumination,
    IsotropicPatchIllumination,
    illumination_factory,
)
from ..scenes.integrators import (
    PAccumulatorIntegrator,
    integrator_factory,
)
from ..scenes.measure import Measure, NullMeasure, measure_factory
from ..scenes.shapes import RectangleShape
from ..scenes.surface import BasicSurface, CentralPatchSurface
from ..units import unit_context_config as ucc
from ..units import unit_registry as ureg

logger = logging.getLogger(__name__)


@define
class AccumulatorExperiment(EarthObservationExperiment):
    """
    Simulate radiation in a scene with an explicit canopy and atmosphere.
    Accumulates quantities defined by :attr:`accumulators`.

    Notes
    -----
    * Currently this experiment is limited to the plane-parallel geometry.
    * This experiment integrator is a forward tracer. This can imply higher
    variance and might require a larger number of samples. Periodic boundaries
    can be used to conserve energy within an region of interest.
    * Results consist of one :class:`xarray.DataTree` per measure, with one
      dataset per accumulator at path ``<accumulator type>/<accumulator id>``.
    """

    measures: MeasureRegistry = documented(
        attrs.field(
            factory=lambda: MeasureRegistry([NullMeasure()]),
            converter=lambda value: MeasureRegistry(
                pinttr.util.always_iterable(value)
                if not isinstance(value, dict)
                else [measure_factory.convert(value)]
            ),
            validator=attrs.validators.deep_iterable(
                member_validator=attrs.validators.instance_of(NullMeasure),
            ),
        ),
        doc=get_doc(Experiment, "measures", "doc")
        + " The accumulator experiment only accepts :class:`.NullMeasure`.",
        type=".MeasureRegistry",
        init_type="list of :class:`.Measure` or list of dict or "
        ":class:`.Measure` or dict",
        default=":class:`NullMeasure() <.NullMeasure>`",
    )

    integrator: PAccumulatorIntegrator = documented(
        attrs.field(
            factory=PAccumulatorIntegrator,
            converter=integrator_factory.convert,
            validator=attrs.validators.instance_of(PAccumulatorIntegrator),
        ),
        doc="Monte Carlo integration algorithm specification. "
        "The :class:`.PAccumulatorIntegrator` is the only compatible integrator "
        "with the accumulator experiment. It is a particle (forward) tracing "
        "algorithm that delegates accumulation to the :attr:`accumulators`. "
        "This parameter can be specified as a dictionary which will be "
        "interpreted by :data:`.integrator_factory`.",
        type=":class:`.PAccumulatorIntegrator`",
        init_type=":class:`.PAccumulatorIntegrator` or dict",
        default=":class:`.PAccumulatorIntegrator`",
    )

    illumination: (
        AbstractDirectionalIllumination
        | ConstantIllumination
        | IsotropicPatchIllumination
    ) = documented(
        attrs.field(
            factory=DirectionalPatchIllumination,
            converter=illumination_factory.convert,
            validator=attrs.validators.instance_of(
                (
                    AbstractDirectionalIllumination,
                    ConstantIllumination,
                    IsotropicPatchIllumination,
                )
            ),
        ),
        doc=get_doc(EarthObservationExperiment, "illumination", "doc"),
        type=":class:`.AbstractDirectionalIllumination` or "
        ":class:`.ConstantIllumination` or :class:`.IsotropicPatchIllumination`",
        init_type=":class:`.DirectionalIllumination` or "
        ":class:`.ConstantIllumination` or "
        ":class:`.IsotropicPatchIllumination` or dict",
        default=":class:`DirectionalPatchIllumination() <.DirectionalPatchIllumination>`",
    )

    accumulators: list[Accumulator] = documented(
        attrs.field(
            factory=lambda: [CountAccumulator()],
            converter=lambda value: [accumulator_factory.convert(x) for x in value],
            validator=attrs.validators.deep_iterable(
                member_validator=attrs.validators.instance_of(Accumulator)
            ),
        ),
        doc="List of accumulators, which define the recorded quantities. The "
        "passed list may contain dictionaries, which will be interpreted by "
        ":data:`.accumulator_factory`. Accumulator IDs must be unique and are "
        "generated if unset.",
        type="list of :class:`.Accumulator`",
        init_type="list of :class:`.Accumulator` or dict, optional",
        default=":class:`CountAccumulator() <.CountAccumulator>`",
    )

    # Currently, only the plane parallel geometry is supported
    geometry: PlaneParallelGeometry = documented(
        attrs.field(
            default="plane_parallel",
            converter=SceneGeometry.convert,
            validator=attrs.validators.instance_of(PlaneParallelGeometry),
        ),
        doc="Problem geometry.",
        type=".PlaneParallelGeometry",
        init_type="str or dict or .PlaneParallelGeometry",
        default='"plane_parallel"',
    )

    atmosphere: Atmosphere | None = documented(
        attrs.field(
            factory=HomogeneousAtmosphere,
            converter=attrs.converters.optional(atmosphere_factory.convert),
            validator=attrs.validators.optional(
                attrs.validators.instance_of(Atmosphere)
            ),
        ),
        doc="Atmosphere specification. If set to ``None``, no atmosphere will "
        "be added. "
        "This parameter can be specified as a dictionary which will be "
        "interpreted by :data:`.atmosphere_factory`.",
        type=".Atmosphere or None",
        init_type=".Atmosphere or dict or None, optional",
        default=":class:`HomogeneousAtmosphere() <.HomogeneousAtmosphere>`",
    )

    canopy: Canopy | None = documented(
        attrs.field(
            default=None,
            converter=attrs.converters.optional(biosphere_factory.convert),
            validator=attrs.validators.optional(attrs.validators.instance_of(Canopy)),
        ),
        doc="Canopy specification. "
        "This parameter can be specified as a dictionary which will be "
        "interpreted by :data:`.biosphere_factory`.",
        type=".Canopy or None",
        init_type=".Canopy or dict or None, optional",
        default="None",
    )

    surface: BasicSurface | CentralPatchSurface | None = documented(
        attrs.field(
            factory=lambda: BasicSurface(bsdf=LambertianBSDF()),
            converter=attrs.converters.optional(surface_converter),
            validator=attrs.validators.optional(
                attrs.validators.instance_of((BasicSurface, CentralPatchSurface))
            ),
        ),
        doc="Surface specification. A :class:`.Surface` object may be passed: "
        "its shape specifications will be bypassed and the surface size will "
        "be computed automatically upon kernel dictionary generation. "
        "A :class:`.BSDF` may also be passed: it will be wrapped automatically "
        "in a :class:`.BasicSurface` instance. If a dictionary is passed, it "
        "will be first interpreted as a :class:`.BSDF`; if this fails, it will "
        "then be interpreted as a :class:`.Surface`. Finally, this field can "
        "be set to ``None``: in that case, no surface will be added.",
        type=".Surface or None",
        init_type=".Surface or .BSDF or dict or None, optional",
        default=":class:`BasicSurface(bsdf=LambertianBSDF()) <.BasicSurface>`",
    )

    periodic_box: BoundingBox | None = documented(
        attrs.field(
            default=None,
            converter=attrs.converters.optional(BoundingBox.convert),
        ),
        doc="One cell of a laterally periodic slab, vertically defined by the "
        "bounding boxes z min and max. Only surfaces included in the box are "
        "repeated, atmospheric components are not (use the geometries wrap "
        "mode). It is passed to the integrator, and to the patch of the "
        "illumination (laterally at the top of the atmosphere) if unset, and "
        "to the accumulators whose periodic box is ``Auto``.",
        type=":class:`.BoundingBox` or None",
        init_type=":class:`.BoundingBox`, dict, tuple, or array-like, optional",
        default=None,
    )

    def __attrs_post_init__(self):
        self._normalize_spectral()
        self._normalize_atmosphere()
        self._normalize_integrator()
        self._normalize_illumination()
        self._normalize_accumulators()
        normalize_accumulator_ids(self.accumulators)

    def _normalize_atmosphere(self) -> None:
        """
        Enforce the experiment geometry on the atmosphere component(s).
        """
        if self.atmosphere is not None:
            # Since 'MolecularAtmosphere' cannot evaluate outside of its
            # vertical extent, we verify here that the experiment's geometry
            # comply with the atmosphere's vertical extent.
            if isinstance(self.atmosphere, MolecularAtmosphere):
                check_geometry_atmosphere(self.geometry, self.atmosphere)
            if (
                isinstance(self.atmosphere, HeterogeneousAtmosphere)
                and self.atmosphere.molecular_atmosphere is not None
            ):
                check_geometry_atmosphere(
                    self.geometry, self.atmosphere.molecular_atmosphere
                )

            # Override atmosphere geometry with experiment geometry
            self.atmosphere.geometry = self.geometry

            # The below call to update is required in the case of a
            # HeterogeneousAtmosphere, as it will propagate the geometry
            # override to its components.
            self.atmosphere.update()

    def _normalize_integrator(self) -> None:
        """
        Set the periodic box of the integrator. This is done on a copy, so that
        an integrator can be passed to several experiments.
        """
        if self.periodic_box is not None:
            self.integrator = attrs.evolve(
                self.integrator, periodic_box=self.periodic_box
            )

    def _normalize_illumination(self) -> None:
        """
        Set the patch of a patch illumination, if left unset using the lateral
        extent of the periodic box, and the atmosphere's TOA.
        """
        if (
            self.periodic_box is not None
            and isinstance(
                self.illumination,
                (DirectionalPatchIllumination, IsotropicPatchIllumination),
            )
            and self.illumination.patch is None
        ):
            units = ucc.get("length")
            (xmin, ymin, _), (xmax, ymax, zmax) = (
                self.periodic_box.min.m_as(units),
                self.periodic_box.max.m_as(units),
            )
            z = (
                self.atmosphere.top_altitude.m_as(units)
                if self.atmosphere is not None
                else zmax
            )
            self.illumination = attrs.evolve(
                self.illumination,
                patch=BoundingBox([xmin, ymin, z] * units, [xmax, ymax, z] * units),
            )

    def _normalize_accumulators(self) -> None:
        """
        Set the periodic box of the accumulators whose box is :data:`.AUTO`. This
        is done on copies, as for the integrator.
        """
        if self.periodic_box is not None:
            self.accumulators = [
                attrs.evolve(x, periodic_box=self.periodic_box)
                if isinstance(x, VoxelGridAccumulator) and x.periodic_box is AUTO
                else x
                for x in self.accumulators
            ]

    def _dataset_metadata(self, measure: Measure) -> dict[str, str]:
        result = super()._dataset_metadata(measure)
        return result

    def update_illumination(
        self,
        zenith: pint.Quantity | None = None,
        azimuth: pint.Quantity | None = None,
        azimuth_convention: AzimuthConvention | None = None,
    ) -> None:
        """
        Update the illumination direction in the kernel dictionary. This is only
        available for directional illuminations. Note that this method will
        initialise the kernel dictionary if not already done.

        Parameters
        ----------
        zenith : pint.Quantity | None
            Illumination zenith angle.

        azimuth : pint.Quantity | None
            Illumination azimuth angle.

        azimuth_convention: AzimuthConvention | None
            Illumination azimuth convention.
        """

        if not isinstance(
            self.illumination,
            eradiate.scenes.illumination.AbstractDirectionalIllumination,
        ):
            warnings.warn(
                "Illumination not a directional illumination. Cannot update its direction.",
                stacklevel=2,
            )
            return

        if self.mi_scene is None:
            self.init()

        if zenith is not None:
            self.illumination.zenith = zenith
        if azimuth is not None:
            self.illumination.azimuth = azimuth
        if azimuth_convention is not None:
            self.illumination.azimuth_convention = azimuth_convention

        self._normalize_illumination()

        param_path = None
        obj_wrapper = eradiate.kernel.mi_traverse(self.mi_scene.obj)
        for k, v in obj_wrapper.parameters.properties.items():
            _, _, node, _ = v
            keep_param = True

            keep_param &= k.endswith(".to_world")
            keep_param &= isinstance(node, mi.Emitter)

            if keep_param:
                param_path = k
                break

        if param_path is None:
            raise RuntimeError(
                "Could not find the to_world parameter of the emitter to update its direction."
            )

        obj_wrapper.parameters[param_path] = self.illumination._to_world
        obj_wrapper.parameters.update()

    def postprocess(self, measures: None | int | list[int] = None) -> None:
        # Inherit docstring
        logger.info("Post-processing results")

        if measures is None:
            measures = list(range(len(self.measures)))
        else:
            if isinstance(measures, (int, str)):
                measures = [self.measures.get_index(measures)]

        # Run pipelines
        for i in measures:
            measure = self.measures[i]
            datasets = {}

            for accumulator in self.accumulators:
                pipeline = self.pipeline(measure, accumulator)
                inputs = self._pipeline_inputs(i, accumulator)
                outputs = pipeline.get_nodes_by_metadata(final=True, kind="data")
                result = pipeline.execute(outputs=outputs, inputs=inputs)
                datasets[f"/{accumulator.kernel_type}/{accumulator.id}"] = xr.Dataset(
                    {var: result[var] for var in outputs},
                    attrs=measure.dataset_attrs(),
                )

            self.results[measure.id] = xr.DataTree.from_dict(datasets)

    def pipeline(
        self, measure: Measure | int | str, accumulator: Accumulator
    ) -> Pipeline:
        """
        Return the post-processing pipeline for a given measure and accumulator.

        Parameters
        ----------
        measure : .Measure or int or str
            Measure for which the pipeline is generated.

        accumulator : .Accumulator
            Accumulator for which the pipeline is generated.

        Returns
        -------
        .Pipeline
        """
        return build_pipeline(self._pipeline_config(accumulator))

    def _pipeline_inputs(self, i_measure: int, accumulator: Accumulator):
        # This convenience function collects pipeline inputs for a specific
        # measure and accumulator
        measure = self.measures[i_measure]
        config = self._pipeline_config(accumulator)
        result = {
            "tensors": {
                si: {"spp": x["spp"], "data": x["accumulators"][accumulator.id]}
                for si, x in measure.mi_results.items()
            },
            "spectral_grid": self.spectral_grids[i_measure],
            "ckd_quads": self.ckd_quads[i_measure],
            "illumination": self.illumination,
            "mode_id": config["mode_id"],
            "var_name": config["var_name"],
            "var_metadata": config["var_metadata"],
            "tensor_to_dataarray": config["tensor_to_dataarray"],
        }
        return result

    def _pipeline_config(self, accumulator: Accumulator) -> dict:
        result = {}

        # Which mode is selected?
        mode = eradiate.mode()
        result["mode_id"] = mode.id

        # Which physical variable are we processing?
        result["var_name"], result["var_metadata"] = accumulator.var

        # How to convert the raw data to a dataarray
        result["tensor_to_dataarray"] = accumulator.tensor_to_dataarray

        return result

    def _context_kwargs(self) -> dict[str, t.Any]:
        kwargs = {}

        # Emitters placed inside the atmosphere must declare its medium
        if (
            self.atmosphere is not None
            and isinstance(
                self.illumination,
                (DirectionalPatchIllumination, IsotropicPatchIllumination),
            )
            and self.illumination.patch is not None
        ):
            # The boundary counts as inside
            patch = self.illumination.patch
            if np.all(self.atmosphere.shape.contains(0.5 * (patch.min + patch.max))):
                kwargs[f"{self.illumination.id}.atmosphere_medium_id"] = (
                    self.atmosphere.medium_id
                )

        return kwargs

    @property
    def _default_surface_width(self):
        return 10.0 * ucc.get("length")

    @property
    def scene_objects(self) -> dict[str, SceneElement]:
        # Inherit docstring

        objects = {}

        # Note: Object size computation logic
        # - The atmosphere, if set, must be the largest object in the
        #   scene. If the geometry setup defines the atmosphere width, it is
        #   used. Otherwise, a size is computed automatically.
        # - The canopy size must be lower than the atmosphere size if it is
        #   defined.
        # - The surface must be larger than the largest object in the scene.
        #   If the atmosphere is set, the surface matches its size.
        #   Otherwise, if the canopy is set, the surface matches its size.
        #   Otherwise, the surface defaults to a size possibly specified by the
        #   geometry setup.

        # Pre-process atmosphere
        if self.atmosphere is not None:
            atmosphere = attrs.evolve(self.atmosphere, geometry=self.geometry)
            atmosphere_width = self.geometry.width
        else:
            atmosphere = None
            atmosphere_width = 0.0 * ureg.m

        # Pre-process canopy
        if self.canopy is not None:
            canopy_width = max(self.canopy.size[:2])
            canopy = self.canopy
        else:
            canopy = None
            canopy_width = 0.0 * ureg.m

        # Check sizes, compute surface size
        if atmosphere is not None and atmosphere_width <= canopy_width:
            raise ValueError(
                f"atmosphere width ({atmosphere_width}) must be larger than "
                f"canopy width ({canopy_width})"
            )
        surface_width = self._default_surface_width
        if canopy_width > surface_width:
            surface_width = canopy_width
        if atmosphere_width > surface_width:
            surface_width = atmosphere_width

        # Pre-process surface
        if self.surface is not None:
            altitude = (
                atmosphere.bottom_altitude if atmosphere is not None else 0.0 * ureg.km
            )
            surface = attrs.evolve(
                self.surface,
                shape=RectangleShape.surface(altitude=altitude, width=surface_width),
            )
        else:
            surface = None

        # Add all configured elements to the scene
        if atmosphere is not None:
            objects["atmosphere"] = atmosphere

        if canopy is not None:
            objects["canopy"] = canopy

        if surface is not None:
            objects["surface"] = surface

        objects.update(
            {
                "illumination": self.illumination,
                **{measure.id: measure for measure in self.measures},
                "integrator": self.integrator,
                **{x.id: x for x in self.accumulators},
            }
        )

        return objects
