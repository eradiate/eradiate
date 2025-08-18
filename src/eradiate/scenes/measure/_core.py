from __future__ import annotations

import warnings
from abc import ABC, abstractmethod

import attrs

import eradiate

from ..core import NodeSceneElement
from ... import validators
from ..._factory import Factory
from ...attrs import define, documented, get_doc
from ...config._settings import SampleAllocation
from ...kernel import DictParameter
from ...spectral.response import DeltaSRF, SpectralResponseFunction
from ...units import unit_registry as ureg

measure_factory = Factory()
measure_factory.register_lazy_batch(
    [
        (
            "_absorbedflux.AbsorbedFluxMeasure",
            "absorbedflux",
            {},
        ),
        (
            "_count.CountMeasure",
            "count",
            {},
        ),
        (
            "_distant.DistantMeasure",
            "distant",
            {},
        ),
        (
            "_distant.MultiPixelDistantMeasure",
            "mpdistant",
            {},
        ),
        (
            "_distant_flux.DistantFluxMeasure",
            "distant_flux",
            {"aliases": ["distantflux"]},
        ),
        (
            "_hemispherical_distant.HemisphericalDistantMeasure",
            "hemispherical_distant",
            {"aliases": ["hdistant"]},
        ),
        (
            "_multi_distant.MultiDistantMeasure",
            "multi_distant",
            {"aliases": ["mdistant"]},
        ),
        (
            "_multi_radiancemeter.MultiRadiancemeterMeasure",
            "multi_radiancemeter",
            {"aliases": ["mradiancemeter"]},
        ),
        (
            "_perspective.PerspectiveCameraMeasure",
            "perspective",
            {},
        ),
        (
            "_fisheye.FisheyeCameraMeasure",
            "fisheye",
            {},
        ),
        (
            "_radiancemeter.RadiancemeterMeasure",
            "radiancemeter",
            {},
        ),
        (
            "_voxelflux.VoxelFluxMeasure",
            "voxelflux",
            {},
        ),
    ],
    cls_prefix="eradiate.scenes.measure",
)


def _str_summary_raw(x):
    if not x:
        return "{}"

    keys = list(x.keys())

    if len(keys) == 1:
        return f"dict<1 item>({{{keys[0]}: {{...}} }})"
    else:
        return f"dict<{len(keys)} items>({{{keys[0]}: {{...}} , ... }})"


@define(eq=False, slots=False)
class Measure(NodeSceneElement, ABC):
    """
    Abstract base class for all measure scene elements.

    See Also
    --------
    :func:`.mitsuba_run`

    Notes
    -----
    * This class is meant to be used as a mixin.
    * Raw results stored in the `results` field as nested dictionaries with the
      following structure:

      .. code:: python

         {
             spectral_key_0: dict_0,
             spectral_key_1: dict_1,
             ...
         }

      Keys are spectral loop indexes; values are nested dictionaries produced by
      :func:`.mitsuba_run`.
    """

    # --------------------------------------------------------------------------
    #                           Fields and properties
    # --------------------------------------------------------------------------

    id: str | None = documented(
        attrs.field(
            default="measure",
            validator=attrs.validators.optional(attrs.validators.instance_of(str)),
        ),
        doc=get_doc(NodeSceneElement, "id", "doc"),
        type=get_doc(NodeSceneElement, "id", "type"),
        init_type=get_doc(NodeSceneElement, "id", "init_type"),
        default='"measure"',
    )

    mi_results: dict = documented(
        attrs.field(factory=dict, repr=_str_summary_raw, init=False),
        doc="Storage for raw results yielded by the kernel.",
        type="dict",
        default="{}",
    )

    srf: SpectralResponseFunction = documented(
        attrs.field(
            factory=lambda: DeltaSRF(wavelengths=550.0 * ureg.nm),
            converter=SpectralResponseFunction.convert,
            validator=attrs.validators.instance_of(SpectralResponseFunction),
        ),
        doc="Spectral response function (SRF). If a path is passed, it attempts "
        "to load a dataset from that location. If a keyword is passed, *e.g.* "
        "``'sentinel_2a-msi-4'``, the corresponding dataset is looked up "
        "through the file resolver.",
        type=".SpectralResponseFunction",
        init_type="path-like or str or .SpectralResponseFunction or dict",
        default=":class:`DeltaSRF(wavelengths=550.0 * ureg.nm) <.DeltaSRF>`",
    )

    sampler: str = documented(
        attrs.field(
            default="independent",
            validator=attrs.validators.in_(
                {"independent", "stratified", "multijitter", "orthogonal", "ldsampler"}
            ),
        ),
        doc="Mitsuba sampler used to generate pseudo-random number sequences.",
        type="str",
        init_type='{"independent", "stratified", "multijitter", "orthogonal", '
        '"ldsampler"}',
        default='"independent"',
    )

    rfilter: str = documented(
        attrs.field(
            default="box",
            validator=attrs.validators.in_(
                {"box", "gaussian", "tent", "mitchell", "catmullrom", "lanczos"}
            ),
        ),
        doc="Reconstruction filter used to scatter samples on sensor pixels. "
        "By default, using a box filter is recommended.",
        type="str",
        init_type='{"box", "gaussian", "tent", "mitchell", "catmullrom", "lanczos"}',
        default='"box"',
    )

    spp: int = documented(
        attrs.field(default=1000, converter=int, validator=validators.is_positive),
        doc='Sample count target. With the default ``"weighted"`` allocation '
        "policy (see :attr:`spp_allocation`), it is the number of samples per "
        "pixel spent on each output value: every wavelength (mono), every "
        "spectral bin (CKD, split across its g-points), or the band as a "
        "whole for a :class:`.BandSRF` in CKD mode. With the "
        '``"uniform"`` policy, it applies in full to every spectral loop '
        'iteration. Samplers other than ``"independent"`` may round '
        "per-iteration counts up. See :func:`.srf_spp_distribution` and "
        ":ref:`sec-user_guide-spectral_discretization-sample_allocation` for "
        "details.",
        type="int",
        default="1000",
    )

    spp_allocation: SampleAllocation | None = documented(
        attrs.field(
            default=None,
            converter=attrs.converters.optional(SampleAllocation.convert),
        ),
        doc="Policy distributing :attr:`spp` across spectral loop iterations. "
        "If unset, the ``sample_allocation`` setting (environment variable "
        "``ERADIATE_SAMPLE_ALLOCATION``) is used when processing.",
        type=".SampleAllocation or None",
        init_type='.SampleAllocation or {"weighted", "uniform"}, optional',
        default="None",
    )

    spp_min: int = documented(
        attrs.field(default=2, converter=int, validator=validators.is_positive),
        doc="Minimum sample count per spectral loop iteration when the "
        '``"weighted"`` allocation policy splits :attr:`spp` (*e.g.* in CKD mode). '
        'Ignored in mono mode and by the ``"uniform"`` policy. A value of 1 '
        "may leave variance outputs undefined (NaN). Raising it raises the "
        "minimum valid :attr:`spp`: in CKD mode with a :class:`.BandSRF`, "
        ":attr:`spp_min` times the total number of g-points.",
        type="int",
        default="2",
    )

    mi_spp_allocation: SampleAllocation | None = documented(
        attrs.field(default=None, init=False),
        doc="Allocation policy used to compute :attr:`mi_results`, resolved "
        "from :attr:`spp_allocation` and the ``sample_allocation`` setting "
        "when processing. Unset if the measure has not been processed.",
        type=".SampleAllocation or None",
        default="None",
    )

    @spp.validator
    def _spp_validator(self, attribute, value):
        if eradiate.mode().is_single_precision and value > 100000:
            warnings.warn(
                f"Measure {self.id} is defined with a sample count greater "
                "than 1e5, but the selected mode is single-precision: results "
                "may be incorrect.",
                stacklevel=2,
            )

    @property
    @abstractmethod
    def film_resolution(self) -> tuple[int, int]:
        """
        tuple: Getter for film resolution as a (int, int) pair.
        """

    # --------------------------------------------------------------------------
    #                             Flag-style queries
    # --------------------------------------------------------------------------

    def is_distant(self) -> bool:
        """
        Return ``True`` iff measure records radiometric quantities at infinite
        distance.
        """
        # Default implementation returns False
        return False

    # --------------------------------------------------------------------------
    #                        Kernel dictionary generation
    # --------------------------------------------------------------------------

    @property
    def kernel_type(self) -> str:
        raise NotImplementedError

    @property
    def sensor_id(self) -> str:
        return self.id

    @property
    def template(self) -> dict:
        result = {
            "type": self.kernel_type,
            "id": self.sensor_id,
            "film.type": "hdrfilm",
            "film.width": self.film_resolution[0],
            "film.height": self.film_resolution[1],
            "film.pixel_format": "luminance",
            "film.component_format": "float32",
            "film.rfilter.type": "box",
            "sampler.type": self.sampler,
            "sampler.sample_count": self.spp,
            "medium.type": DictParameter(
                lambda ctx: (
                    "ref"
                    if f"{self.sensor_id}.atmosphere_medium_id" in ctx.kwargs
                    else DictParameter.UNUSED
                ),
            ),
            "medium.id": DictParameter(
                lambda ctx: ctx.kwargs.get(
                    f"{self.sensor_id}.atmosphere_medium_id", DictParameter.UNUSED
                ),
            ),
        }

        return result

    # --------------------------------------------------------------------------
    #                        Post-processing information
    # --------------------------------------------------------------------------

    @property
    def var(self) -> tuple[str, dict]:
        """
        str, dict: Post-processing variable field name and metadata.
        """
        return "img", {}

    def dataset_attrs(self) -> dict:
        """
        Return metadata to be published as global attributes of the result
        dataset. Subclasses override this to describe aspects of the
        measurement that are not captured by data variables and coordinates.
        Values must be NetCDF-serializable: strings, numbers, or flat lists of
        numbers.

        Returns
        -------
        dict
            Dataset attributes. Holds by default the ``sample_allocation``
            policy used to compute :attr:`mi_results`, if the measure was
            processed.
        """
        if self.mi_spp_allocation is None:
            return {}
        return {"sample_allocation": self.mi_spp_allocation.value}
