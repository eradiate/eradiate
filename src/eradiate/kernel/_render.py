from __future__ import annotations

import logging
import warnings
from typing import Any

import attrs
import mitsuba as mi
import numpy as np
from tqdm.auto import tqdm

from ._kernel_dict import KernelSceneParameterMap
from .. import config
from ..attrs import define, documented, frozen
from ..contexts import KernelContext
from ..rng import SeedState, get_seed_state

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
#                         Parameter lookup strategies
# ------------------------------------------------------------------------------


@frozen
class SearchSceneParameter:
    """
    This class defines a scene parameter search protocol applied during the
    Mitsuba scene tree traversal.

    Instances are callables which take, as argument, the current node during
    a Mitsuba scene tree traversal and, optionally, its path in the Mitsuba
    scene tree. If the lookup succeeds, the full parameter path is returned.

    See Also
    --------
    :func:`.mi_traverse`
    """

    node_type: type = documented(
        attrs.field(validator=attrs.validators.instance_of(type)),
        doc="Type of the node which will be looked up.",
        type="type",
    )

    node_id: str = documented(
        attrs.field(validator=attrs.validators.instance_of(str)),
        doc="ID of the node which will be looked up.",
        type="str",
    )

    parameter_relpath: str = documented(
        attrs.field(validator=attrs.validators.instance_of(str)),
        doc="Parameter path relative to its parent object.",
        type="str",
    )

    def __call__(self, node, node_path: str | None = None) -> str | None:
        if isinstance(node, self.node_type) and node.id() == self.node_id:
            prefix = f"{node_path}." if node_path is not None else ""
            return f"{prefix}{self.parameter_relpath}"

        else:
            return None


# ------------------------------------------------------------------------------
#                           Mitsuba scene traversal
# ------------------------------------------------------------------------------


@define
class MitsubaObjectWrapper:
    """
    This container aggregates a Mitsuba object, its associated parameters and a
    set of updaters that can be used to modify the scene parameters.

    See Also
    --------
    :func:`mi_traverse`
    """

    obj: mi.Object = documented(
        attrs.field(repr=lambda x: "Scene[...]" if isinstance(x, mi.Scene) else str(x)),
        doc="Mitsuba object.",
        type="mitsuba.Object",
    )

    parameters: mi.SceneParameters | None = documented(
        attrs.field(
            default=None,
            repr=lambda x: (
                f"{x.__class__.__name__}[...]"
                if isinstance(x, mi.SceneParameters)
                else str(None)
            ),
        ),
        doc="Mitsuba scene parameter map.",
        type="mitsuba.SceneParameters",
        init_type="mitsuba.SceneParameters, optional",
        default="None",
    )

    umap_template: KernelSceneParameterMap | None = documented(
        attrs.field(
            default=None,
            repr=lambda x: (
                "KernelSceneParameterMap[...]"
                if isinstance(x, KernelSceneParameterMap)
                else str(x)
            ),
        ),
        doc="An update map template, which can be rendered and used to update "
        "Mitsuba scene parameters depending on context information.",
        type=".KernelSceneParameterMap",
        init_type=".KernelSceneParameterMap, optional",
        default="None",
    )

    def drop_parameters(self) -> None:
        """
        Reduce the size of the scene parameter table :attr:`.parameters` by
        only keeping elements whose keys are listed in the parameter update
        map template :attr:`.umap_template`. For parameters associated with a
        lookup protocol, the looked up parameter ID is checked and used.
        """
        if self.umap_template is not None:
            keys = []
            for name, param in self.umap_template.items():
                if param.search is not None:
                    if param.parameter_id is not None:
                        keys.append(param.parameter_id)
                    else:
                        warnings.warn(
                            f"Parameter '{name}' has a lookup strategy but the "
                            "associated parameter ID is undefined; was a "
                            "parameter lookup performed during the Mitsuba "
                            "scene traversal?",
                            stacklevel=2,
                        )
                else:
                    keys.append(name)

            self.parameters.keep(keys)


def effective_spp(sampler: mi.Sampler, spp: int) -> int:
    """
    Return the sample count a Mitsuba sampler actually uses when asked for
    ``spp`` samples.

    Samplers other than ``independent`` round the requested sample count up
    (*e.g.* to a square number for ``stratified``). :func:`mitsuba.render`
    applies the same rounding.

    Parameters
    ----------
    sampler : mitsuba.Sampler
        Sampler to query. It is left unmodified.

    spp : int
        Requested sample count.

    Returns
    -------
    int
        Sample count used by ``sampler``.
    """
    # Work on a copy: set_sample_count() mutates the sampler
    sampler = sampler.fork()
    sampler.set_sample_count(spp)
    return sampler.sample_count()


def mi_load_dict(dict: dict, parallel: bool = True, optimize: bool = False) -> object:
    """
    Load a Mitsuba scene or object from a Python dictionary.

    This function is a thin wrapper around :func:`mitsuba.load_dict` with
    defaults that are more appropriate for Eradiate.

    Parameters
    ----------
    dict : dict
        Python dictionary containing the object description.

    parallel : bool, default: True
        Whether the loading should be executed on multiple threads in parallel

    optimize : bool, default: False
        Whether to enable optimizations like merging identical objects.

    Returns
    -------
    object
        Mitsuba object.
    """
    return mi.load_dict(dict, parallel=parallel, optimize=optimize)


def mi_traverse(
    obj: mi.Object,
    umap_template: KernelSceneParameterMap | None = None,
    name_id_override: str | list[str] | bool | None = None,
) -> MitsubaObjectWrapper:
    """
    Traverse a node of the Mitsuba scene graph and return a container holding
    the Mitsuba scene, its parameter map and an updated parameter update map.

    Parameters
    ----------
    obj : mitsuba.Object
        Mitsuba scene graph node to be traversed.

    umap_template : .KernelSceneParameterMap, optional
        An additional update map template which is to be updated during
        traversal. This is used to perform parameter lookup during traversal.

    name_id_override : bool or str or list of str, optional
        If set, this argument will be used to select nodes in the scene tree
        whose names will be "pinned" to their ID. Passed values are used as
        regular expressions, with all that it implies regarding ID string
        matching. If this parameter is set to ``True``, a regex that matches
        anything is used.

    Returns
    -------
    MitsubaObjectWrapper
        A container holding the traversed object, the corresponding parameter
        map and the parameter update map (if any).

    Notes
    -----
    This is a reimplementation of the :func:`mitsuba.traverse` function.
    """

    parameters = mi.eradiate.traverse(obj, name_id_override=name_id_override)

    umap_template = (
        KernelSceneParameterMap(data=umap_template.data.copy())
        if umap_template is not None
        else KernelSceneParameterMap()
    )

    lookups = {
        k: v
        for k, v in umap_template.items()
        if v.parameter_id is None and v.search is not None
    }

    # build the parameter_id from the listed names
    for name, uparam in list(lookups.items()):
        for node, node_path in parameters.names.items():
            result = uparam.search(node, node_path)
            if result is not None:
                uparam.parameter_id = result
                del lookups[name]
                break

    # Check if there are unsuccessful lookups
    if lookups:
        warnings.warn(
            "There were unsuccessful Mitsuba scene parameter lookups: "
            f"{list(lookups.keys())}",
            stacklevel=2,
        )

    return MitsubaObjectWrapper(
        obj=obj,
        parameters=parameters,
        umap_template=umap_template,
    )


# ------------------------------------------------------------------------------
#                             Mitsuba scene render
# ------------------------------------------------------------------------------


def mi_render(
    mi_scene: MitsubaObjectWrapper,
    ctxs: list[KernelContext],
    spp: int = 0,
    seed_state: SeedState | None = None,
) -> dict[Any, dict[str, tuple[mi.Bitmap | np.ndarray, int]]]:
    """
    Render a Mitsuba scene multiple times given specified contexts and sensor
    indices.

    Parameters
    ----------
    mi_scene : .MitsubaObjectWrapper
        Mitsuba scene to render.

    ctxs : list of :class:`.KernelContext`
        List of contexts used to generate the parameter update table at each
        iteration.

    spp : int, optional, default: 0
        Number of samples per pixel, applied uniformly to every context and
        sensor. If set to 0 (default), each context's
        :attr:`.KernelContext.spp` mapping is consulted for a per-sensor
        sample count; if that mapping has no entry for a given sensor either,
        the value set in the original scene definition takes precedence.

    seed_state : .SeedState, optional
        Seed state used to generate seeds to initialize Mitsuba's RNG at
        each run. If unset, Eradiate's root seed state is used.

    Returns
    -------
    dict
        A nested dictionary mapping context and sensor indices to
        ``(bitmap, spp)`` pairs, where ``spp`` is the sample count actually
        rendered (samplers other than ``independent`` may round the requested
        count up, see :func:`.effective_spp`). If the scene has
        accumulators, the data they collect when rendering a sensor are stored
        next to its bitmap as Numpy arrays, under the key
        ``"<sensor_id>/<accumulator_id>"``.

    Notes
    -----
    This function wraps sequential calls to  :func:`mitsuba.render`.
    """

    if seed_state is None:
        logger.debug("Using default RNG seed generator")
        seed_state = get_seed_state()

    results = {}
    accumulators = mi_scene.obj.accumulators()

    # Loop on contexts
    with tqdm(
        initial=0,
        total=len(ctxs),
        unit_scale=1.0,
        leave=True,
        bar_format="{desc}{n:g}/{total:g}|{bar}| {elapsed}, ETA={remaining}",
        disable=(config.settings.progress < config.ProgressLevel.SPECTRAL_LOOP)
        or len(ctxs) <= 1,
    ) as pbar:
        for ctx in ctxs:
            pbar.set_description(
                f"Spectral loop — Mitsuba [{ctx.index_formatted}]",
                refresh=True,
            )

            logger.debug("Updating Mitsuba scene parameters")
            mi_scene.parameters.update(mi_scene.umap_template.render(ctx))

            all_sensors = mi_scene.obj.sensors()
            active_sensors = ctx.active_sensors
            if active_sensors is None:
                mi_sensors = list(enumerate(all_sensors))
            else:
                mi_sensors = [(i, all_sensors[i]) for i in active_sensors]
            siah = ctx.si.as_hashable

            # Loop on sensors
            for i_sensor, mi_sensor in mi_sensors:
                # Render sensor
                seed = int(seed_state.next().squeeze())
                sensor_spp = spp if spp > 0 else ctx.spp.get(i_sensor, 0)
                logger.debug(
                    'Running Mitsuba for sensor "%s" with seed value %s and spp %s',
                    mi_sensor.id(),
                    seed,
                    sensor_spp,
                )
                # mi.render() sets the sample count of the sensor's sampler:
                # restore it so that later calls fall back to the scene's value
                sampler = mi_sensor.sampler()
                scene_spp = sampler.sample_count()
                try:
                    mi.render(mi_scene.obj, sensor=i_sensor, seed=seed, spp=sensor_spp)
                    rendered_spp = sampler.sample_count()
                finally:
                    sampler.set_sample_count(scene_spp)

                # Copy results: they are overwritten by the next render
                sensor_id = mi_sensor.id()
                result = results.setdefault(siah, {})
                result[sensor_id] = (
                    mi.Bitmap(mi_sensor.film().bitmap()),
                    rendered_spp,
                )
                for x in accumulators:
                    result[f"{sensor_id}/{x.id()}"] = (
                        np.array(x.develop()),
                        rendered_spp,
                    )

            pbar.update()

    return results
