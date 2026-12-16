"""
Post-processing pipeline builder definitions.

This module contains components to imperatively assemble a
:class:`.Pipeline` from a configuration dictionary.
"""

from __future__ import annotations

from . import logic
from .engine import Pipeline
from .._mode import modes

_MODE_IDS_CKD = set(modes(lambda x: x.is_ckd))

_FINAL_DATA = {"final": True, "kind": "data"}
_FINAL_COORD = {"final": True, "kind": "coord"}


def build_pipeline(config: dict) -> Pipeline:
    """
    Build a post-processing pipeline from a configuration dictionary.

    Parameters
    ----------
    config : dict
        Pipeline configuration dictionary. Expected keys:

        ``mode_id`` : str
            Eradiate mode identifier.
        ``measure_distant`` : bool
            Whether the measure is a distant measure.
        ``add_viewing_angles`` : bool
            Whether to compute viewing angles.
        ``add_valid_mask`` : bool
            Whether to add the mask flagging the pixels that image a direction.
        ``var_name`` : str
            Name of the processed physical variable.
        ``var_metadata`` : dict
            Metadata to attach to the variable data array.
        ``apply_spectral_response`` : bool
            Whether to apply SRF weighting.
        ``calculate_variance`` : bool
            Whether to compute variance.
        ``calculate_stokes`` : bool
            Whether to compute the full Stokes vector.
        ``lpe_names`` : list of str
            Names of LPEs.

    Returns
    -------
    .Pipeline
        A configured pipeline ready for execution.
    """
    pipeline = Pipeline()
    mode_id = config["mode_id"]
    measure_distant = config["measure_distant"]
    add_viewing_angles = config["add_viewing_angles"]
    add_valid_mask = config["add_valid_mask"]
    var_name = config["var_name"]
    apply_srf = config["apply_spectral_response"]
    calc_var = config["calculate_variance"]
    calc_stokes = config["calculate_stokes"]
    has_lpe = bool(config["lpe_names"])
    is_ckd = mode_id in _MODE_IDS_CKD

    # ------------------------------------------------------------------
    # viewing_angles node (optional)
    # When False, 'viewing_angles' is a virtual input set to None.
    # ------------------------------------------------------------------
    if add_viewing_angles:
        pipeline.add_node(
            "viewing_angles",
            func=lambda angles: logic.viewing_angles(angles),
            dependencies=["angles"],
            description="Compute viewing angles dataset",
            metadata=_FINAL_COORD,
        )

    # ------------------------------------------------------------------
    # valid node (optional)
    # ------------------------------------------------------------------
    if add_valid_mask:
        pipeline.add_node(
            "valid",
            func=lambda valid_mask: logic.valid_mask(valid_mask),
            dependencies=["valid_mask"],
            description="Index the valid pixel mask by film coordinates",
            metadata=_FINAL_DATA,
        )

    # ------------------------------------------------------------------
    # spectral_response (optional)
    # ------------------------------------------------------------------
    if apply_srf:
        pipeline.add_node(
            "spectral_response",
            func=lambda srf: logic.spectral_response(srf),
            dependencies=["srf"],
            description="Evaluate spectral response function",
        )

    # ------------------------------------------------------------------
    # extract_irradiance — expands into irradiance + solar_angles
    # ------------------------------------------------------------------
    pipeline.add_node(
        "_extract_irradiance",
        func=lambda mode_id, illumination, spectral_grid: logic.extract_irradiance(
            mode_id, illumination, spectral_grid
        ),
        dependencies=["mode_id", "illumination", "spectral_grid"],
        description="Extract irradiance and solar angles",
        outputs={"irradiance": "irradiance", "solar_angles": "solar_angles"},
    )
    pipeline.get_node("irradiance").metadata.update(_FINAL_DATA)
    pipeline.get_node("solar_angles").metadata.update(_FINAL_COORD)

    # ------------------------------------------------------------------
    # gather_bitmaps — expands into spp, weights_raw, <var>_raw [+ m2_raw]
    # viewing_angles is either a real node (add_viewing_angles=True) or a
    # virtual input set to None via inputs dict.
    # ------------------------------------------------------------------
    gather_outputs = ["spp", "weights_raw", f"{var_name}_raw"]
    if calc_var:
        gather_outputs.append(f"{var_name}_m2_raw")
    if has_lpe:
        gather_outputs.append(f"{var_name}_lpe_raw")
        if calc_var:
            gather_outputs.append(f"{var_name}_lpe_m2_raw")

    def _gather_bitmaps_func(
        mode_id,
        var_name,
        var_metadata,
        calculate_variance,
        calculate_stokes,
        bitmaps,
        solar_angles,
        viewing_angles,
        lpe_names,
    ):
        return logic.gather_bitmaps(
            mode_id,
            var_name,
            var_metadata,
            calculate_variance,
            calculate_stokes,
            bitmaps,
            viewing_angles,
            solar_angles,
            lpe_names,
        )

    pipeline.add_node(
        "_gather_bitmaps",
        func=_gather_bitmaps_func,
        dependencies=[
            "mode_id",
            "var_name",
            "var_metadata",
            "calculate_variance",
            "calculate_stokes",
            "bitmaps",
            "solar_angles",
            "viewing_angles",
            "lpe_names",
        ],
        description="Gather raw bitmaps into xarray arrays",
        outputs=gather_outputs,
    )

    # ------------------------------------------------------------------
    # irradiance_srf  (CKD + apply_srf + distant)
    # ------------------------------------------------------------------
    if is_ckd and apply_srf and measure_distant:
        pipeline.add_node(
            "irradiance_srf",
            func=lambda irradiance, srf: logic.apply_spectral_response(irradiance, srf),
            dependencies=["irradiance", "srf"],
            description="Apply SRF → irradiance_srf",
            metadata=_FINAL_DATA,
        )

    # ------------------------------------------------------------------
    # Nodes derived from the main variable, then from its LPE counterpart
    # ------------------------------------------------------------------
    _add_variable_nodes(pipeline, config)
    if has_lpe:
        _add_variable_nodes(pipeline, config, suffix="_lpe")

    # ------------------------------------------------------------------
    # dlp  (Stokes only)
    # ------------------------------------------------------------------
    if calc_stokes:
        pipeline.add_node(
            "dlp",
            func=lambda radiance: logic.degree_of_linear_polarization(radiance),
            dependencies=["radiance"],
            description="Compute degree of linear polarization",
            metadata=_FINAL_DATA,
        )

        if apply_srf:
            pipeline.add_node(
                "dlp_srf",
                func=lambda radiance_srf: logic.degree_of_linear_polarization(
                    radiance_srf
                ),
                dependencies=["radiance_srf"],
                description="Compute DLP (SRF-weighted)",
                metadata=_FINAL_DATA,
            )

    return pipeline


def _add_variable_nodes(pipeline: Pipeline, config: dict, suffix: str = "") -> None:
    """
    Add the nodes that post-process a raw variable: variance, CKD quadrature,
    SRF weighting and derived quantities.

    Parameters
    ----------
    pipeline : .Pipeline
        Pipeline to which nodes are added. The ``<var><suffix>_raw`` node must
        exist.

    config : dict
        Pipeline configuration dictionary (see :func:`build_pipeline`).

    suffix : str, optional
        Suffix appended to the name of all processed variables: empty for the
        main variable, ``"_lpe"`` for light path expressions.
    """
    measure_distant = config["measure_distant"]
    var_name = config["var_name"]
    apply_srf = config["apply_spectral_response"]
    calc_var = config["calculate_variance"]
    # LPEs only hold the intensity
    calc_stokes = config["calculate_stokes"] and not suffix
    is_ckd = config["mode_id"] in _MODE_IDS_CKD
    name = f"{var_name}{suffix}"

    # ------------------------------------------------------------------
    # moment2_to_variance → <name>_var_raw (optional)
    # ------------------------------------------------------------------
    if calc_var:

        def _m2_to_var(**kwargs):
            return logic.moment2_to_variance(
                kwargs[f"{name}_raw"],
                kwargs[f"{name}_m2_raw"],
                kwargs["spp"],
                calc_stokes,
            )

        pipeline.add_node(
            f"{name}_var_raw",
            func=_m2_to_var,
            dependencies=[
                f"{name}_raw",
                f"{name}_m2_raw",
                "spp",
            ],
            description="Compute variance from 2nd moment",
        )

    # ------------------------------------------------------------------
    # aggregate_ckd_quad → <name>  (always — no-op in mono)
    # ------------------------------------------------------------------

    def _aggregate_main(**kwargs):
        return logic.aggregate_ckd_quad(
            kwargs["mode_id"],
            kwargs[f"{name}_raw"],
            kwargs["spectral_grid"],
            kwargs["ckd_quads"],
            False,
        )

    pipeline.add_node(
        name,
        func=_aggregate_main,
        dependencies=["mode_id", f"{name}_raw", "spectral_grid", "ckd_quads"],
        description=f"Aggregate CKD quadrature → {name}",
        metadata=_FINAL_DATA,
    )

    if calc_var:

        def _aggregate_var(**kwargs):
            return logic.aggregate_ckd_quad(
                kwargs["mode_id"],
                kwargs[f"{name}_var_raw"],
                kwargs["spectral_grid"],
                kwargs["ckd_quads"],
                True,
            )

        pipeline.add_node(
            f"{name}_var",
            func=_aggregate_var,
            dependencies=[
                "mode_id",
                f"{name}_var_raw",
                "spectral_grid",
                "ckd_quads",
            ],
            description=f"Aggregate CKD quadrature → {name}_var",
            metadata=_FINAL_DATA,
        )

    # ------------------------------------------------------------------
    # radiosity  (sector_radiosity only)
    # Must be added before radiosity_srf which depends on it.
    # ------------------------------------------------------------------
    if var_name == "sector_radiosity":
        pipeline.add_node(
            f"radiosity{suffix}",
            func=lambda **kwargs: logic.radiosity(kwargs[name]),
            dependencies=[name],
            description="Aggregate sector radiosity",
            metadata=_FINAL_DATA,
        )

    # ------------------------------------------------------------------
    # SRF nodes  (CKD + apply_srf only)
    # ------------------------------------------------------------------
    if is_ckd and apply_srf:

        def _make_srf_node(src_name, is_variance=False):
            def _srf_func(**kwargs):
                return logic.apply_spectral_response(
                    kwargs[src_name], kwargs["srf"], is_variance
                )

            return _srf_func

        pipeline.add_node(
            f"{name}_srf",
            func=_make_srf_node(name),
            dependencies=[name, "srf"],
            description=f"Apply SRF → {name}_srf",
            metadata=_FINAL_DATA,
        )

        if calc_var:
            pipeline.add_node(
                f"{name}_srf_var",
                func=_make_srf_node(f"{name}_var", is_variance=True),
                dependencies=[f"{name}_var", "srf"],
                description=f"Apply SRF → {name}_srf_var",
                metadata=_FINAL_DATA,
            )

        if var_name == "sector_radiosity":
            pipeline.add_node(
                f"radiosity{suffix}_srf",
                func=_make_srf_node(f"radiosity{suffix}"),
                dependencies=[f"radiosity{suffix}", "srf"],
                description=f"Apply SRF → radiosity{suffix}_srf",
                metadata=_FINAL_DATA,
            )

    # ------------------------------------------------------------------
    # albedo  (sector_radiosity + distant)
    # ------------------------------------------------------------------
    if var_name == "sector_radiosity" and measure_distant:
        pipeline.add_node(
            f"albedo{suffix}",
            func=lambda **kwargs: logic.compute_albedo(
                kwargs[f"radiosity{suffix}"], kwargs["irradiance"]
            ),
            dependencies=[f"radiosity{suffix}", "irradiance"],
            description="Compute surface albedo",
            metadata=_FINAL_DATA,
        )

        if is_ckd and apply_srf:
            pipeline.add_node(
                f"albedo{suffix}_srf",
                func=lambda **kwargs: logic.compute_albedo(
                    kwargs[f"radiosity{suffix}_srf"], kwargs["irradiance_srf"]
                ),
                dependencies=[f"radiosity{suffix}_srf", "irradiance_srf"],
                description="Compute surface albedo (SRF-weighted)",
                metadata=_FINAL_DATA,
            )

    # ------------------------------------------------------------------
    # bidirectional_reflectance → brdf + brf  (radiance + distant)
    # ------------------------------------------------------------------
    if var_name == "radiance" and measure_distant:
        pipeline.add_node(
            f"_brdf_brf{suffix}",
            func=lambda **kwargs: logic.compute_bidirectional_reflectance(
                kwargs[name], kwargs["irradiance"], calc_stokes
            ),
            dependencies=[name, "irradiance"],
            description="Compute BRDF and BRF",
            outputs={f"brdf{suffix}": "brdf", f"brf{suffix}": "brf"},
        )
        pipeline.get_node(f"brdf{suffix}").metadata.update(_FINAL_DATA)
        pipeline.get_node(f"brf{suffix}").metadata.update(_FINAL_DATA)

        if is_ckd and apply_srf:
            pipeline.add_node(
                f"_brdf_brf{suffix}_srf",
                func=lambda **kwargs: logic.compute_bidirectional_reflectance(
                    kwargs[f"{name}_srf"], kwargs["irradiance_srf"], calc_stokes
                ),
                dependencies=[f"{name}_srf", "irradiance_srf"],
                description="Compute BRDF and BRF (SRF-weighted)",
                outputs={f"brdf{suffix}_srf": "brdf", f"brf{suffix}_srf": "brf"},
            )
            pipeline.get_node(f"brdf{suffix}_srf").metadata.update(_FINAL_DATA)
            pipeline.get_node(f"brf{suffix}_srf").metadata.update(_FINAL_DATA)
