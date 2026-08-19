"""
Post-processing pipeline definitions for the accumulator experiment.
"""

from __future__ import annotations

from . import logic
from .engine import Pipeline

_FINAL_DATA = {"final": True, "kind": "data"}
_FINAL_COORD = {"final": True, "kind": "coord"}


def build_pipeline(config: dict) -> Pipeline:
    """
    Build a post-processing pipeline for the accumulator experiment from a
    configuration dictionary.

    Parameters
    ----------
    config : dict
        Pipeline configuration dictionary. Expected keys:

        ``mode_id`` : str
            Eradiate mode identifier.
        ``var_name`` : str
            Name of the processed physical variable.
        ``var_metadata`` : dict
            Metadata to attach to the variable data array.

    Returns
    -------
    .Pipeline
        A configured pipeline ready for execution.
    """
    pipeline = Pipeline()
    var_name = config["var_name"]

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
    # gather_tensors — expands into spp, <var>_raw
    # ------------------------------------------------------------------
    def _gather_tensors(
        mode_id, var_name, var_metadata, tensors, tensor_to_dataarray, solar_angles
    ):
        return logic.gather_tensors(
            mode_id,
            var_name,
            var_metadata,
            tensors,
            tensor_to_dataarray,
            solar_angles,
        )

    pipeline.add_node(
        "_gather_tensors",
        func=_gather_tensors,
        dependencies=[
            "mode_id",
            "var_name",
            "var_metadata",
            "tensors",
            "tensor_to_dataarray",
            "solar_angles",
        ],
        description="Gather raw tensors into xarray arrays",
        outputs=["spp", f"{var_name}_raw"],
    )

    # ------------------------------------------------------------------
    # aggregate_ckd_quad → <var>  (always — no-op in mono)
    # ------------------------------------------------------------------
    def _aggregate_main(**kwargs):
        return logic.aggregate_ckd_quad(
            kwargs["mode_id"],
            kwargs[f"{var_name}_raw"],
            kwargs["spectral_grid"],
            kwargs["ckd_quads"],
            False,
        )

    pipeline.add_node(
        var_name,
        func=_aggregate_main,
        dependencies=["mode_id", f"{var_name}_raw", "spectral_grid", "ckd_quads"],
        description=f"Aggregate CKD quadrature → {var_name}",
        metadata=_FINAL_DATA,
    )

    return pipeline
