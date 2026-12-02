"""The part of cedalion's cedalion/sim/synthetic_hrf.py that optopro uses: a blob of
activity on the cortex. Only the imports changed."""

from __future__ import annotations

import numpy as np
import scipy.stats as stats
import xarray as xr

import optopro._cedalion.dataclasses.geometry as cdg
from optopro._cedalion import units

QLength = QConcentration = object   # cedalion's annotations (cdt.QLength, cdt.QConcentration)


def build_spatial_activation(
    head_model: "TwoSurfaceHeadModel",
    seed_vertex: int,
    spatial_scale: QLength = 1 * units.cm,
    intensity_scale: QConcentration = 1 * units.micromolar,
    hbr_scale: float = None,
    m: float = 10.0,
):
    """Generates a spatial activation at a seed vertex.

    This function generates a blob of activity on the brain surface.
    The blob is centered at the seed vertex.
    Geodesic distances, and therefore also the blob, can be distorded
    due to mesh decimation or unsuitable m value.

    Args:
        head_model ("TwoSurfaceHeadModel"): Head model with brain and scalp surfaces.
        seed_vertex (int): Index of the seed vertex.
        spatial_scale (Quantity): Scale of the spatial size.
        intensity_scale (Quantity): Scaling factor for the intensity of the blob.
        hbr_scale (float): Scaling factor for HbR relative to HbO. If None, the blob
            will have no concentration dimension and only represent HbO.
        m (float): Geodesic distance parameter. Larger values of m will smooth &
            regularize the distance computation. Smaller values of m will roughen and
            will usually increase error in the distance computation.

    Returns:
        xr.DataArray: Spatial image with activation values for each vertex.

    Initial Contributors:
        - Thomas Fischer | t.fischer.1@campus.tu-berlin.de | 2024

    """

    spatial_scale_unit = (
        (spatial_scale / head_model.brain.units).to_base_units().magnitude
    )

    seed_pos = head_model.brain.mesh.vertices[seed_vertex]

    # if the mesh is not contiguous:
    # only calculate distances on the submesh on which the seed vertex lies

    # get a list of the distinct submeshes
    mesh_split = head_model.brain.mesh.split(only_watertight=False)

    # check in which submesh the seed vertex is
    for i, submesh in enumerate(mesh_split):
        if seed_pos in submesh.vertices:
            break

    # get index of the seed vertex in the submesh
    seed_vertex = np.where((submesh.vertices == seed_pos).all(axis=1))[0]

    # create a pycortex surface of the submesh to calculate geodesic distances
    cortex_surface = cdg.PycortexSurface(
        cdg.SimpleMesh(submesh.vertices, submesh.faces),
        crs=head_model.brain.crs,
        units=head_model.brain.units,
    )
    distances_on_submesh = cortex_surface.geodesic_distance([seed_vertex], m=m)

    # find indices of submesh in original mesh
    # convert meshes into set of tuples for fast lookup
    submesh_set = set(map(tuple, submesh.vertices))
    submesh_indices = [
        i
        for i, coord in enumerate(map(tuple, head_model.brain.mesh.vertices))
        if coord in submesh_set
    ]

    # set distances on vertices outside of the submesh to inf
    distances_from_seed = np.ones(head_model.brain.mesh.vertices.shape[0]) * np.inf
    distances_from_seed[submesh_indices] = distances_on_submesh

    # plug the distances in a normal distribution
    norm_pdf = stats.norm(scale=spatial_scale_unit).pdf

    blob_img = norm_pdf(distances_from_seed)
    blob_img = blob_img / np.max(blob_img)
    blob_img = xr.DataArray(blob_img, dims=["vertex"])

    if hbr_scale is not None:
        blob_img = np.stack([blob_img, blob_img * hbr_scale], axis=1)
        blob_img = xr.DataArray(
            blob_img,
            dims=["vertex", "chromo"],
            coords={"chromo": ["HbO", "HbR"]},
        )

    blob_img = blob_img * intensity_scale

    blob_img = blob_img.pint.to(units.molar)

    return blob_img
