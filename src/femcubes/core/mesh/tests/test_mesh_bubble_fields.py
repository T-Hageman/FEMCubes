"""Tests of the field family "CG_Bubble": quadratic Lagrange enriched with the bubbles of the conforming
Crouzeix-Raviart element (cell bubble; on tetrahedra also face bubbles).

Contracts: the space (quadratics and the bubbles, continuous, its DOFs), Dirichlet conditions on its boundary DOFs,
DG output, a monolithic step with a discontinuous linear field, the purpose of the family (the discrete divergence onto
discontinuous linear pressures is onto, where plain quadratic Lagrange is not), and adaptive refinement (quadratic
part exact, enriched part interpolated and continuous, full installation with a solution step).
"""

import itertools

from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix
from mpi4py import MPI
import numpy as np
import pytest
import ufl

from femcubes.core.mesh.mesh import Mesh
from femcubes.core.mesh.refinement import (
    CellIndicatorResult,
    FieldThresholdIndicatorConfig,
    RefinementConfig,
    expand_refinement_buffer,
    refine_mesh_topology,
    snapshot_registered_fields,
    transfer_standard_fields,
)
from femcubes.core.params_template import ParamsTemplate

#: DOFs of a scalar CG_Bubble field per cell: quadratic (6, 10) plus the cell bubble and, in 3-D, four face bubbles.
CELL_DOFS = {2: 7, 3: 15}
#: High-degree measure for exact error integrals in the tests (not a weak form of a model).
EXACT = {"quadrature_degree": 10}


def _mesh(dim, n=2, **extra):
    class Params(ParamsTemplate):
        MeshType = "Rectangle"
        Lx = 1.0
        Ly = 1.0
        dx = 1.0 / n

    params = Params()
    params.dim = dim
    if dim == 3:
        params.Lz = 1.0
    for key, value in extra.items():
        setattr(params, key, value)
    return Mesh(params)


def _quadratic(dim):
    if dim == 2:
        return lambda x: 1.0 + x[0] - 2.0 * x[1] + 3.0 * x[0] ** 2 - x[0] * x[1] + 0.5 * x[1] ** 2
    return lambda x: 1.0 + x[0] - 2.0 * x[1] + x[2] + 3.0 * x[0] ** 2 - x[0] * x[1] + 0.5 * x[1] * x[2] - x[2] ** 2


def _l2(expression, msh):
    return np.sqrt(msh.comm.allreduce(fem.assemble_scalar(fem.form(expression**2 * ufl.dx(metadata=EXACT))), op=MPI.SUM))


def _jump(field):
    msh = field.function_space.mesh
    jump = fem.assemble_scalar(fem.form(ufl.inner(ufl.jump(field), ufl.jump(field)) * ufl.dS(metadata=EXACT)))
    return np.sqrt(msh.comm.allreduce(jump, op=MPI.SUM))


# ----------------------------------------------------------------------
# The space
# ----------------------------------------------------------------------

@pytest.mark.parametrize("dim", [2, 3])
def test_the_space_holds_the_quadratics_and_one_bubble_per_cell_and_face(dim):
    mesh = _mesh(dim)
    field = mesh.Add_Field("w", "Enriched field", "CG_Bubble", 2)
    msh = mesh.mesh
    space = field.function_space
    assert space.dofmap.cell_dofs(0).size == CELL_DOFS[dim]
    tdim = msh.topology.dim
    counts = []
    for entity_dim in range(tdim + 1):
        msh.topology.create_entities(entity_dim)
        counts.append(msh.topology.index_map(entity_dim).size_global)
    # vertices and edges (quadratic part), faces in 3-D and cells (bubbles)
    expected = counts[0] + counts[1] + (counts[2] if dim == 3 else 0) + counts[tdim]
    assert space.dofmap.index_map.size_global == expected
    assert mesh.field_order["w"] == 2 and mesh.field_type["w"] == "CG_Bubble"

    quadratic = _quadratic(dim)
    field.interpolate(quadratic)
    assert _l2(field - quadratic(ufl.SpatialCoordinate(msh)), msh) < 1e-13

    # with random coefficients the field is continuous across every interior facet
    field.x.array[:] = np.random.default_rng(3).uniform(-1.0, 1.0, field.x.array.size)
    field.x.scatter_forward()
    assert _jump(field) < 1e-12 * _l2(field, msh)


@pytest.mark.parametrize("dim", [2, 3])
def test_the_dofs_of_cells_and_faces_are_their_bubbles_with_value_one_at_the_centroid(dim):
    # The basis function of the cell DOF is the cell bubble (d + 1)^(d + 1) lambda_1 ... lambda_(d+1). That of a face
    # DOF (3-D) is, on its face, the face bubble 27 lambda_i lambda_j lambda_k; inside the cell it also holds a multiple
    # of the cell bubble, so that it vanishes at the cell centroid (the DOFs are a dual basis).
    mesh = _mesh(dim, n=1)
    field = mesh.Add_Field("w", "Enriched field", "CG_Bubble", 2)
    msh = mesh.mesh
    tdim = msh.topology.dim
    space = field.function_space
    layout = space.dofmap.dof_layout
    cell = 0
    vertices = msh.geometry.x[msh.geometry.dofmap[cell]]
    rng = np.random.default_rng(2)

    def values_at(barycentric):
        return field.eval(barycentric @ vertices, np.full(barycentric.shape[0], cell, dtype=np.int32)).ravel()

    field.x.array[:] = 0.0
    field.x.array[space.dofmap.cell_dofs(cell)[layout.entity_dofs(tdim, 0)]] = 1.0
    points = rng.dirichlet(np.ones(tdim + 1), size=20)
    np.testing.assert_allclose(values_at(points), np.prod(points, axis=1) * (tdim + 1) ** (tdim + 1), rtol=0.0, atol=1e-13)
    if dim == 2:
        return
    msh.topology.create_connectivity(3, 2)
    msh.topology.create_connectivity(2, 0)
    for local, face in enumerate(msh.topology.connectivity(3, 2).links(cell)):
        field.x.array[:] = 0.0
        field.x.array[space.dofmap.cell_dofs(cell)[layout.entity_dofs(2, local)]] = 1.0
        corners = msh.geometry.x[msh.topology.connectivity(2, 0).links(face)]
        on = [int(np.flatnonzero(np.all(np.isclose(vertices, corner), axis=1))[0]) for corner in corners]
        trace = np.zeros((20, 4))
        trace[:, on] = rng.dirichlet(np.ones(3), size=20)
        np.testing.assert_allclose(values_at(trace), 27.0 * np.prod(trace[:, on], axis=1), rtol=0.0, atol=1e-13)
        others = [other for other in range(4) if other not in on]
        np.testing.assert_allclose(values_at(np.full((1, 4), 0.25)), 0.0, atol=1e-13)
        assert len(others) == 1


@pytest.mark.parametrize("order", [1, 3])
def test_other_orders_are_rejected(order):
    mesh = _mesh(2)
    with pytest.raises(ValueError, match="CG_Bubble fields are quadratic"):
        mesh.Add_Field("w", "Enriched field", "CG_Bubble", order)


def test_a_vector_field_and_its_registration_are_those_of_the_family():
    mesh = _mesh(2)
    u = mesh.Add_Vector_Field("u", "Displacement", "CG_Bubble", 2, 2)
    assert mesh.field_type["u"] == "CG_Bubble Vector"
    assert u.function_space.dofmap.index_map_bs == 2
    assert mesh.Add_Vector_Field("u", "Displacement", "CG_Bubble", 2, 2) is u
    with pytest.raises(ValueError, match="incompatible definition"):
        mesh.Add_Vector_Field("u", "Displacement", "CG", 2, 2)


# ----------------------------------------------------------------------
# Conditions and output
# ----------------------------------------------------------------------

@pytest.mark.parametrize("dim", [2, 3])
def test_a_dirichlet_condition_prescribes_the_trace_and_leaves_the_bubbles_free(dim):
    mesh = _mesh(dim)
    u = mesh.Add_Vector_Field("u", "Displacement", "CG_Bubble", 2, dim)
    u.x.array[:] = np.random.default_rng(5).uniform(-1.0, 1.0, u.x.array.size)
    u.x.scatter_forward()
    before = u.x.array.copy()
    target = 0.75
    (bc,) = mesh.Build_Increment_Dirichlet_BCs("u", "left", target, component=0)
    increment = fem.Function(u.function_space)
    bc.set(increment.x.array)  # the condition constrains the update: target - current on its DOFs
    u.x.array[:] -= increment.x.array
    ds = mesh.Get_Field_Boundary_Integrator("u", "left")
    error = fem.assemble_scalar(fem.form((u[0] - target) ** 2 * ds))
    assert abs(error) < 1e-26
    # only the DOFs of the boundary facets changed: no bubble of a cell (the bubbles of the boundary faces in 3-D are
    # DOFs of those faces)
    changed = np.flatnonzero(u.x.array != before) // 2 if dim == 2 else np.flatnonzero(u.x.array != before) // 3
    layout = u.function_space.dofmap.dof_layout
    tdim = mesh.mesh.topology.dim
    interior = u.function_space.dofmap.list[:, layout.entity_dofs(tdim, 0)].ravel()
    assert not np.isin(changed, interior).any()


def test_the_output_holds_the_values_at_the_vertices_and_edge_midpoints():
    mesh = _mesh(2)
    w = mesh.Add_Field("w", "Enriched field", "CG_Bubble", 2)
    w.x.array[:] = np.random.default_rng(7).uniform(-1.0, 1.0, w.x.array.size)
    w.x.scatter_forward()
    prepared = mesh.Prepare_Field_For_Output("w")
    space = prepared.function_space
    assert space.element.basix_element.degree == 2
    output = fem.Function(space)
    output.x.array[:] = prepared.values
    # at the DG nodes (vertices and edge midpoints) the output is the field itself
    nodes = space.tabulate_dof_coordinates()
    cells = np.repeat(np.arange(space.dofmap.list.shape[0]), space.dofmap.list.shape[1])
    order = space.dofmap.list.ravel()
    values = w.eval(nodes[order], cells.astype(np.int32)).ravel()
    np.testing.assert_allclose(output.x.array[order], values, rtol=0.0, atol=1e-13)


# ----------------------------------------------------------------------
# A monolithic step with a discontinuous linear field: the purpose of the family
# ----------------------------------------------------------------------

def test_a_step_with_a_discontinuous_linear_field_has_a_block_layout():
    mesh = _mesh(2)
    mesh.Add_Vector_Field("u", "Displacement", "CG_Bubble", 2, 2)
    mesh.Add_Field("p", "Pressure", "DG", 1)
    mesh.Add_Vector_TestFunction("u", 2, 0)
    mesh.Add_TestFunction("p", 0)
    mesh.finalize_test_functions()
    offsets = mesh.get_step_block_offsets(0)
    u_size = mesh.fields["u"].function_space.dofmap.index_map.size_local * 2
    assert offsets[1] - offsets[0] == u_size


def _divergence_rank_deficiency(dim, family):
    """dim Q - rank of B = (int q div v) with v zero on the whole boundary, q discontinuous linear (serial, dense)."""
    mesh = _mesh(dim, n=3 if dim == 2 else 2)
    msh = mesh.mesh
    u = mesh.Add_Vector_Field("u", "Velocity", family, 2, dim)
    p = mesh.Add_Field("p", "Pressure", "DG", 1)
    V, Q = u.function_space, p.function_space
    form = fem.form(ufl.TestFunction(Q) * ufl.div(ufl.TrialFunction(V)) * ufl.dx(metadata=EXACT))
    matrix = assemble_matrix(form)
    matrix.assemble()
    dense = matrix.convert("dense").getDenseArray()
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    from dolfinx import mesh as dmesh

    boundary = fem.locate_dofs_topological(V, tdim - 1, dmesh.exterior_facet_indices(msh.topology))
    columns = np.setdiff1d(np.arange(dense.shape[1]), np.concatenate([boundary * dim + c for c in range(dim)]))
    singular = np.linalg.svd(dense[:, columns], compute_uv=False)
    return int(dense.shape[0] - np.count_nonzero(singular > 1e-10 * singular.max()))


@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="dense serial check")
@pytest.mark.parametrize("dim", [2, 3])
def test_the_divergence_onto_discontinuous_linear_pressures_is_onto_up_to_constants(dim):
    # Crouzeix-Raviart: only the constant pressure is not controlled (v = 0 on the whole boundary). On tetrahedra plain
    # quadratic Lagrange leaves many pressure modes (P2-P0 is not stable in 3-D); on these triangle meshes it has none,
    # its inf-sup constant only degrades with h, which a rank does not show.
    assert _divergence_rank_deficiency(dim, "CG_Bubble") == 1
    if dim == 3:
        assert _divergence_rank_deficiency(dim, "CG") > 1


# ----------------------------------------------------------------------
# Adaptive refinement
# ----------------------------------------------------------------------

def _refine_middle(mesh_wrapper):
    mesh = mesh_wrapper.mesh
    tdim = mesh.topology.dim
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    marked = np.zeros(cells.size, dtype=bool)
    marked[cells.size // 2] = True
    indicator = CellIndicatorResult(cells=cells, values=marked.astype(float), diameters=mesh.h(tdim, cells),
                                    threshold_mask=marked.copy(), size_mask=np.ones(cells.size, dtype=bool),
                                    marked_mask=marked.copy())
    return refine_mesh_topology(mesh, expand_refinement_buffer(mesh_wrapper, indicator, 1, target_h=0.01))


@pytest.mark.parametrize("dim", [2, 3])
def test_refinement_transfers_the_quadratic_part_exactly_and_keeps_the_field_continuous(dim):
    mesh = _mesh(dim)
    quadratic = mesh.Add_Field("quadratic", "Quadratic", "CG_Bubble", 2)
    enriched = mesh.Add_Vector_Field("enriched", "With bubbles", "CG_Bubble", 2, dim)
    quadratic.interpolate(_quadratic(dim))
    enriched.x.array[:] = np.random.default_rng(11).uniform(-1.0, 1.0, enriched.x.array.size)
    for field in (quadratic, enriched):
        field.x.scatter_forward()
    artifacts = _refine_middle(mesh)
    assert artifacts.report.occurred
    transferred = transfer_standard_fields(snapshot_registered_fields(mesh), artifacts)
    target = artifacts.refined_mesh

    moved = transferred.fields["quadratic"]
    assert _l2(moved - _quadratic(dim)(ufl.SpatialCoordinate(target)), target) < 1e-12
    field = transferred.fields["enriched"]
    assert _jump(field) < 1e-12 * _l2(field, target)
    # The children evaluate the parent at their interpolation points: the transferred field equals the source at the
    # vertices of the refined mesh (also the new ones, edge midpoints of the parents)
    vertices = target.geometry.x
    source_cells = _cells_containing(mesh.mesh, vertices)
    target_cells = _cells_containing(target, vertices)
    np.testing.assert_allclose(field.eval(vertices, target_cells), enriched.eval(vertices, source_cells), rtol=0.0, atol=1e-12)


def _cells_containing(msh, points):
    from dolfinx import geometry

    tree = geometry.bb_tree(msh, msh.topology.dim)
    candidates = geometry.compute_collisions_points(tree, points)
    colliding = geometry.compute_colliding_cells(msh, candidates, points)
    return np.array([colliding.links(i)[0] for i in range(points.shape[0])], dtype=np.int32)


def test_a_solution_step_with_the_family_is_refined_and_installed():
    mesh = _mesh(2)
    u = mesh.Add_Vector_Field("u", "Displacement", "CG_Bubble", 2, 2)
    mesh.Add_Field("p", "Pressure", "DG", 1)
    mesh.Add_Vector_TestFunction("u", 2, 0)
    mesh.Add_TestFunction("p", 0)
    mesh.finalize_test_functions()
    indicator = mesh.Add_Field("indicator", "Indicator", "DG", 0)
    indicator.interpolate(lambda x: (np.abs(x[0] - 0.5) < 0.3).astype(float))
    u.interpolate(lambda x: np.vstack((x[0] ** 2, x[0] * x[1])))
    config = RefinementConfig(enabled=True, indicator=FieldThresholdIndicatorConfig(field="indicator", threshold=0.5),
                              target_h=0.1, buffer_layers=0)
    assert mesh.Refine_From_Indicator(config).installed
    assert mesh.remesh_epoch == 1
    moved = mesh.fields["u"]
    assert mesh.field_definitions["u"].family == "CG_Bubble"
    exact = ufl.as_vector((ufl.SpatialCoordinate(mesh.mesh)[0] ** 2, ufl.SpatialCoordinate(mesh.mesh)[0] * ufl.SpatialCoordinate(mesh.mesh)[1]))
    assert _l2(ufl.sqrt(ufl.inner(moved - exact, moved - exact)), mesh.mesh) < 1e-12
    assert mesh.mixed_spaces[0]["field_names"] == ["u", "p"]
