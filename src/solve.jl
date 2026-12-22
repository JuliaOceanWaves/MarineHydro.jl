
# Place hull BCs onto hull+lid without setindex! (Zygote) and without BLAS
# `ger` (Enzyme reverse cannot load `zger_64_` on some platforms).
function _pad_hull_bc(bc_on_hull, hull_mask)
    v = vec(bc_on_hull)
    n = length(hull_mask)
    length(v) == n && return v
    T = eltype(v)
    idx = findall(hull_mask)
    return T[sum(i == idx[k] ? v[k] : zero(T) for k in eachindex(idx)) for i in 1:n]
end

function _problem_omega_k(problem)
    if problem.forward_speed == 0
        return problem.omega, problem.wavenumber
    else
        return problem.encountered_omega, problem.encountered_wavenumber
    end
end

# Lid type is a parameter (`Nothing` vs mesh). Dispatch, do not `isnothing`.
_mesh_including_lid(problem) = _body_mesh_lid(problem.floatingbody)
_body_mesh_lid(fb::FloatingBody{<:Any, Nothing}) = (fb.mesh, trues(fb.mesh.nfaces))
function _body_mesh_lid(fb::FloatingBody)
    mesh = fb.mesh + fb.lid_mesh
    hull_mask = eachrow(mesh.faces) .∈ Ref(eachrow(fb.mesh.faces))
    return mesh, hull_mask
end

# Use the mesh already on the body. `FloatingBody{<:Mesh}` stays on the dense
# comprehension path; `FloatingBody{<:StaticArraysMesh}` uses the vectorized
# kernels. Convert once when you build the body — not inside the solve.
_assembly_mesh(mesh) = mesh

function _maybe_forward_speed_pressure(problem, wavenumber, mesh, hull_mask, sources,
        pressure_on_hull, formulation)
    iszero(problem.forward_speed) && return pressure_on_hull
    is_direct(formulation) && throw(ArgumentError(
        "nonzero forward speed is not supported with the direct method; use IndirectBEM (direct = false)"))
    _, K = assemble_matrices(formulation.greens, mesh, wavenumber; direct=false, all_normals=[1, 0, 0])
    # `_mulvec`, not BLAS `*`: Enzyme reverse of zgemv needs `zger_64_`, which
    # fails to load on some platforms (same workaround as the D·bc matvec).
    partial_phi_partial_x = _mulvec(K, sources)
    return pressure_on_hull + problem.rho * problem.forward_speed * partial_phi_partial_x[hull_mask]
end

function _finish_solve(problem, omega, wavenumber, S, D, mesh, hull_mask, bc, formulation)
    direct = is_direct(formulation)
    potential, sources = solve(D, S, bc; direct)
    pressure = 1im * problem.rho * omega * potential
    pressure_on_hull = _maybe_forward_speed_pressure(problem, wavenumber, mesh, hull_mask,
        sources, pressure[hull_mask], formulation)
    forces = integrate_pressure(problem.floatingbody, problem.influenced_dofs, pressure_on_hull)
    # See `_enzyme_infer_barrier` (Julia 1.10 + Enzyme).
    return _enzyme_infer_barrier(make_result(problem, forces))
end

# `solve(prob)` / `solve(prob, DirectBEM())` — same name as the linear-system
# `solve(D, S, bc)`, dispatched on the first argument.
function solve(problem::LinearPotentialFlowProblem, formulation::BEMFormulation=DirectBEM())
    return _solve(_solve_entry_barrier(problem), formulation)
end

# On Julia >= 1.11 (seen on Linux / 1.13 with Enzyme 0.13), Enzyme reverse mode
# miscompiles a fully inferred `solve` of a problem on a `StaticArraysMesh`: the
# augmented primal reads a bad pointer and segfaults in the first array access
# (`radiation_bc`). Calling `_solve` through an inference barrier makes Enzyme
# differentiate it behind a dynamic dispatch, which works and gives the same
# gradient. Dense `Mesh` problems (Zygote) and Julia 1.10 are left as they were.
_solve_entry_barrier(problem) = problem
@static if VERSION >= v"1.11"
    _solve_entry_barrier(problem::Union{RadiationProblem{T, B}, DiffractionProblem{T, B}}) where {
        T, B <: FloatingBody{<:StaticArraysMesh}} = Base.inferencebarrier(problem)
end

function _solve(problem::LinearPotentialFlowProblem, formulation::BEMFormulation)
    omega, wavenumber = _problem_omega_k(problem)
    mesh, hull_mask = _mesh_including_lid(problem)
    bc = _pad_hull_bc(vec(compute_bc(problem)), hull_mask)
    S, D = assemble_matrices(formulation.greens, _assembly_mesh(mesh), wavenumber; direct=is_direct(formulation))
    return _finish_solve(problem, omega, wavenumber, S, D, mesh, hull_mask, bc, formulation)
end

# ---------------------------------------------------------------------------
# Problems that share matrices
# ---------------------------------------------------------------------------
# Radiation and diffraction problems on one body at one (encounter) wavenumber
# use the same S and D (or K), so `_solve_shared` assembles them once, stacks
# every problem's boundary condition as a column of one N×k right-hand side,
# and solves all columns against a single LU factorization. Nothing is cached
# between calls: S, D and the solution flow through ordinary arguments, so the
# existing `_linearsolve` / `_mulvec` reverse rules add every column's
# contribution into the gradients of S and D. The caller decides which problems
# share matrices (see `_solve_frequency`); this function assumes they do.

# One boundary-condition column per problem, padded onto hull + lid.
_bc_columns(problems, hull_mask) =
    reduce(hcat, [_pad_hull_bc(vec(compute_bc(p)), hull_mask) for p in problems])

function _bc_matrix(radiation, diffraction, hull_mask)
    isempty(radiation) && return _bc_columns(diffraction, hull_mask)
    isempty(diffraction) && return _bc_columns(radiation, hull_mask)
    return hcat(_bc_columns(radiation, hull_mask), _bc_columns(diffraction, hull_mask))
end

# Pick a concrete first problem so the shared method below is inferred. The
# StaticArraysMesh inference barrier of `solve(problem)` applies here too.
function _solve_shared(radiation::AbstractVector, diffraction::AbstractVector, formulation)
    p1 = isempty(radiation) ? first(diffraction) : first(radiation)
    return _solve_shared(_shared_entry_barrier(p1), radiation, diffraction, formulation)
end

# Julia 1.10 + Enzyme 0.13: once other Enzyme code has been compiled in the same
# session (as in the test suite), compiling a fully inferred call into the
# shared solve fails with "Illegal calling convention fixup". A dynamic
# dispatch here (one per frequency) avoids it and gives the same gradient.
@static if VERSION < v"1.11"
    _shared_entry_barrier(p) = Base.inferencebarrier(p)
else
    _shared_entry_barrier(p) = _solve_entry_barrier(p)
end

function _solve_shared(p1, radiation, diffraction, formulation)
    _, wavenumber = _problem_omega_k(p1)
    mesh, hull_mask = _mesh_including_lid(p1)
    direct = is_direct(formulation)
    S, D = assemble_matrices(formulation.greens, _assembly_mesh(mesh), wavenumber; direct)
    potential, sources = solve(D, S, _bc_matrix(radiation, diffraction, hull_mask); direct)
    dphidx = _forward_speed_dphidx(p1, wavenumber, mesh, sources, potential, formulation)
    n_rad = length(radiation)
    # Empty kinds return the same typed empty vector as `solve(problems)`.
    rad = isempty(radiation) ? solve(radiation, formulation) :
        [_column_result(radiation[j], j, potential, dphidx, hull_mask) for j in eachindex(radiation)]
    dif = isempty(diffraction) ? solve(diffraction, formulation) :
        [_column_result(diffraction[j], n_rad + j, potential, dphidx, hull_mask) for j in eachindex(diffraction)]
    return rad, dif
end

# ∂φ/∂x on every column for the forward-speed pressure term, with one K for the
# whole group. At zero speed it is never read; returning `potential` keeps the
# return type the same in both branches.
function _forward_speed_dphidx(p1, wavenumber, mesh, sources, potential, formulation)
    iszero(p1.forward_speed) && return potential
    is_direct(formulation) && throw(ArgumentError(
        "nonzero forward speed is not supported with the direct method; use IndirectBEM (direct = false)"))
    _, K = assemble_matrices(formulation.greens, mesh, wavenumber; direct=false, all_normals=[1, 0, 0])
    return _mulvec(K, sources)
end

function _column_result(problem, j, potential, dphidx, hull_mask)
    omega, _ = _problem_omega_k(problem)
    pressure = 1im * problem.rho * omega * potential[:, j]
    pressure_on_hull = pressure[hull_mask]
    if !iszero(problem.forward_speed)
        pressure_on_hull = pressure_on_hull + problem.rho * problem.forward_speed * dphidx[hull_mask, j]
    end
    forces = integrate_pressure(problem.floatingbody, problem.influenced_dofs, pressure_on_hull)
    # See `_enzyme_infer_barrier` (Julia 1.10 + Enzyme).
    return _enzyme_infer_barrier(make_result(problem, forces))
end


function solve_problem(problem::LinearPotentialFlowProblem;
        formulation=nothing, direct::Bool=true, gf::String="Wu", greens_functions=nothing)
    return solve(problem, bem_formulation(; formulation, direct, gf, greens_functions))
end

_empty_results(::Type{P}) where {P<:RadiationProblem} = RadiationResult{P}[]
_empty_results(::Type{P}) where {P<:DiffractionProblem} = DiffractionResult{P}[]

function solve(problems::AbstractVector{P}, formulation::BEMFormulation=DirectBEM()) where {P<:LinearPotentialFlowProblem}
    isempty(problems) && return _empty_results(P)
    return map(p -> solve(p, formulation), problems)
end

function solve_all_problems(problems::AbstractVector{<:LinearPotentialFlowProblem};
        formulation=nothing, direct::Bool=true, gf::String="Wu", greens_functions=nothing)
    return solve(problems, bem_formulation(; formulation, direct, gf, greens_functions))
end
