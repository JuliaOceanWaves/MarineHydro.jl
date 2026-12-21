using MarineHydro
using PyCall
using Test
using DimensionalData

# `label_hydrodynamic_coefficients` must match the raw layout of
# `hydrodynamic_coefficients` for every way `forward_speeds` can be given:
#   radiation (influenced, radiating, ω, U[, β]), forces (influenced, ω, β, U).
# The β axis on radiation arrays is present whenever `forward_speeds` is passed,
# including an explicit zero speed.

cpt = pyimport("capytaine")
cptmesh = cpt.mesh_sphere(radius=1.0, center=(0, 0, 0), resolution=(4, 4))
cptmesh.keep_immersed_part(inplace=true)
floatingbody = FloatingBody(Mesh(cptmesh), ["Heave", "Pitch"], [0.0, 0.0, 0.0], "sphere")

ωs = [0.8, 1.2]
βs = [0.0, π / 4]
dofs = [:Heave, :Pitch]
base = (wave_frequencies=ωs, wave_directions=βs, radiating_dofs=dofs)

function check_labels(parameters, formulation)
    data = hydrodynamic_coefficients(floatingbody, parameters, formulation)
    labeled = label_hydrodynamic_coefficients(data, parameters, floatingbody)
    Us = get(parameters, :forward_speeds, [0])

    for field in (:added_mass, :radiation_damping, :diffraction_force,
            :Froude_Krylov_force, :excitation_force)
        raw = getproperty(data, field)
        lab = labeled[field]
        @test size(lab) == size(raw)
        @test parent(lab) == raw
    end

    A = labeled.added_mass
    @test collect(lookup(A, :influenced_dofs)) == dofs
    @test collect(lookup(A, :radiating_dofs)) == dofs
    @test collect(lookup(A, :wave_frequencies)) == ωs
    @test collect(lookup(A, :forward_speeds)) == Us
    if :forward_speeds in keys(parameters)
        @test ndims(A) == 5
        @test collect(lookup(A, :wave_directions)) == βs
        # Spot-check a labeled lookup against the raw (inf, rad, ω, U, β) index.
        @test A[influenced_dofs=At(:Pitch), radiating_dofs=At(:Heave),
                wave_frequencies=At(ωs[2]), forward_speeds=At(Us[end]),
                wave_directions=At(βs[2])] == data.added_mass[2, 1, 2, end, 2]
    else
        @test ndims(A) == 4
        @test !hasdim(A, :wave_directions)
    end

    F = labeled.excitation_force
    @test collect(lookup(F, :wave_directions)) == βs
    @test F[influenced_dofs=At(:Heave), wave_frequencies=At(ωs[1]),
            wave_directions=At(βs[2]), forward_speeds=At(Us[end])] ==
          data.excitation_force[1, 1, 2, end]

    # compute_and_label_hydrodynamic_coefficients goes through the same path.
    @test size(compute_and_label_hydrodynamic_coefficients(parameters, floatingbody;
        formulation=formulation).added_mass) == size(data.added_mass)
end

@testset "label_hydrodynamic_coefficients matches raw layout" begin
    cases = [
        "forward_speeds omitted" => base,
        "forward_speeds = [0]" => merge(base, (forward_speeds=[0],)),
        "forward_speeds = [0.0]" => merge(base, (forward_speeds=[0.0],)),
        "forward_speeds = [1.0]" => merge(base, (forward_speeds=[1.0],)),
        "forward_speeds = [0.0, 1.0]" => merge(base, (forward_speeds=[0.0, 1.0],)),
    ]
    for formulation in (DirectBEM(), IndirectBEM()), (name, parameters) in cases
        # Nonzero forward speed is only implemented for the indirect method.
        any(!iszero, get(parameters, :forward_speeds, [0])) && formulation isa DirectBEM && continue
        @testset "$(nameof(typeof(formulation))): $name" begin
            check_labels(parameters, formulation)
        end
    end
end
