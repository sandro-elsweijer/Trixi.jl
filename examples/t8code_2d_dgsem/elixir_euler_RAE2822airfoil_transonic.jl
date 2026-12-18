using Trixi
using OrdinaryDiffEqSSPRK

###############################################################################
# semidiscretization of the compressible Euler equations

equations = CompressibleEulerEquations2D(1.4)

# Transonic flow around the RAE 2822 airfoil at the conditions of AGARD case 6
# (Mach number 0.729, angle of attack 2.31 degrees). A shock forms on the upper side of
# the airfoil.
@inline function initial_condition_rae2822_transonic(x, t,
                                                     equations::CompressibleEulerEquations2D)
    # Free-stream state with a speed of sound of 1
    rho_freestream = 1.4
    p_freestream = 1.0
    mach_freestream = 0.729
    aoa = deg2rad(2.31)

    v1 = mach_freestream * cos(aoa)
    v2 = mach_freestream * sin(aoa)

    prim = SVector(rho_freestream, v1, v2, p_freestream)
    return prim2cons(prim, equations)
end

initial_condition = initial_condition_rae2822_transonic

polydeg = 3

# Up to version 0.13.0, `max_abs_speed_naive` was used as the default wave speed estimate of
# `const flux_lax_friedrichs = FluxLaxFriedrichs(), i.e., `FluxLaxFriedrichs(max_abs_speed = max_abs_speed_naive)`.
# In the `StepsizeCallback`, though, the less diffusive `max_abs_speeds` is employed which is consistent with `max_abs_speed`.
# Thus, we exchanged in PR#2458 the default wave speed used in the LLF flux to `max_abs_speed`.
# To ensure that every example still runs we specify explicitly `FluxLaxFriedrichs(max_abs_speed_naive)`.
# We remark, however, that the now default `max_abs_speed` is in general recommended due to compliance with the
# `StepsizeCallback` (CFL-Condition) and less diffusion.
surface_flux = FluxLaxFriedrichs(max_abs_speed_naive)
volume_flux = flux_ranocha

basis = LobattoLegendreBasis(polydeg)
shock_indicator = IndicatorHennemannGassner(equations, basis,
                                            alpha_max = 0.5,
                                            alpha_min = 0.001,
                                            alpha_smooth = true,
                                            variable = density_pressure)
volume_integral = VolumeIntegralShockCapturingHG(shock_indicator;
                                                 volume_flux_dg = volume_flux,
                                                 volume_flux_fv = surface_flux)

# DG Solver
solver = DGSEM(polydeg = polydeg, surface_flux = surface_flux,
               volume_integral = volume_integral)

# Coarse quadrilateral mesh (124 elements) with a C-type boundary layer of one element
# around the airfoil and its wake, and structured blocks with radial grid lines up to a
# circular far field with a radius of 10 chord lengths. The curved CAD geometry represents
# the airfoil and the far field exactly, so that few elements suffice, and adaptive mesh
# refinement adds resolution at the shock. The mesh and the CAD geometry were created
# with Gmsh by the script `rae2822_c_layer.py` in
# https://github.com/DLR-AMR/t8data/tree/main/meshes/trixi/elixir
# The CAD file (`.brep`) must have the same prefix as the mesh file (`.msh`).
mesh_file = Trixi.download("https://media.githubusercontent.com/media/DLR-AMR/t8data/TODO_COMMIT_HASH/meshes/trixi/elixir/rae2822_c_layer.msh",
                           joinpath(@__DIR__, "rae2822_c_layer.msh"))
Trixi.download("https://media.githubusercontent.com/media/DLR-AMR/t8data/TODO_COMMIT_HASH/meshes/trixi/elixir/rae2822_c_layer.brep",
               joinpath(@__DIR__, "rae2822_c_layer.brep"))

# Represent the boundaries exactly by the CAD geometry. This requires t8code with
# OpenCASCADE support. With `use_cad_geometry = false`, the elements are not curved.
use_cad_geometry = true

# The boundary names are the names of the physical groups in the mesh file.
mesh = T8codeMesh(mesh_file, 2; polydeg = polydeg, use_cad_geometry = use_cad_geometry)

boundary_conditions = (; farfield = BoundaryConditionFarField(initial_condition),
                       airfoil = boundary_condition_slip_wall)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_conditions)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 20.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 1000
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(interval = 5000,
                                     save_initial_solution = true,
                                     save_final_solution = true,
                                     solution_variables = cons2prim)

# Refine the mesh at the shock and coarsen it again where the flow is smooth. The shock is
# detected with the same type of indicator as for the shock capturing, which marks the
# shock more selectively than, e.g., `IndicatorLoehner`.
amr_indicator = IndicatorHennemannGassner(semi,
                                          alpha_max = 0.5,
                                          alpha_min = 0.001,
                                          alpha_smooth = false,
                                          variable = density_pressure)
amr_controller = ControllerThreeLevel(semi, amr_indicator,
                                      base_level = 0,
                                      med_level = 3, med_threshold = 0.0005,
                                      max_level = 5, max_threshold = 0.001)
amr_callback = AMRCallback(semi, amr_controller,
                           interval = 10,
                           adapt_initial_condition = true,
                           adapt_initial_condition_only_refine = true)

# With straight-sided elements (`use_cad_geometry = false`), CFL = 4 is unstable at the
# beginning when the refined elements at the shock are very thin
stepsize_callback = StepsizeCallback(cfl = 3.0)

callbacks = CallbackSet(summary_callback,
                        analysis_callback,
                        alive_callback,
                        save_solution,
                        amr_callback,
                        stepsize_callback)

###############################################################################
# run the simulation

sol = solve(ode, SSPRK104(; thread = Trixi.Threaded());
            dt = 1, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()...,
            callback = callbacks);
