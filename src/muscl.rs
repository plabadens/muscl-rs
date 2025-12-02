use crate::hydro::{Conservative, EnergyType, Flux, HydroExperiment, HydroType, Primitive, Real};
use crate::matrix::Matrix;

// ─────────────────────────────────────────────────────────────────────────────
// Data structures
// ─────────────────────────────────────────────────────────────────────────────

/// Spatial derivatives in x and y directions
pub struct Deriv2D {
    pub dx: Matrix<Real>,
    pub dy: Matrix<Real>,
}

/// Slopes for all primitive variables
struct PrimitiveSlopes {
    density: Deriv2D,
    velocity_x: Deriv2D,
    velocity_y: Deriv2D,
    pressure: Deriv2D,
}

/// Time derivatives of primitive variables
struct TimeDerivatives {
    density: Matrix<Real>,
    velocity_x: Matrix<Real>,
    velocity_y: Matrix<Real>,
    pressure: Matrix<Real>,
}

/// Precomputed quantities for flux calculation
struct FluxDependencies {
    c_max: Real,
    cons_left: Conservative,
    cons_right: Conservative,
    flux_left: Flux,
    flux_right: Flux,
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper functions
// ─────────────────────────────────────────────────────────────────────────────

fn interface_sound_speed(prim: &Primitive, gamma: Real) -> Matrix<Real> {
    prim.pressure
        .zip_map(&prim.density, |p, rho| (gamma * p / rho).sqrt())
}

/// Compute LLF numerical flux for a single component:
/// F = 0.5 * (F_L + F_R) - 0.5 * α * (U_R - U_L)
fn llf_component(
    flux_left: &Matrix<Real>,
    flux_right: &Matrix<Real>,
    cons_left: &Matrix<Real>,
    cons_right: &Matrix<Real>,
    max_propagation: Real,
) -> Matrix<Real> {
    flux_left.zip_map4(flux_right, cons_left, cons_right, |fl, fr, ul, ur| {
        0.5 * ((fl + fr) - max_propagation * (ur - ul))
    })
}

fn precompute_flux(
    left: &Primitive,
    right: &Primitive,
    hydro_type: &HydroType,
) -> FluxDependencies {
    let gamma = match hydro_type {
        HydroType::Isothermal { .. } => 1.0,
        HydroType::Adiabatic { gamma } => *gamma,
    };
    let c_left = interface_sound_speed(left, gamma);
    let c_right = interface_sound_speed(right, gamma);
    let c_max = c_left.max().max(c_right.max());

    let cons_left = left.to_conservative(hydro_type);
    let cons_right = right.to_conservative(hydro_type);

    let flux_left = Flux::from_variables(left, &cons_left);
    let flux_right = Flux::from_variables(right, &cons_right);

    FluxDependencies {
        c_max,
        cons_left,
        cons_right,
        flux_left,
        flux_right,
    }
}

pub fn llf_flux(left: &Primitive, right: &Primitive, hydro_type: &HydroType) -> Flux {
    let deps = precompute_flux(left, right, hydro_type);
    let c_max = deps.c_max;
    let cons_left = deps.cons_left;
    let cons_right = deps.cons_right;
    let flux_left = deps.flux_left;
    let flux_right = deps.flux_right;

    let max_propagation = left
        .velocity_perp
        .abs()
        .max()
        .max(right.velocity_perp.abs().max())
        + c_max;

    let density_flux = llf_component(
        &flux_left.density_flux,
        &flux_right.density_flux,
        &cons_left.density,
        &cons_right.density,
        max_propagation,
    );
    let momentum_perp_flux = llf_component(
        &flux_left.momentum_perp_flux,
        &flux_right.momentum_perp_flux,
        &cons_left.momentum_perp,
        &cons_right.momentum_perp,
        max_propagation,
    );
    let momentum_para_flux = llf_component(
        &flux_left.momentum_para_flux,
        &flux_right.momentum_para_flux,
        &cons_left.momentum_para,
        &cons_right.momentum_para,
        max_propagation,
    );
    let energy_flux = match hydro_type {
        HydroType::Isothermal { .. } => EnergyType::Isothermal,
        HydroType::Adiabatic { .. } => EnergyType::Adiabatic(llf_component(
            flux_left.energy_flux.as_adabiatic().unwrap(),
            flux_right.energy_flux.as_adabiatic().unwrap(),
            cons_left.energy.as_adabiatic().unwrap(),
            cons_right.energy.as_adabiatic().unwrap(),
            max_propagation,
        )),
    };

    Flux {
        density_flux,
        momentum_perp_flux,
        momentum_para_flux,
        energy_flux,
    }
}

pub fn moncen_limiter(func: &Matrix<Real>) -> Deriv2D {
    let nrows = func.nrows();
    let ncols = func.ncols();

    // Compute x-direction slopes (along rows)
    let mut slope_x = Matrix::zeros(nrows, ncols);
    for i in 0..nrows {
        for j in 1..ncols - 1 {
            let backward = func[(i, j)] - func[(i, j - 1)];
            let forward = func[(i, j + 1)] - func[(i, j)];
            let centered = 0.5 * (func[(i, j + 1)] - func[(i, j - 1)]);

            // MonCen limiter: minmod of centered and 2*backward, 2*forward
            slope_x[(i, j)] = if backward * forward > 0.0 {
                let sign = if centered > 0.0 { 1.0 } else { -1.0 };
                sign * (centered.abs())
                    .min((2.0 * backward).abs())
                    .min((2.0 * forward).abs())
            } else {
                0.0
            };
        }
    }

    // Compute y-direction slopes (along columns)
    let mut slope_y = Matrix::zeros(nrows, ncols);
    for i in 1..nrows - 1 {
        for j in 0..ncols {
            let backward = func[(i, j)] - func[(i - 1, j)];
            let forward = func[(i + 1, j)] - func[(i, j)];
            let centered = 0.5 * (func[(i + 1, j)] - func[(i - 1, j)]);

            // MonCen limiter: minmod of centered and 2*backward, 2*forward
            slope_y[(i, j)] = if backward * forward > 0.0 {
                let sign = if centered > 0.0 { 1.0 } else { -1.0 };
                sign * (centered.abs())
                    .min((2.0 * backward).abs())
                    .min((2.0 * forward).abs())
            } else {
                0.0
            };
        }
    }

    Deriv2D {
        dx: slope_x,
        dy: slope_y,
    }
}

/// Compute time derivatives of primitive variables from Euler equations.
/// dq/dt = -v · ∇q - ...
fn compute_time_derivatives(
    density: &Matrix<Real>,
    velocity_x: &Matrix<Real>,
    velocity_y: &Matrix<Real>,
    pressure: &Matrix<Real>,
    slopes: &PrimitiveSlopes,
    gamma: Real,
    ids: Real,
) -> TimeDerivatives {
    // div(v) = ∂vx/∂x + ∂vy/∂y
    let div = &(&slopes.velocity_x.dx + &slopes.velocity_y.dy) * ids;

    // dρ/dt = -v·∇ρ - ρ div(v)
    let density_t = density.zip_map6(
        &slopes.density.dx,
        &slopes.density.dy,
        velocity_x,
        velocity_y,
        &div,
        |rho, drho_dx, drho_dy, vx, vy, div| -vx * drho_dx * ids - vy * drho_dy * ids - rho * div,
    );

    // dp/dt = -v·∇p - γp div(v)
    let pressure_t = pressure.zip_map6(
        &slopes.pressure.dx,
        &slopes.pressure.dy,
        velocity_x,
        velocity_y,
        &div,
        |p, dp_dx, dp_dy, vx, vy, div| -vx * dp_dx * ids - vy * dp_dy * ids - gamma * p * div,
    );

    // dvx/dt = -v·∇vx - (1/ρ) ∂p/∂x
    let velocity_x_t = velocity_x.zip_map6(
        &slopes.velocity_x.dx,
        velocity_y,
        &slopes.velocity_x.dy,
        &slopes.pressure.dx,
        density,
        |vx, dvx_dx, vy, dvx_dy, dp_dx, rho| {
            -vx * dvx_dx * ids - vy * dvx_dy * ids - dp_dx * ids / rho
        },
    );

    // dvy/dt = -v·∇vy - (1/ρ) ∂p/∂y
    let velocity_y_t = velocity_y.zip_map6(
        &slopes.velocity_y.dy,
        velocity_x,
        &slopes.velocity_y.dx,
        &slopes.pressure.dy,
        density,
        |vy, dvy_dy, vx, dvy_dx, dp_dy, rho| {
            -vy * dvy_dy * ids - vx * dvy_dx * ids - dp_dy * ids / rho
        },
    );

    TimeDerivatives {
        density: density_t,
        velocity_x: velocity_x_t,
        velocity_y: velocity_y_t,
        pressure: pressure_t,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Public API
// ─────────────────────────────────────────────────────────────────────────────

pub fn muscl(
    exp: &mut HydroExperiment,
    dt: Real,
    slope_limiter: fn(&Matrix<Real>) -> Deriv2D,
    riemann_solver: fn(&Primitive, &Primitive, &HydroType) -> Flux,
) {
    let ds = exp.ds;
    let dtds = dt / ds;
    let gamma = exp.gamma();
    let ids = 1.0 / ds;

    // 1. Extract primitive variables
    let density = exp.density.clone();
    let (velocity_x, velocity_y) = exp.velocity();
    let pressure = exp.pressure();

    // 2. Compute limited slopes for all primitive variables
    let slopes = PrimitiveSlopes {
        density: slope_limiter(&density),
        velocity_x: slope_limiter(&velocity_x),
        velocity_y: slope_limiter(&velocity_y),
        pressure: slope_limiter(&pressure),
    };

    // 3. Compute time derivatives from Euler equations
    let time_derivs = compute_time_derivatives(
        &density,
        &velocity_x,
        &velocity_y,
        &pressure,
        &slopes,
        gamma,
        ids,
    );

    let nrows = density.nrows();
    let ncols = density.ncols();

    // 4. Initialize delta conservative variables
    let mut delta_density = Matrix::zeros(nrows, ncols);
    let mut delta_momentum_x = Matrix::zeros(nrows, ncols);
    let mut delta_momentum_y = Matrix::zeros(nrows, ncols);
    let mut delta_energy = Matrix::zeros(nrows, ncols);

    // 5. Loop over dimensions and compute flux contributions
    for dim in 0..2 {
        // Select perpendicular and parallel components based on dimension
        let (velocity_perp, velocity_para, d_velocity_perp, d_velocity_para) = if dim == 0 {
            (
                &velocity_x,
                &velocity_y,
                &slopes.velocity_x,
                &slopes.velocity_y,
            )
        } else {
            (
                &velocity_y,
                &velocity_x,
                &slopes.velocity_y,
                &slopes.velocity_x,
            )
        };

        let (velocity_perp_t, velocity_para_t) = if dim == 0 {
            (&time_derivs.velocity_x, &time_derivs.velocity_y)
        } else {
            (&time_derivs.velocity_y, &time_derivs.velocity_x)
        };

        let (d_density_perp, d_pressure_perp, d_velocity_perp_perp, d_velocity_para_perp) =
            if dim == 0 {
                (
                    &slopes.density.dx,
                    &slopes.pressure.dx,
                    &d_velocity_perp.dx,
                    &d_velocity_para.dx,
                )
            } else {
                (
                    &slopes.density.dy,
                    &slopes.pressure.dy,
                    &d_velocity_perp.dy,
                    &d_velocity_para.dy,
                )
            };

        // Compute left and right interface states
        let range = if dim == 0 { 1..ncols } else { 1..nrows };

        for idx in range {
            // Build interface primitives based on dimension
            let interface_len = if dim == 0 { nrows } else { ncols };
            let mut prim_left = Primitive::new(interface_len, 1);
            let mut prim_right = Primitive::new(interface_len, 1);

            for k in 0..interface_len {
                let (i_l, j_l) = if dim == 0 { (k, idx - 1) } else { (idx - 1, k) };
                let (i_r, j_r) = if dim == 0 { (k, idx) } else { (idx, k) };

                let dt_half = 0.5 * dt;

                // Trace to left side of interface (right state of left cell)
                prim_left.density[(k, 0)] = density[(i_l, j_l)]
                    + dt_half * time_derivs.density[(i_l, j_l)]
                    + 0.5 * d_density_perp[(i_l, j_l)];
                prim_left.velocity_perp[(k, 0)] = velocity_perp[(i_l, j_l)]
                    + dt_half * velocity_perp_t[(i_l, j_l)]
                    + 0.5 * d_velocity_perp_perp[(i_l, j_l)];
                prim_left.velocity_para[(k, 0)] = velocity_para[(i_l, j_l)]
                    + dt_half * velocity_para_t[(i_l, j_l)]
                    + 0.5 * d_velocity_para_perp[(i_l, j_l)];
                prim_left.pressure[(k, 0)] = pressure[(i_l, j_l)]
                    + dt_half * time_derivs.pressure[(i_l, j_l)]
                    + 0.5 * d_pressure_perp[(i_l, j_l)];

                // Trace to right side of interface (left state of right cell)
                prim_right.density[(k, 0)] = density[(i_r, j_r)]
                    + dt_half * time_derivs.density[(i_r, j_r)]
                    - 0.5 * d_density_perp[(i_r, j_r)];
                prim_right.velocity_perp[(k, 0)] = velocity_perp[(i_r, j_r)]
                    + dt_half * velocity_perp_t[(i_r, j_r)]
                    - 0.5 * d_velocity_perp_perp[(i_r, j_r)];
                prim_right.velocity_para[(k, 0)] = velocity_para[(i_r, j_r)]
                    + dt_half * velocity_para_t[(i_r, j_r)]
                    - 0.5 * d_velocity_para_perp[(i_r, j_r)];
                prim_right.pressure[(k, 0)] = pressure[(i_r, j_r)]
                    + dt_half * time_derivs.pressure[(i_r, j_r)]
                    - 0.5 * d_pressure_perp[(i_r, j_r)];
            }

            // Solve Riemann problem
            let flux = riemann_solver(&prim_left, &prim_right, &exp.hydro_type);

            // Update conservative variables (flux difference)
            for k in 0..interface_len {
                let (i_l, j_l) = if dim == 0 { (k, idx - 1) } else { (idx - 1, k) };
                let (i_r, j_r) = if dim == 0 { (k, idx) } else { (idx, k) };

                // Left cell loses flux, right cell gains flux
                delta_density[(i_l, j_l)] -= dtds * flux.density_flux[(k, 0)];
                delta_density[(i_r, j_r)] += dtds * flux.density_flux[(k, 0)];

                if dim == 0 {
                    // x-direction: perp = x, para = y
                    delta_momentum_x[(i_l, j_l)] -= dtds * flux.momentum_perp_flux[(k, 0)];
                    delta_momentum_x[(i_r, j_r)] += dtds * flux.momentum_perp_flux[(k, 0)];
                    delta_momentum_y[(i_l, j_l)] -= dtds * flux.momentum_para_flux[(k, 0)];
                    delta_momentum_y[(i_r, j_r)] += dtds * flux.momentum_para_flux[(k, 0)];
                } else {
                    // y-direction: perp = y, para = x
                    delta_momentum_y[(i_l, j_l)] -= dtds * flux.momentum_perp_flux[(k, 0)];
                    delta_momentum_y[(i_r, j_r)] += dtds * flux.momentum_perp_flux[(k, 0)];
                    delta_momentum_x[(i_l, j_l)] -= dtds * flux.momentum_para_flux[(k, 0)];
                    delta_momentum_x[(i_r, j_r)] += dtds * flux.momentum_para_flux[(k, 0)];
                }

                if let EnergyType::Adiabatic(ref energy_flux) = flux.energy_flux {
                    delta_energy[(i_l, j_l)] -= dtds * energy_flux[(k, 0)];
                    delta_energy[(i_r, j_r)] += dtds * energy_flux[(k, 0)];
                }
            }
        }
    }

    // Apply the update
    exp.density = &exp.density + &delta_density;
    exp.momentum_x = &exp.momentum_x + &delta_momentum_x;
    exp.momentum_y = &exp.momentum_y + &delta_momentum_y;
    if let HydroType::Adiabatic { .. } = exp.hydro_type {
        exp.total_energy = &exp.total_energy + &delta_energy;
    }
    exp.t += dt;
    exp.iters += 1;
}
