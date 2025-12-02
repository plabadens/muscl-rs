use crate::hydro::{Conservative, EnergyType, Flux, HydroExperiment, HydroType, Primitive, Real};
use crate::matrix::Matrix;

use itertools::izip;

pub struct Deriv2D {
    dx: Matrix<Real>,
    dy: Matrix<Real>,
}

struct FluxDependencies {
    c_max: Real,
    cons_left: Conservative,
    cons_right: Conservative,
    flux_left: Flux,
    flux_right: Flux,
}

fn interface_sound_speed(prim: &Primitive, gamma: Real) -> Matrix<Real> {
    Matrix::from_iter(
        prim.density.nrows(),
        prim.density.ncols(),
        izip!(prim.pressure.iter(), prim.density.iter()).map(|(p, rho)| (gamma * *p / *rho).sqrt()),
    )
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

    let density_flux = Matrix::from_iter(
        left.density.nrows(),
        left.density.ncols(),
        izip!(
            flux_left.density_flux.iter(),
            flux_right.density_flux.iter(),
            cons_left.density.iter(),
            cons_right.density.iter(),
        )
        .map(|(fl, fr, ul, ur)| 0.5 * ((fl + fr) - max_propagation * (ur - ul))),
    );
    let momentum_perp_flux = Matrix::from_iter(
        left.density.nrows(),
        left.density.ncols(),
        izip!(
            flux_left.momentum_perp_flux.iter(),
            flux_right.momentum_perp_flux.iter(),
            cons_left.momentum_perp.iter(),
            cons_right.momentum_perp.iter(),
        )
        .map(|(fl, fr, ul, ur)| 0.5 * ((fl + fr) - max_propagation * (ur - ul))),
    );
    let momentum_para_flux = Matrix::from_iter(
        left.density.nrows(),
        left.density.ncols(),
        izip!(
            flux_left.momentum_para_flux.iter(),
            flux_right.momentum_para_flux.iter(),
            cons_left.momentum_para.iter(),
            cons_right.momentum_para.iter(),
        )
        .map(|(fl, fr, ul, ur)| 0.5 * ((fl + fr) - max_propagation * (ur - ul))),
    );
    let energy_flux = match hydro_type {
        HydroType::Isothermal { .. } => EnergyType::Isothermal,
        HydroType::Adiabatic { .. } => EnergyType::Adiabatic(Matrix::from_iter(
            left.density.nrows(),
            left.density.ncols(),
            izip!(
                flux_left.energy_flux.as_adabiatic().unwrap().iter(),
                flux_right.energy_flux.as_adabiatic().unwrap().iter(),
                cons_left.energy.as_adabiatic().unwrap().iter(),
                cons_right.energy.as_adabiatic().unwrap().iter()
            )
            .map(|(fl, fr, ul, ur)| 0.5 * ((fl + fr) - max_propagation * (ur - ul))),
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

pub fn muscl(
    exp: &mut HydroExperiment,
    dt: Real,
    slope_limiter: fn(&Matrix<Real>) -> Deriv2D,
    riemann_solver: fn(&Primitive, &Primitive, &HydroType) -> Flux,
) {
    let ds = exp.ds;
    let dtds = dt / ds;
    let gamma = exp.gamma();

    // 1. Compute primitive variables
    let density = exp.density.clone();
    let (velocity_x, velocity_y) = exp.velocity();
    let pressure = exp.pressure();

    // 2. Compute slopes using the slope limiter (these are already in units of 1/ds)
    let d_density = slope_limiter(&density);
    let d_velocity_x = slope_limiter(&velocity_x);
    let d_velocity_y = slope_limiter(&velocity_y);
    let d_pressure = slope_limiter(&pressure);

    // Convert slopes to derivatives (divide by ds)
    let ids = 1.0 / ds;

    // 3. Trace forward to the interfaces using characteristic tracing
    // Time derivatives from Euler equations: dq/dt = -v · grad(q) - ...
    let div = &(&d_velocity_x.dx + &d_velocity_y.dy) * ids; // div(v)
    let density_t = Matrix::from_iter(
        density.nrows(),
        density.ncols(),
        izip!(
            density.iter(),
            d_density.dx.iter(),
            d_density.dy.iter(),
            velocity_x.iter(),
            velocity_y.iter(),
            div.iter(),
        )
        .map(|(rho, drho_dx, drho_dy, vx, vy, div)| {
            -vx * drho_dx * ids - vy * drho_dy * ids - rho * div
        }),
    );
    let pressure_t = Matrix::from_iter(
        pressure.nrows(),
        pressure.ncols(),
        izip!(
            pressure.iter(),
            d_pressure.dx.iter(),
            d_pressure.dy.iter(),
            velocity_x.iter(),
            velocity_y.iter(),
            div.iter(),
        )
        .map(|(p, dp_dx, dp_dy, vx, vy, div)| {
            -vx * dp_dx * ids - vy * dp_dy * ids - gamma * p * div
        }),
    );
    let velocity_x_t = Matrix::from_iter(
        velocity_x.nrows(),
        velocity_x.ncols(),
        izip!(
            velocity_x.iter(),
            d_velocity_x.dx.iter(),
            velocity_y.iter(),
            d_velocity_x.dy.iter(),
            d_pressure.dx.iter(),
            density.iter()
        )
        .map(|(vx, dvx_dx, vy, dvx_dy, dp_dx, rho)| {
            -vx * dvx_dx * ids - vy * dvx_dy * ids - dp_dx * ids / rho
        }),
    );
    let velocity_y_t = Matrix::from_iter(
        velocity_y.nrows(),
        velocity_y.ncols(),
        izip!(
            velocity_y.iter(),
            d_velocity_y.dx.iter(),
            velocity_x.iter(),
            d_velocity_y.dy.iter(),
            d_pressure.dy.iter(),
            density.iter()
        )
        .map(|(vy, dvy_dy, vx, dvy_dx, dp_dy, rho)| {
            -vy * dvy_dy * ids - vx * dvy_dx * ids - dp_dy * ids / rho
        }),
    );

    let nrows = density.nrows();
    let ncols = density.ncols();

    // Initialize delta conservative variables
    let mut delta_density = Matrix::zeros(nrows, ncols);
    let mut delta_momentum_x = Matrix::zeros(nrows, ncols);
    let mut delta_momentum_y = Matrix::zeros(nrows, ncols);
    let mut delta_energy = Matrix::zeros(nrows, ncols);

    for dim in 0..2 {
        // Select perpendicular and parallel components based on dimension
        let (velocity_perp, velocity_para, d_velocity_perp, d_velocity_para) = if dim == 0 {
            (&velocity_x, &velocity_y, &d_velocity_x, &d_velocity_y)
        } else {
            (&velocity_y, &velocity_x, &d_velocity_y, &d_velocity_x)
        };

        let (velocity_perp_t, velocity_para_t) = if dim == 0 {
            (&velocity_x_t, &velocity_y_t)
        } else {
            (&velocity_y_t, &velocity_x_t)
        };

        let (d_density_perp, d_pressure_perp, d_velocity_perp_perp, d_velocity_para_perp) =
            if dim == 0 {
                (
                    &d_density.dx,
                    &d_pressure.dx,
                    &d_velocity_perp.dx,
                    &d_velocity_para.dx,
                )
            } else {
                (
                    &d_density.dy,
                    &d_pressure.dy,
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
                    + dt_half * density_t[(i_l, j_l)]
                    + 0.5 * d_density_perp[(i_l, j_l)];
                prim_left.velocity_perp[(k, 0)] = velocity_perp[(i_l, j_l)]
                    + dt_half * velocity_perp_t[(i_l, j_l)]
                    + 0.5 * d_velocity_perp_perp[(i_l, j_l)];
                prim_left.velocity_para[(k, 0)] = velocity_para[(i_l, j_l)]
                    + dt_half * velocity_para_t[(i_l, j_l)]
                    + 0.5 * d_velocity_para_perp[(i_l, j_l)];
                prim_left.pressure[(k, 0)] = pressure[(i_l, j_l)]
                    + dt_half * pressure_t[(i_l, j_l)]
                    + 0.5 * d_pressure_perp[(i_l, j_l)];

                // Trace to right side of interface (left state of right cell)
                prim_right.density[(k, 0)] = density[(i_r, j_r)] + dt_half * density_t[(i_r, j_r)]
                    - 0.5 * d_density_perp[(i_r, j_r)];
                prim_right.velocity_perp[(k, 0)] = velocity_perp[(i_r, j_r)]
                    + dt_half * velocity_perp_t[(i_r, j_r)]
                    - 0.5 * d_velocity_perp_perp[(i_r, j_r)];
                prim_right.velocity_para[(k, 0)] = velocity_para[(i_r, j_r)]
                    + dt_half * velocity_para_t[(i_r, j_r)]
                    - 0.5 * d_velocity_para_perp[(i_r, j_r)];
                prim_right.pressure[(k, 0)] = pressure[(i_r, j_r)]
                    + dt_half * pressure_t[(i_r, j_r)]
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
