use muscl_rs::hydro::{HydroExperiment, HydroType, Real};
use muscl_rs::muscl::{llf_flux, moncen_limiter, muscl};
use std::time::Instant;

/// Initialize a Sedov blast wave problem
fn init_blast(exp: &mut HydroExperiment, radius: Real, pressure_ratio: Real) {
    let (x, y) = exp.coordinates();
    let x = x.clone();
    let y = y.clone();
    let gamma = exp.gamma();

    // Ambient conditions
    let rho_ambient = 1.0;
    let p_ambient = 1.0;

    // High pressure region
    let p_blast = p_ambient * pressure_ratio;

    for (i, &xi) in x.iter().enumerate() {
        for (j, &yj) in y.iter().enumerate() {
            let r = (xi * xi + yj * yj).sqrt();

            let (rho, p) = if r < radius {
                (rho_ambient, p_blast)
            } else {
                (rho_ambient, p_ambient)
            };

            exp.density[(i, j)] = rho;
            exp.momentum_x[(i, j)] = 0.0;
            exp.momentum_y[(i, j)] = 0.0;

            // Total energy = internal energy + kinetic energy
            // For zero velocity: E = p / (gamma - 1)
            exp.total_energy[(i, j)] = p / (gamma - 1.0);
        }
    }
}

fn main() {
    // Problem parameters - configurable via environment
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let lbox = 1.0;
    let gamma = 1.4;
    let cfl = 0.4;
    let t_end = 0.1;

    // Blast parameters
    let blast_radius = 0.05;
    let pressure_ratio = 100.0;

    println!("=== Blast Wave Benchmark ===");
    println!("Grid size: {}x{}", n, n);
    println!("Domain size: {}", lbox);
    println!("Gamma: {}", gamma);
    println!("CFL number: {}", cfl);
    println!("End time: {}", t_end);
    println!("Blast radius: {}", blast_radius);
    println!("Pressure ratio: {}", pressure_ratio);
    println!();

    // Create experiment
    let mut exp = HydroExperiment::new(n, lbox, HydroType::Adiabatic { gamma });

    // Initialize blast wave
    init_blast(&mut exp, blast_radius, pressure_ratio);

    // Time stepping
    let mut t = 0.0;
    let mut step = 0;
    let mut total_muscl_time = 0.0;

    let start_time = Instant::now();

    while t < t_end {
        let dt = exp.courant_condition(cfl);
        let dt = dt.min(t_end - t); // Don't overshoot

        let muscl_start = Instant::now();
        muscl(&mut exp, dt, moncen_limiter, llf_flux);
        total_muscl_time += muscl_start.elapsed().as_secs_f64();

        t += dt;
        step += 1;

        if step % 10 == 0 {
            println!("Step {:4}: t = {:.6}, dt = {:.2e}", step, t, dt);
        }
    }

    let total_time = start_time.elapsed().as_secs_f64();

    println!();
    println!("=== Benchmark Results ===");
    println!("Total steps: {}", step);
    println!("Total time: {:.3} s", total_time);
    println!(
        "MUSCL time: {:.3} s ({:.1}%)",
        total_muscl_time,
        100.0 * total_muscl_time / total_time
    );
    println!("Time per step: {:.3} ms", 1000.0 * total_time / step as f64);
    println!(
        "Cell updates per second: {:.2e}",
        (n * n * step) as f64 / total_time
    );
}
