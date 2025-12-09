use crate::systems::HyperbolicSystem;

pub mod systems;

/// The scalar type used for computations.
pub type Scalar = f64;
/// A state vector of size N.
/// This represents the conserved variables in a given cell of the system.
pub type State<const N: usize> = [Scalar; N];

/// The specification of a uniform 1D grid.
#[derive(Debug, Clone)]
pub struct UniformGrid1D {
    pub nx: usize,
    pub dx: Scalar,
}

impl UniformGrid1D {
    pub fn new(x_min: Scalar, x_max: Scalar, nx: usize) -> Self {
        assert_ne!(nx, 0, "Number of grid cells must be positive");
        assert!(x_max > x_min, "x_max must be greater than x_min");
        let dx = (x_max - x_min) / (nx as Scalar);
        Self { nx, dx }
    }
}

/// A field of states defined on a grid, with ghost cells.
#[derive(Debug, Clone)]
pub struct Field<const N: usize> {
    /// Number of ghost cells on each side.
    pub ng: usize,
    pub data: Vec<State<N>>,
}

impl<const N: usize> Field<N> {
    /// Create a new field with given number of cells and ghost cells.
    pub fn new(num_cells: usize, ng: usize) -> Self {
        assert_ne!(num_cells, 0, "Number of cells must be positive");
        let total_cells = num_cells + 2 * ng;
        let data = vec![[0.0; N]; total_cells];
        Self { ng, data }
    }

    /// Get the interior range (excluding ghost cells).
    #[inline]
    pub fn interior_range(&self, nx: usize) -> std::ops::Range<usize> {
        self.ng..(self.ng + nx)
    }
}

/// Trait for boundary conditions.
pub trait Boundary<const N: usize> {
    fn apply(&self, u: &mut Field<N>, grid: &UniformGrid1D);
}

/// Periodic boundary condition implementation.
pub struct PeriodicBC;

impl<const N: usize> Boundary<N> for PeriodicBC {
    #[inline]
    fn apply(&self, u: &mut Field<N>, grid: &UniformGrid1D) {
        let nx = grid.nx;
        let ng = u.ng;

        // Left: [0..ng] = [nx..nx+ng]
        for i in 0..ng {
            u.data[i] = u.data[nx + i];
        }

        // Right: [nx+ng..nx+2ng] = [ng..2ng]
        for i in 0..ng {
            u.data[ng + nx + i] = u.data[ng + i];
        }
    }
}

#[derive(Debug)]
pub enum SolverError {
    InvalidCFL,
}

pub struct Godunov1D<const N: usize, B: Boundary<N>, S: HyperbolicSystem<N>> {
    pub sys: S,
    pub grid: UniformGrid1D,
    pub boundary: B,
    pub field: Field<N>,
    fluxes: Vec<State<N>>,
}

impl<const N: usize, B, S> Godunov1D<N, B, S>
where
    B: Boundary<N>,
    S: HyperbolicSystem<N>,
{
    pub fn new(sys: S, grid: UniformGrid1D, boundary: B, ng: usize) -> Self {
        let field = Field::new(grid.nx, ng);
        let fluxes = vec![[0.0; N]; grid.nx + 1];
        Self {
            sys,
            grid,
            boundary,
            field,
            fluxes,
        }
    }

    /// Advance the solution by one time step of size dt.
    pub fn step(&mut self, dt: Scalar) {
        let nx = self.grid.nx;
        let ng = self.field.ng;
        let dx = self.grid.dx;

        // 1. Apply boundary conditions (fill ghost cells)
        self.boundary.apply(&mut self.field, &self.grid);

        // 2. Compute fluxes at interfaces
        let u = &mut self.field.data;
        let f = &mut self.fluxes;
        for (i, flux) in f.iter_mut().enumerate() {
            let il = i + ng - 1;
            let ir = i + ng;
            let ul = &u[il];
            let ur = &u[ir];
            *flux = self.sys.riemann_flux(ul, ur);
        }

        // 3. Update states in interior cells (i in 0..nx)
        for i in 0..nx {
            let idx = i + ng;
            let mut new_u = u[idx];
            for k in 0..N {
                let flux_diff = f[i + 1][k] - f[i][k];
                new_u[k] -= (dt / dx) * flux_diff;
            }
            u[idx] = new_u;
        }
    }

    /// Compute the maximum allowable time step based on the CFL condition.
    pub fn cfl_dt(&self, cfl: Scalar) -> Result<Scalar, SolverError> {
        debug_assert!(cfl > 0.0 && cfl <= 1.0, "CFL number must be in (0, 1]");
        let mut max_speed = 0.0;
        let nx = self.grid.nx;
        let ng = self.field.ng;

        for i in ng..(ng + nx) {
            let speed = self.sys.max_wave_speed(&self.field.data[i]);
            if speed > max_speed {
                max_speed = speed;
            }
        }
        if max_speed > 0.0 {
            Ok(cfl * self.grid.dx / max_speed)
        } else {
            Err(SolverError::InvalidCFL)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Helper: simple linear advection system (A = [c], λ = [c])
    struct AdvectionSystem {
        c: Scalar,
    }

    impl HyperbolicSystem<1> for AdvectionSystem {
        fn riemann_flux(&self, left: &State<1>, right: &State<1>) -> State<1> {
            if self.c > 0.0 {
                [self.c * left[0]]
            } else {
                [self.c * right[0]]
            }
        }

        fn max_wave_speed(&self, _state: &State<1>) -> Scalar {
            self.c.abs()
        }
    }

    #[test]
    fn test_uniform_grid_creation() {
        let grid = UniformGrid1D::new(0.0, 1.0, 10);
        assert_eq!(grid.nx, 10);
        assert!((grid.dx - 0.1).abs() < 1e-14);
    }

    #[test]
    #[should_panic(expected = "Number of grid cells must be positive")]
    fn test_grid_zero_cells() {
        UniformGrid1D::new(0.0, 1.0, 0);
    }

    #[test]
    #[should_panic(expected = "x_max must be greater than x_min")]
    fn test_grid_invalid_bounds() {
        UniformGrid1D::new(1.0, 0.0, 10);
    }

    #[test]
    fn test_field_creation() {
        let field: Field<2> = Field::new(100, 2);
        assert_eq!(field.ng, 2);
        assert_eq!(field.data.len(), 104);
    }

    #[test]
    fn test_field_interior_range() {
        let field: Field<1> = Field::new(50, 3);
        let range = field.interior_range(50);
        assert_eq!(range.start, 3);
        assert_eq!(range.end, 53);
    }

    #[test]
    fn test_periodic_bc() {
        let grid = UniformGrid1D::new(0.0, 1.0, 4);
        let mut field: Field<1> = Field::new(4, 1);
        field.data = vec![[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]];

        let bc = PeriodicBC;
        bc.apply(&mut field, &grid);

        assert_eq!(field.data[0], [5.0]); // left ghost
        assert_eq!(field.data[5], [2.0]); // right ghost
    }

    #[test]
    fn test_godunov_step_advection() {
        let sys = AdvectionSystem { c: 1.0 };
        let grid = UniformGrid1D::new(0.0, 1.0, 10);
        let bc = PeriodicBC;
        let mut solver = Godunov1D::new(sys, grid, bc, 1);

        // Initialize field with pulse
        solver.field.data[6] = [1.0];

        let dt = 0.01;
        solver.step(dt);

        // Pulse should advect to the right
        assert!(solver.field.data[7][0] > 0.0);
    }

    #[test]
    fn test_cfl_dt() {
        let sys = AdvectionSystem { c: 2.0 };
        let grid = UniformGrid1D::new(0.0, 1.0, 10);
        let bc = PeriodicBC;
        let solver = Godunov1D::new(sys, grid, bc, 1);

        let dt = solver.cfl_dt(0.5).unwrap();
        assert!(dt > 0.0);
        assert!((dt - 0.025).abs() < 1e-14); // 0.5 * 0.1 / 2.0
    }

    #[test]
    fn test_cfl_dt_zero_speed() {
        let sys = AdvectionSystem { c: 0.0 };
        let grid = UniformGrid1D::new(0.0, 1.0, 10);
        let bc = PeriodicBC;
        let mut solver = Godunov1D::new(sys, grid, bc, 1);
        solver.field.data[5] = [1.0];

        assert!(solver.cfl_dt(0.5).is_err());
    }
}
