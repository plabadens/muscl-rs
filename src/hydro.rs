use crate::matrix::Matrix;

pub type Real = f32;

/// Square of a real number
#[inline]
fn sqr(x: Real) -> Real {
    x * x
}

/// A hydrodynamic system type
/// If the system is isothermal, `cs` is the sound speed.
/// If the system is adiabatic, `gamma` is the adiabatic index.
pub enum HydroType {
    Isothermal { cs: Real },
    Adiabatic { gamma: Real },
}

/// An energy type for hydrodynamic systems
/// If the system is isothermal, no energy matrix is stored.
/// If the system is adiabatic, the energy matrix is stored.
pub enum EnergyType {
    Isothermal,
    Adiabatic(Matrix<Real>),
}

impl EnergyType {
    pub fn as_adabiatic(&self) -> Option<&Matrix<Real>> {
        match self {
            EnergyType::Isothermal => None,
            EnergyType::Adiabatic(energy) => Some(energy),
        }
    }
}

/// A 2D array of conservative variables
pub struct Conservative {
    /// Density array (nx × ny)
    pub density: Matrix<Real>,
    /// Perpendicular momentum density array (nx × ny)
    pub momentum_perp: Matrix<Real>,
    /// Parallel momentum density array (nx × ny)
    pub momentum_para: Matrix<Real>,
    /// Energy density array (nx × ny), None for isothermal
    pub energy: EnergyType,
}

/// A 2D array of primitive variables
pub struct Primitive {
    /// Density array (nx × ny)
    pub density: Matrix<Real>,
    /// Perpendicular velocity array (nx × ny)
    pub velocity_perp: Matrix<Real>,
    /// Parallel velocity array (nx × ny)
    pub velocity_para: Matrix<Real>,
    /// Pressure array (nx × ny)
    pub pressure: Matrix<Real>,
}

impl Primitive {
    /// Create a new Primitive struct with given dimensions
    pub fn new(nx: usize, ny: usize) -> Self {
        Self {
            density: Matrix::zeros(nx, ny),
            velocity_perp: Matrix::zeros(nx, ny),
            velocity_para: Matrix::zeros(nx, ny),
            pressure: Matrix::zeros(nx, ny),
        }
    }

    pub fn to_conservative(&self, hydro_type: &HydroType) -> Conservative {
        let energy = match hydro_type {
            HydroType::Isothermal { .. } => EnergyType::Isothermal,
            HydroType::Adiabatic { gamma } => {
                let energy = self.density.zip_map4(
                    &self.velocity_perp,
                    &self.velocity_para,
                    &self.pressure,
                    |rho, vperp, vpara, p| {
                        p / (gamma - 1.0) + 0.5 * rho * (sqr(*vperp) + sqr(*vpara))
                    },
                );

                EnergyType::Adiabatic(energy)
            }
        };

        Conservative {
            density: self.density.clone(),
            momentum_perp: &self.density * &self.velocity_perp,
            momentum_para: &self.density * &self.velocity_para,
            energy,
        }
    }
}

/// A 2D array of fluxes for one direction
pub struct Flux {
    /// Density flux array (nx × ny)
    pub density_flux: Matrix<Real>,
    /// Perpendicular momentum flux array (nx × ny)
    pub momentum_perp_flux: Matrix<Real>,
    /// Parallel momentum flux array (nx × ny)
    pub momentum_para_flux: Matrix<Real>,
    /// Energy flux array (nx × ny), None for isothermal
    pub energy_flux: EnergyType,
}

impl Flux {
    pub fn from_variables(prim: &Primitive, cons: &Conservative) -> Self {
        let momentum_perp_flux = cons.momentum_perp.zip_map3(
            &prim.velocity_perp,
            &prim.pressure,
            |m_perp, v_perp, p| m_perp * v_perp + p,
        );

        let total_energy_flux = match cons.energy {
            EnergyType::Isothermal => EnergyType::Isothermal,
            EnergyType::Adiabatic(ref energy) => {
                let energy_flux =
                    energy.zip_map3(&prim.velocity_perp, &prim.pressure, |e, v_perp, p| {
                        (e + p) * v_perp
                    });
                EnergyType::Adiabatic(energy_flux)
            }
        };

        Self {
            density_flux: cons.momentum_perp.clone(),
            momentum_perp_flux,
            momentum_para_flux: &cons.momentum_para * &prim.velocity_perp,
            energy_flux: total_energy_flux,
        }
    }
}

pub struct HydroExperiment {
    pub ds: Real,
    pub t: Real,
    x: Vec<Real>,
    y: Vec<Real>,
    pub iters: usize,
    pub hydro_type: HydroType,
    pub density: Matrix<Real>,
    pub total_energy: Matrix<Real>,
    pub momentum_x: Matrix<Real>,
    pub momentum_y: Matrix<Real>,
}

impl HydroExperiment {
    pub fn new(n: usize, lbox: Real, hydro_type: HydroType) -> Self {
        // Zero-centered grid coordinates
        let x: Vec<Real> = (0..n)
            .map(|i| lbox * (i as Real + 0.5) / (n as Real) - 0.5 * lbox)
            .collect();
        let y: Vec<Real> = (0..n)
            .map(|j| lbox * (j as Real + 0.5) / (n as Real) - 0.5 * lbox)
            .collect();

        Self {
            ds: lbox / (n as Real),
            t: 0.0,
            x,
            y,
            iters: 0,
            hydro_type,
            density: Matrix::zeros(n, n),
            total_energy: Matrix::zeros(n, n),
            momentum_x: Matrix::zeros(n, n),
            momentum_y: Matrix::zeros(n, n),
        }
    }

    pub fn gamma(&self) -> Real {
        match &self.hydro_type {
            HydroType::Isothermal { .. } => 1.0,
            HydroType::Adiabatic { gamma } => *gamma,
        }
    }

    pub fn coordinates(&self) -> (&Vec<Real>, &Vec<Real>) {
        (&self.x, &self.y)
    }

    pub fn velocity(&self) -> (Matrix<Real>, Matrix<Real>) {
        let vx = &self.momentum_x / &self.density;
        let vy = &self.momentum_y / &self.density;
        (vx, vy)
    }

    pub fn pressure(&self) -> Matrix<Real> {
        match &self.hydro_type {
            HydroType::Isothermal { cs } => &self.density * sqr(*cs),
            HydroType::Adiabatic { gamma } => self.total_energy.zip_map4(
                &self.momentum_x,
                &self.momentum_y,
                &self.density,
                |e, mx, my, rho| {
                    let internal_energy = e - 0.5 * (sqr(*mx) + sqr(*my)) / rho;
                    (gamma - 1.0) * internal_energy
                },
            ),
        }
    }

    pub fn temperature(&self) -> Matrix<Real> {
        match &self.hydro_type {
            HydroType::Isothermal { cs } => {
                // For isothermal: T = p/ρ = cs²
                Matrix::full(self.density.nrows(), self.density.ncols(), sqr(*cs))
            }
            HydroType::Adiabatic { gamma } => {
                // T = p/ρ = (γ-1) * (e - 0.5*(mx² + my²)/ρ) / ρ
                self.total_energy.zip_map4(
                    &self.momentum_x,
                    &self.momentum_y,
                    &self.density,
                    |e, mx, my, rho| {
                        let internal_energy = e - 0.5 * (sqr(*mx) + sqr(*my)) / rho;
                        (gamma - 1.0) * internal_energy / rho
                    },
                )
            }
        }
    }

    pub fn courant_condition(&self, cdt: Real) -> Real {
        let (vx, vy) = self.velocity();
        let gamma = self.gamma();
        let pressure = self.pressure();
        let total_speed = vx.zip_map4(&vy, &pressure, &self.density, |vxi, vyi, p, rho| {
            let cs = (gamma * p / rho).sqrt();
            let v = (sqr(*vxi) + sqr(*vyi)).sqrt();
            v + cs
        });

        cdt * self.ds / total_speed.max()
    }
}
