use crate::{Scalar, State};

/// Trait for hyperbolic systems of conservation laws.
/// We need to be able to compute Riemann fluxes and maximum wave speeds.
pub trait HyperbolicSystem<const N: usize> {
    fn riemann_flux(&self, left: &State<N>, right: &State<N>) -> State<N>;
    fn max_wave_speed(&self, state: &State<N>) -> Scalar;
}

/// A linear hyperbolic system defined by its flux Jacobian A,
/// which is assumed to be diagonalizable: A = R Λ L, with L = R^{-1}.
/// The eigenvalues (wave speeds) are given by the diagonal of Λ.
/// This struct stores the matrices R, L, and the eigenvalues.
#[derive(Debug, Clone)]
pub struct LinearSystem<const N: usize> {
    // A = R Λ L, with L = R^{-1}
    pub a: [[Scalar; N]; N],
    pub r: [[Scalar; N]; N],
    pub l: [[Scalar; N]; N],
    pub lambda: [Scalar; N],
}

/// Implement HyperbolicSystem for LinearSystem
impl<const N: usize> HyperbolicSystem<N> for LinearSystem<N> {
    #[inline]
    fn riemann_flux(&self, ul: &State<N>, ur: &State<N>) -> State<N> {
        // Godunov flux via eigen-splitting:
        // F* = A^+ U_L + A^- U_R
        // where A^+ = R Λ^+ L, A^- = R Λ^- L
        // Here: compute waves α = L (U_R - U_L), then sum upwind contributions.
        let mut du = [0.0; N];
        for i in 0..N {
            du[i] = ur[i] - ul[i];
        }

        // alpha_k = (L du)_k
        let mut alpha = [0.0; N];
        for (k, alpha_k) in alpha.iter_mut().enumerate() {
            for (j, value) in du.iter().enumerate() {
                *alpha_k += self.l[k][j] * value;
            }
        }

        // Start from average flux 0.5 (F_L + F_R) and add dissipation
        let mut fl = [0.0; N];
        let mut fr = [0.0; N];
        for i in 0..N {
            for j in 0..N {
                fl[i] += self.a[i][j] * ul[j];
                fr[i] += self.a[i][j] * ur[j];
            }
        }

        let mut flux = [0.0; N];
        for (i, fl_i) in fl.iter().enumerate() {
            flux[i] = 0.5 * (fl_i + fr[i]);
        }

        // Roe/Osher-like dissipation term: 0.5 Σ |λ_k| α_k r_k
        for (k, alpha_k) in alpha.iter().enumerate() {
            let s = 0.5 * self.lambda[k].abs() * alpha_k;
            for (i, flux_i) in flux.iter_mut().enumerate() {
                *flux_i -= s * self.r[i][k];
            }
        }

        flux
    }

    fn max_wave_speed(&self, _state: &State<N>) -> Scalar {
        self.lambda
            .iter()
            .map(|&lam| lam.abs())
            .fold(0.0, Scalar::max)
    }
}

/// Simple ideal-gas Euler 1D system for conserved variables U = [rho, rho*u, E].
/// Uses Rusanov approximate Riemann flux for robustness and simplicity.
#[derive(Debug, Clone)]
pub struct Euler1D {
    pub gamma: Scalar,
}

impl Euler1D {
    #[inline]
    fn primitive(&self, u: &State<3>) -> (Scalar, Scalar, Scalar) {
        let rho = u[0].max(1e-15);
        let vel = u[1] / rho;
        let e_tot = u[2];
        let p = (self.gamma - 1.0) * (e_tot - 0.5 * rho * vel * vel);
        let p = p.max(1e-15);
        (rho, vel, p)
    }

    #[inline]
    fn flux_from_conserved(&self, u: &State<3>) -> State<3> {
        let (rho, vel, p) = self.primitive(u);
        let momentum = rho * vel;
        let energy = u[2];
        [momentum, momentum * vel + p, vel * (energy + p)]
    }

    #[inline]
    fn sound_speed_from_pres(&self, rho: Scalar, p: Scalar) -> Scalar {
        ((self.gamma * p) / rho).max(0.0).sqrt()
    }
}

impl HyperbolicSystem<3> for Euler1D {
    /// Rusanov (local Lax-Friedrichs) flux:
    /// F = 0.5*(F_L + F_R) - 0.5*s_max*(U_R - U_L),
    /// with s_max = max(|u_L|+c_L, |u_R|+c_R).
    fn riemann_flux(&self, left: &State<3>, right: &State<3>) -> State<3> {
        let fl = self.flux_from_conserved(left);
        let fr = self.flux_from_conserved(right);

        let (rho_l, u_l, p_l) = self.primitive(left);
        let (rho_r, u_r, p_r) = self.primitive(right);

        let c_l = self.sound_speed_from_pres(rho_l, p_l);
        let c_r = self.sound_speed_from_pres(rho_r, p_r);

        let smax = (u_l.abs() + c_l).max(u_r.abs() + c_r);

        let mut res = [0.0; 3];
        for i in 0..3 {
            res[i] = 0.5 * (fl[i] + fr[i]) - 0.5 * smax * (right[i] - left[i]);
        }
        res
    }

    fn max_wave_speed(&self, state: &State<3>) -> Scalar {
        let rho = state[0].max(1e-15);
        let vel = state[1] / rho;
        let energy = state[2];
        let p = (self.gamma - 1.0) * (energy - 0.5 * rho * vel * vel);
        let p = p.max(0.0);
        vel.abs() + self.sound_speed_from_pres(rho, p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_system_max_wave_speed() {
        let sys = LinearSystem {
            a: [[1.0, 0.0], [0.0, 2.0]],
            r: [[1.0, 0.0], [0.0, 1.0]],
            l: [[1.0, 0.0], [0.0, 1.0]],
            lambda: [1.0, -2.0],
        };
        let state = [1.0, 1.0];
        assert_eq!(sys.max_wave_speed(&state), 2.0);
    }

    #[test]
    fn test_euler_flux_consistency() {
        let euler = Euler1D { gamma: 1.4 };
        // identical states -> Riemann flux == physical flux
        let u = [1.0, 0.5, 2.5];
        let phys = euler.flux_from_conserved(&u);
        let riem = euler.riemann_flux(&u, &u);
        for i in 0..3 {
            assert!((phys[i] - riem[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn test_euler_max_wave_speed() {
        let euler = Euler1D { gamma: 1.4 };
        let u = [1.0, 2.0, 5.0];
        let s = euler.max_wave_speed(&u);
        assert!(s.is_finite() && s > 0.0);
    }
}
