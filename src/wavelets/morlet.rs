/*
 * // Copyright (c) Radzivon Bartoshyk 12/2025. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use crate::err::try_vec;
use crate::mla::fmla;
use crate::sample::CwtSample;
use crate::{CwtWavelet, ScaletError};
use num_complex::Complex;
use num_traits::{AsPrimitive, Zero};

/// Represents the **Morlet Wavelet**, a fundamental analytic wavelet
/// used for Continuous Wavelet Transform (CWT) analysis.
///
/// The Morlet wavelet is a complex sinusoid modulated by a Gaussian envelope,
/// `psi(t) = c pi^(-1/4) (exp(i mu t) - kappa) exp(-t^2 / 2)`. This implementation evaluates its
/// Fourier transform
///
/// ```text
/// psi^(w) = sqrt(2) pi^(1/4) c ( exp(-(w - mu)^2 / 2) - kappa exp(-w^2 / 2) )
/// kappa   = exp(-mu^2 / 2)
/// c       = (1 + exp(-mu^2) - 2 exp(-3 mu^2 / 4))^(-1/2)
/// ```
///
/// which has unit energy and a peak value of `sqrt(2) pi^(1/4) = 1.8828` at `w = mu` (for `mu` above
/// about 5; the `kappa` term that enforces zero mean moves the peak for smaller values).
/// The time-domain envelope of the wavelet at scale `a` has a standard deviation of `a` samples.
#[derive(Debug, Copy, Clone, Hash)]
pub struct MorletWavelet<T> {
    /// The center frequency (mu or omega_0) of the complex exponential.
    /// This parameter controls the location of the filter's maximum energy in the frequency spectrum.
    mu: T,
    ks: T,
    c1: T,
    /// `exp(-x)` is exactly zero for every `x` above this value.
    underflow: T,
}

impl<T: CwtSample> MorletWavelet<T>
where
    f64: AsPrimitive<T>,
{
    /// Creates a new `MorletWavelet` instance with the specified center frequency (mu).
    ///
    /// This constructor pre-calculates the internal DC-correction factor (`ks`) and the
    /// normalization factor based on standard analytical formulas for the Morlet wavelet.
    ///
    /// # Arguments
    ///
    /// * `mu` - The center frequency ($\omega_0$) of the wavelet, in radians. It must be positive
    ///   and finite; otherwise every use of the wavelet returns an error. Values of 5 to 6 favor
    ///   time resolution, the default of 13.4 favors frequency resolution: the wavelet spans about
    ///   `mu / (2 pi)` oscillations per standard deviation of its envelope.
    pub fn new(mu: T) -> Self {
        let cs = (1f64.as_() + (-mu * mu).exp()
            - 2f64.as_() * ((-3f64 / 4f64).as_() * mu * mu).exp())
        .rsqrt();
        let ks = -(-0.5f64.as_() * mu * mu).exp();

        let c1 = cs * T::TWO_SQRT_BY_PI_POWER_0_25;

        // 128 for f32 (exp(-104) is already zero) and 768 for f64 (exp(-746) is).
        let step: T = 64f64.as_();
        let mut underflow = step;
        while (-underflow).exp() > T::zero() {
            underflow += step;
        }

        Self {
            mu,
            ks,
            c1,
            underflow,
        }
    }

    fn validate(&self) -> Result<(), ScaletError> {
        if self.mu > T::zero() && self.mu < T::INFINITY {
            Ok(())
        } else {
            Err(ScaletError::Generic(format!(
                "Morlet center frequency `mu` must be positive and finite, but it was {}",
                self.mu
            )))
        }
    }

    #[inline(always)]
    fn fill(&self, out: &mut [Complex<T>], omegas: impl Iterator<Item = T>) {
        let c0 = -0.5f64.as_();
        // `ks = -exp(-mu^2 / 2)` scales the zero-mean correction. Below 1e-30 of the peak (mu above
        // about 11.8) the correction cannot change a result, so its exponential is skipped.
        if self.ks.abs() < 1e-30f64.as_() {
            let half: T = 0.5f64.as_();
            for (dst, w) in out.iter_mut().zip(omegas) {
                let dwmu = w - self.mu;
                let exponent = half * dwmu * dwmu;
                // Far from the peak the Gaussian underflows to exactly zero, which is most bins of
                // a large scale; the result is the same without evaluating it.
                let gaussian = if exponent > self.underflow {
                    T::zero()
                } else {
                    (-exponent).exp()
                };
                *dst = Complex::new(self.c1 * gaussian, T::zero());
            }
        } else {
            for (dst, w) in out.iter_mut().zip(omegas) {
                let dwmu = w - self.mu;
                let a = self.c1 * fmla(self.ks, (c0 * w * w).exp(), (c0 * dwmu * dwmu).exp());
                *dst = Complex::new(a, T::zero());
            }
        }
    }
}

impl<T: CwtSample> Default for MorletWavelet<T>
where
    f64: AsPrimitive<T>,
{
    /// Provides a default, recommended instance of the Morlet Wavelet.
    ///
    /// The default implementation uses a center frequency (mu) of **13.4**, which gives fine
    /// frequency resolution at the cost of a long wavelet: at scale `a` its envelope has a standard
    /// deviation of `a` samples, i.e. `13.4 / (2 pi) = 2.13` periods of the analyzed frequency.
    fn default() -> Self {
        Self::new(13.4.as_())
    }
}

impl<T: CwtSample> CwtWavelet<T> for MorletWavelet<T>
where
    f64: AsPrimitive<T>,
{
    fn make_wavelet(&self, omegas: &[T]) -> Result<Vec<Complex<T>>, ScaletError> {
        self.validate()?;
        let mut out = try_vec![Complex::<T>::zero(); omegas.len()];
        self.fill(&mut out, omegas.iter().copied());
        Ok(out)
    }

    fn center_frequency(&self) -> T {
        self.mu / T::TWO_PI
    }

    fn make_scaled_wavelet_into(
        &self,
        omegas: &[T],
        scale: T,
        out: &mut [Complex<T>],
    ) -> Result<(), ScaletError> {
        self.validate()?;
        if omegas.len() != out.len() {
            return Err(ScaletError::WaveletInvalidSize(out.len(), omegas.len()));
        }
        self.fill(out, omegas.iter().map(|&w| w * scale));
        Ok(())
    }

    fn is_real(&self) -> bool {
        true
    }
}
