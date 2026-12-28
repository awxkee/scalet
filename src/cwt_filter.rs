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
use crate::err::ScaletError;
use num_complex::Complex;
use std::ops::Mul;

/// A trait defining the required behavior for any wavelet used in the Continuous Wavelet Transform (CWT)
/// executor.
///
/// A wavelet is described by its Fourier transform `psi^(omega)`, with `omega` in radians. The executor
/// samples it at `scale * omega_k`, where `omega_k` are the angular frequencies of the FFT bins in
/// radians per sample, so a scale is measured in samples.
pub trait CwtWavelet<T> {
    /// Generates the complex-valued Fourier Transform (psi\omega) of the scaled wavelet filter
    /// for a given set of angular frequencies.
    ///
    /// The returned vector must have exactly `omegas.len()` elements.
    ///
    /// # Arguments
    ///
    /// * `omegas`: A slice of angular frequencies (omega_k), already multiplied by the scale.
    fn make_wavelet(&self, omegas: &[T]) -> Result<Vec<Complex<T>>, ScaletError>;

    /// Frequency of the spectral peak of the wavelet in cycles per unit time (`omega_peak / 2 pi`).
    ///
    /// The executor does not rely on this value: it locates the peak of `make_wavelet` numerically.
    fn center_frequency(&self) -> T;

    /// An optional interval of angular frequencies containing every nonzero value of the
    /// wavelet spectrum for `|omega| <= max_omega` (scale already applied).
    ///
    /// Return `Some((lower, upper))` only if the spectrum is **exactly** zero outside
    /// those bounds. Include even subnormal values. The executor may skip zero bins
    /// and evaluate the remaining slices separately. The default evaluates every bin.
    fn spectral_support(&self, _max_omega: T) -> Option<(T, T)> {
        None
    }

    /// Writes `psi^(omega * scale)` for every `omega` into `out`.
    ///
    /// The executor calls this for each retained frequency interval of a scale. The default
    /// implementation calls [`make_wavelet`](Self::make_wavelet) and allocates twice. Implement
    /// this to keep the transform allocation-free. It must produce exactly the values
    /// `make_wavelet` produces for the inputs `omega * scale`.
    fn make_scaled_wavelet_into(
        &self,
        omegas: &[T],
        scale: T,
        out: &mut [Complex<T>],
    ) -> Result<(), ScaletError>
    where
        T: Copy + Mul<T, Output = T>,
    {
        let scaled: Vec<T> = omegas.iter().map(|&w| w * scale).collect();
        let wavelet = self.make_wavelet(&scaled)?;
        if wavelet.len() != out.len() {
            return Err(ScaletError::WaveletInvalidSize(out.len(), wavelet.len()));
        }
        out.copy_from_slice(&wavelet);
        Ok(())
    }

    /// Whether `psi^` is purely real for every input (imaginary part exactly zero).
    ///
    /// When `true` the executor multiplies the signal spectrum by a real gain instead of a complex
    /// number and stores cached wavelets as real values, which halves their memory. Returning `true`
    /// for a wavelet with a non-zero imaginary part silently drops that part.
    fn is_real(&self) -> bool {
        false
    }
}
