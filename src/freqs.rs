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
use crate::sample::CwtSample;
use crate::scale_bounds::find_peak;
use crate::{CwtWavelet, ScaletError};
use num_traits::AsPrimitive;
use std::sync::Arc;

fn check_positive<T: CwtSample>(value: T, name: &str) -> Result<(), ScaletError> {
    // Written so that NaN fails.
    let valid = value > T::zero() && value < T::INFINITY;
    if !valid {
        return Err(ScaletError::Generic(format!(
            "{} must be positive and finite, but it was {}",
            name, value
        )));
    }
    Ok(())
}

/// Frequency of the spectral peak of the wavelet at each scale: `w_peak fs / (2 pi a)`.
pub(crate) fn scale_to_frequencies_impl<T: CwtSample>(
    wavelet: Arc<dyn CwtWavelet<T> + Send + Sync>,
    scales: &[T],
    sampling_frequency: T,
) -> Result<Vec<T>, ScaletError>
where
    usize: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    let peak = find_peak(&wavelet)?;
    let factor = peak.omega / T::TWO_PI * sampling_frequency;
    let mut freqs = try_vec![T::zero(); scales.len()];
    for (dst, &scale) in freqs.iter_mut().zip(scales.iter()) {
        *dst = factor / scale;
    }
    Ok(freqs)
}

/// Scale at which the spectral peak of the wavelet is at each frequency: `w_peak fs / (2 pi f)`.
pub(crate) fn frequencies_to_scales_impl<T: CwtSample>(
    wavelet: Arc<dyn CwtWavelet<T> + Send + Sync>,
    frequencies: &[T],
    sampling_frequency: T,
) -> Result<Vec<T>, ScaletError>
where
    usize: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    check_positive(sampling_frequency, "Sampling frequency")?;
    for &frequency in frequencies.iter() {
        check_positive(frequency, "Frequency")?;
    }
    let peak = find_peak(&wavelet)?;
    let factor = peak.omega / T::TWO_PI * sampling_frequency;
    let mut scales = try_vec![T::zero(); frequencies.len()];
    for (dst, &frequency) in scales.iter_mut().zip(frequencies.iter()) {
        *dst = factor / frequency;
    }
    Ok(scales)
}

/// Log-spaced scales with `nv` voices per octave that cover `[min_frequency, max_frequency]`.
///
/// The first scale is exactly the one of `max_frequency`; scales grow by `2^(1 / nv)` until the
/// frequency of a row reaches `min_frequency` or goes just below it.
pub(crate) fn band_scales_impl<T: CwtSample>(
    wavelet: Arc<dyn CwtWavelet<T> + Send + Sync>,
    sampling_frequency: T,
    min_frequency: T,
    max_frequency: T,
    nv: usize,
) -> Result<Vec<T>, ScaletError>
where
    usize: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    check_positive(sampling_frequency, "Sampling frequency")?;
    check_positive(min_frequency, "Minimum frequency")?;
    check_positive(max_frequency, "Maximum frequency")?;
    if nv == 0 {
        return Err(ScaletError::Generic("`nv` must be at least 1".to_string()));
    }
    if min_frequency > max_frequency {
        return Err(ScaletError::Generic(format!(
            "Minimum frequency {} is above maximum frequency {}",
            min_frequency, max_frequency
        )));
    }
    if max_frequency > sampling_frequency * 0.5f64.as_() {
        return Err(ScaletError::Generic(format!(
            "Maximum frequency {} is above the Nyquist frequency {}",
            max_frequency,
            sampling_frequency * 0.5f64.as_()
        )));
    }
    let peak = find_peak(&wavelet)?;
    let min_scale = peak.omega / T::TWO_PI * sampling_frequency / max_frequency;
    let voices: T = nv.as_();
    // The small tolerance keeps a band of a whole number of voices from gaining a row to rounding.
    let steps = ((max_frequency / min_frequency).log2() * voices - 1e-4f64.as_())
        .ceil()
        .max(T::zero())
        .round_to_usize();
    let count = steps.checked_add(1).ok_or(ScaletError::PointerOverlow)?;
    let mut scales = try_vec![T::zero(); count];
    for (i, dst) in scales.iter_mut().enumerate() {
        let step: T = i.as_();
        *dst = min_scale * (step / voices).exp2();
    }
    Ok(scales)
}
