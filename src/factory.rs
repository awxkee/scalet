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
use crate::cwt_executor::{CommonCwtExecutor, WaveletCache, WaveletRow};
use crate::err::try_vec;
use crate::sample::CwtSample;
use crate::scale_bounds::{WaveletPeak, find_min_max_scales, find_peak};
use crate::scales::{linear_scales, log_piecewise_scales};
use crate::{CwtExecutor, CwtOptions, CwtPadding, CwtWavelet, ScaleType, ScaletError};
use num_complex::Complex;
use num_traits::{AsPrimitive, Zero};
use std::sync::Arc;
use zaft::FftDirection;

/// Angular frequencies of the FFT bins in radians per sample, `2 pi k / points` with `k` running
/// `0, 1, .., ceil(points / 2) - 1` and then through the negative frequencies up to `-1`.
///
/// For an even length the Nyquist bin is given the negative frequency `-pi`.
pub(crate) fn gen_psi<T: CwtSample>(points: usize) -> Result<Vec<T>, ScaletError>
where
    usize: AsPrimitive<T>,
    f64: AsPrimitive<T>,
    isize: AsPrimitive<T>,
{
    let mut psih = try_vec![T::zero(); points];
    let recip_points = 1f64.as_() / points.as_();
    let positive_bins = points.div_ceil(2);
    for (i, v) in psih.iter_mut().enumerate() {
        let idx = if i < positive_bins {
            i as isize
        } else {
            i as isize - points as isize
        };
        let w = idx.as_() * T::TWO_PI * recip_points;
        *v = w;
    }
    Ok(psih)
}

/// `1 / N` for L1 and `sqrt(scale) / N` for L2: the factor that turns the unnormalized inverse FFT
/// of `X[k] conj(psi^(scale w_k))` into the wavelet coefficients.
#[inline]
pub(crate) fn norm_factor<T: CwtSample>(l1_norm: bool, fft_length: usize, scale: T) -> T
where
    usize: AsPrimitive<T>,
    f64: AsPrimitive<T>,
{
    let recip: T = 1.0f64.as_() / fft_length.as_();
    if l1_norm { recip } else { recip * scale.sqrt() }
}

fn validate_scales<T: CwtSample>(scales: &[T]) -> Result<(), ScaletError> {
    if scales.is_empty() {
        return Err(ScaletError::Generic(
            "At least one scale is required".to_string(),
        ));
    }
    for &scale in scales.iter() {
        // Written so that NaN fails.
        let valid = scale > T::zero() && scale < T::INFINITY;
        if !valid {
            return Err(ScaletError::Generic(format!(
                "Scales must be positive and finite, but one of them is {}",
                scale
            )));
        }
    }
    Ok(())
}

/// Weight of each row in a sum over scales that approximates `integral W(a, b) da / a`:
/// `d(ln a)` by central differences, divided by `sqrt(a)` for L2-normalized coefficients.
fn scale_weights<T: CwtSample>(scales: &[T], l1_norm: bool) -> Result<Vec<T>, ScaletError>
where
    f64: AsPrimitive<T>,
{
    let mut weights = try_vec![T::one(); scales.len()];
    let last = scales.len() - 1;
    for (i, dst) in weights.iter_mut().enumerate() {
        let mut weight = if last == 0 {
            T::one()
        } else if i == 0 {
            (scales[1] / scales[0]).ln()
        } else if i == last {
            (scales[last] / scales[last - 1]).ln()
        } else {
            0.5f64.as_() * (scales[i + 1] / scales[i - 1]).ln()
        }
        .abs();
        if !l1_norm {
            weight = weight / scales[i].sqrt();
        }
        *dst = weight;
    }
    Ok(weights)
}

pub(crate) fn create_cwt<T: CwtSample>(
    wavelet: Arc<dyn CwtWavelet<T> + Send + Sync>,
    filter_size: usize,
    scale_type: ScaleType,
    options: CwtOptions,
) -> Result<Arc<dyn CwtExecutor<T> + Send + Sync>, ScaletError>
where
    usize: AsPrimitive<T>,
    f64: AsPrimitive<T>,
    isize: AsPrimitive<T>,
{
    if filter_size == 0 {
        return Err(ScaletError::ZeroBaseSized);
    }
    if options.nv == 0 {
        return Err(ScaletError::Generic("`nv` must be at least 1".to_string()));
    }
    let peak = find_peak(&wavelet)?;
    let scale_bounds = find_min_max_scales(wavelet.clone(), &peak, -0.5f64.as_())?;
    let scales = match scale_type {
        ScaleType::Log => {
            log_piecewise_scales(scale_bounds.min, scale_bounds.max, options.nv.as_())?
        }
        ScaleType::Linear => linear_scales(scale_bounds.min, scale_bounds.max, options.nv)?,
    };
    build_executor(
        wavelet,
        peak,
        filter_size,
        scales,
        options.l1_norm,
        options.full_cache,
        CwtPadding::None,
    )
}

pub(crate) fn create_cwt_with_scales<T: CwtSample>(
    wavelet: Arc<dyn CwtWavelet<T> + Send + Sync>,
    filter_size: usize,
    scales: &[T],
    l1_norm: bool,
    full_cache: bool,
    padding: CwtPadding,
) -> Result<Arc<dyn CwtExecutor<T> + Send + Sync>, ScaletError>
where
    usize: AsPrimitive<T>,
    f64: AsPrimitive<T>,
    isize: AsPrimitive<T>,
{
    if filter_size == 0 {
        return Err(ScaletError::ZeroBaseSized);
    }
    let mut owned_scales = try_vec![T::zero(); scales.len()];
    owned_scales.copy_from_slice(scales);
    let peak = find_peak(&wavelet)?;
    build_executor(
        wavelet,
        peak,
        filter_size,
        owned_scales,
        l1_norm,
        full_cache,
        padding,
    )
}

/// Plan the same bands for cached and on-demand evaluation. Their combined length
/// is bounded by the full table size checked in `build_executor`.
fn plan_rows<T: CwtSample>(
    wavelet: &dyn CwtWavelet<T>,
    scales: &[T],
    psi: &[T],
) -> Result<(Vec<WaveletRow>, usize), ScaletError> {
    let fft_length = psi.len();
    let mut rows = Vec::new();
    rows.try_reserve_exact(scales.len())
        .map_err(|_| ScaletError::Allocation(scales.len()))?;
    let mut table_length = 0;
    let (positive, negative) = psi.split_at(fft_length.div_ceil(2));
    for &scale in scales {
        let max_omega = psi[fft_length / 2].abs() * scale;
        // Compare the scaled frequencies directly, with the same rounding as the
        // wavelet. Each half of the FFT grid is sorted, including for odd lengths.
        let zeros = match wavelet.spectral_support(max_omega) {
            Some((lo, hi)) if lo <= hi => {
                let start = positive.partition_point(|&w| w * scale <= hi);
                let end = positive.len() + negative.partition_point(|&w| w * scale < lo);
                start..end
            }
            _ => fft_length..fft_length,
        };
        let offset = table_length;
        table_length += fft_length - zeros.len();
        rows.push(WaveletRow { offset, zeros });
    }
    Ok((rows, table_length))
}

/// Amortize scheduling over at least 64K FFT bins per thread, including the caller.
#[cfg(feature = "parallel")]
fn make_pool(length: usize, rows: usize) -> Option<novtb::ThreadPool> {
    const MIN_BINS: usize = 64 * 1024;
    let limit = (length * rows / MIN_BINS).min(rows);
    if limit < 2 {
        return None;
    }
    let threads = std::thread::available_parallelism().ok()?.get().min(limit);
    (threads > 1).then(|| novtb::ThreadPool::new(threads))
}

fn build_executor<T: CwtSample>(
    wavelet: Arc<dyn CwtWavelet<T> + Send + Sync>,
    peak: WaveletPeak<T>,
    filter_size: usize,
    scales: Vec<T>,
    l1_norm: bool,
    full_cache: bool,
    padding: CwtPadding,
) -> Result<Arc<dyn CwtExecutor<T> + Send + Sync>, ScaletError>
where
    usize: AsPrimitive<T>,
    f64: AsPrimitive<T>,
    isize: AsPrimitive<T>,
{
    validate_scales(&scales)?;
    let padded = padding != CwtPadding::None;
    // A padded signal is extended to twice its length: half a length before it, the rest after.
    let (fft_length, pad_left) = if padded {
        (
            filter_size
                .checked_mul(2)
                .ok_or(ScaletError::PointerOverlow)?,
            filter_size / 2,
        )
    } else {
        (filter_size, 0)
    };
    fft_length
        .checked_mul(scales.len())
        .ok_or(ScaletError::PointerOverlow)?;

    let fft_forward = T::make_fft(fft_length, FftDirection::Forward)?;
    let fft_inverse = T::make_fft(fft_length, FftDirection::Inverse)?;
    let psi = gen_psi(fft_length)?;
    let fft_scratch_length = fft_inverse
        .scratch_length()
        .max(fft_forward.scratch_length());
    let real_wavelet = wavelet.is_real();

    let (rows, table_length) = plan_rows(&*wavelet, &scales, &psi)?;
    let max_band = rows
        .iter()
        .map(|row| row.zeros.start.max(fft_length - row.zeros.end))
        .max()
        .unwrap_or(0);
    let cache = if full_cache {
        if real_wavelet {
            let mut current = try_vec![Complex::<T>::zero(); max_band];
            // The conjugate of a real value is the value itself, so the row normalization can be
            // folded into the table and one real number per bin is enough.
            let mut gains: Vec<T> = Vec::new();
            gains
                .try_reserve_exact(table_length)
                .map_err(|_| ScaletError::Allocation(table_length))?;
            for (&scale, row) in scales.iter().zip(&rows) {
                let norm = norm_factor(l1_norm, fft_length, scale);
                for (band, _) in row.bands(fft_length) {
                    let wave = &mut current[..band.len()];
                    wavelet.make_scaled_wavelet_into(&psi[band], scale, wave)?;
                    gains.extend(wave.iter().map(|w| w.re * norm));
                }
            }
            WaveletCache::Real(gains)
        } else {
            let mut built_wavelets = try_vec![Complex::<T>::zero(); table_length];
            for (&scale, row) in scales.iter().zip(&rows) {
                for (band, cache) in row.bands(fft_length) {
                    wavelet.make_scaled_wavelet_into(
                        &psi[band],
                        scale,
                        &mut built_wavelets[cache],
                    )?;
                }
            }
            WaveletCache::Complex(built_wavelets)
        }
    } else {
        WaveletCache::Uncached(psi)
    };

    // Signal spectrum, one padded row (padded plans only), FFT scratch, then room for
    // the widest wavelet band (uncached plans only).
    let mut scratch_length = fft_scratch_length
        .checked_add(fft_length)
        .ok_or(ScaletError::PointerOverlow)?;
    if padded {
        scratch_length = scratch_length
            .checked_add(fft_length)
            .ok_or(ScaletError::PointerOverlow)?;
    }
    if !full_cache {
        scratch_length = scratch_length
            .checked_add(max_band)
            .ok_or(ScaletError::PointerOverlow)?;
    }

    let weights = scale_weights(&scales, l1_norm)?;

    Ok(Arc::new(CommonCwtExecutor {
        wavelet,
        fft_forward,
        fft_inverse,
        #[cfg(feature = "parallel")]
        pool: make_pool(fft_length, scales.len()),
        scales,
        weights,
        execution_length: filter_size,
        fft_length,
        pad_left,
        padding,
        l1_norm,
        real_wavelet,
        peak_omega: peak.omega,
        complex_arithmetic: T::spectrum_arithmetic(),
        fft_scratch_length,
        scratch_length,
        rows,
        cache,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CmhatWavelet, GaborWavelet, HhhatWavelet, MorletWavelet};

    fn check_bands<T: CwtSample>()
    where
        usize: AsPrimitive<T>,
        isize: AsPrimitive<T>,
        f64: AsPrimitive<T>,
    {
        let wavelets: &[&dyn CwtWavelet<T>] = &[
            &MorletWavelet::default(),
            &MorletWavelet::new(6.0f64.as_()),
            &GaborWavelet::new(0.5f64.as_(), 5.0f64.as_(), 0.75f64.as_()),
            &GaborWavelet::default(),
            &CmhatWavelet::new(1.0f64.as_(), 1.5f64.as_()),
            &HhhatWavelet::default(),
        ];
        // Unsorted scales, including dense rows, narrow bands and a near-DC row.
        let scales = [50.0f64, 0.5, 9.0, 23.0, 1e6, 8.0].map(|scale| scale.as_());
        for n in [1, 255, 256] {
            let psi = gen_psi::<T>(n).unwrap();
            for &wavelet in wavelets {
                let (rows, len) = plan_rows(wavelet, &scales, &psi).unwrap();
                if n > 1 {
                    assert!(len < n * scales.len());
                }
                let mut offset = 0;
                for (&scale, row) in scales.iter().zip(rows) {
                    let scaled: Vec<_> = psi.iter().map(|&w| w * scale).collect();
                    let full = wavelet.make_wavelet(&scaled).unwrap();
                    let mut actual = vec![Complex::zero(); n];
                    for (bins, cache) in row.bands(n) {
                        assert_eq!(cache, offset..offset + bins.len());
                        offset += bins.len();
                        wavelet
                            .make_scaled_wavelet_into(&psi[bins.clone()], scale, &mut actual[bins])
                            .unwrap();
                    }
                    assert_eq!(actual, full);
                }
                assert_eq!(offset, len);
            }
        }
    }

    #[test]
    fn packed_bands_preserve_every_nonzero_bin() {
        check_bands::<f32>();
        check_bands::<f64>();
    }
}
