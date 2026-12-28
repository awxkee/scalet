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
use crate::complex_arith::{ComplexArithmetic, mul_by_real, mul_by_real_part_normalize};
use crate::err::try_vec;
use crate::factory::norm_factor;
use crate::mla::fmla;
use crate::sample::CwtSample;
use crate::{
    BufferStoreMut, CwtExecutor, CwtPadding, CwtWavelet, ScaletError, ScaletFrame, ScaletFrameMut,
    SynchrosqueezeOptions,
};
use num_complex::Complex;
use num_traits::{AsPrimitive, Zero};
use std::ops::Range;
use std::sync::Arc;
use zaft::FftExecutor;

/// FFT order puts the high positive and high negative frequencies next to each other.
/// Store just the prefix and suffix on either side of the known zero interval.
pub(crate) struct WaveletRow {
    pub(crate) offset: usize,
    pub(crate) zeros: Range<usize>,
}

impl WaveletRow {
    /// Each retained interval of FFT bins and its corresponding interval in the cache.
    #[inline]
    pub(crate) fn bands(
        &self,
        length: usize,
    ) -> impl Iterator<Item = (Range<usize>, Range<usize>)> {
        let mid = self.offset + self.zeros.start;
        let end = mid + (length - self.zeros.end);
        [
            (0..self.zeros.start, self.offset..mid),
            (self.zeros.end..length, mid..end),
        ]
        .into_iter()
        .filter(|(bins, _)| !bins.is_empty())
    }
}

/// Wavelet spectra packed in row order, omitting the known zero bins.
pub(crate) enum WaveletCache<T> {
    /// Evaluate on demand using the angular frequencies of the FFT bins.
    Uncached(Vec<T>),
    /// A real wavelet, already multiplied by the normalization factor of its row.
    Real(Vec<T>),
    /// A complex wavelet, not normalized.
    Complex(Vec<Complex<T>>),
}

pub(crate) struct CommonCwtExecutor<T> {
    pub(crate) wavelet: Arc<dyn CwtWavelet<T> + Send + Sync>,
    pub(crate) fft_forward: Arc<dyn FftExecutor<T> + Send + Sync>,
    pub(crate) fft_inverse: Arc<dyn FftExecutor<T> + Send + Sync>,
    pub(crate) complex_arithmetic: Arc<dyn ComplexArithmetic<T> + Send + Sync>,
    pub(crate) scales: Vec<T>,
    /// Weight of each row in a sum over scales, see `factory::scale_weights`.
    pub(crate) weights: Vec<T>,
    /// Length of the signal and of each output row.
    pub(crate) execution_length: usize,
    /// Length of the transforms: `execution_length`, or twice that for a padded plan.
    pub(crate) fft_length: usize,
    /// Number of padding samples before the signal.
    pub(crate) pad_left: usize,
    pub(crate) padding: CwtPadding,
    pub(crate) l1_norm: bool,
    pub(crate) real_wavelet: bool,
    /// Position of the spectral peak of the wavelet, rad.
    pub(crate) peak_omega: T,
    pub(crate) fft_scratch_length: usize,
    pub(crate) scratch_length: usize,
    pub(crate) rows: Vec<WaveletRow>,
    pub(crate) cache: WaveletCache<T>,
    /// Workers start on demand and live as long as this plan.
    #[cfg(feature = "parallel")]
    pub(crate) pool: Option<novtb::ThreadPool>,
}

impl<T: CwtSample> CommonCwtExecutor<T>
where
    f64: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    #[inline]
    fn is_padded(&self) -> bool {
        self.padding != CwtPadding::None
    }

    fn new_frame(&self) -> Result<ScaletFrameMut<'static, Complex<T>>, ScaletError> {
        let height = self.scales.len();
        let total = height
            .checked_mul(self.execution_length)
            .ok_or(ScaletError::PointerOverlow)?;
        Ok(ScaletFrameMut {
            data: BufferStoreMut::Owned(try_vec![Complex::zero(); total]),
            height,
            width: self.execution_length,
        })
    }

    /// Fills the padding around the signal, which occupies `buffer[pad_left..pad_left + n]`.
    fn apply_padding(&self, buffer: &mut [Complex<T>]) {
        let n = self.execution_length;
        let left = self.pad_left;
        let right = self.fft_length - left - n;
        match self.padding {
            CwtPadding::None => {}
            CwtPadding::Zero => {
                buffer[..left].fill(Complex::zero());
                buffer[left + n..].fill(Complex::zero());
            }
            CwtPadding::Reflect => {
                // Mirror about the edges with the edge sample repeated. `left` and `right` never
                // exceed `n`, and together with the signal they form one period of its even
                // extension, so the circular transform sees no jump anywhere.
                for i in 0..left {
                    buffer[i] = buffer[2 * left - 1 - i];
                }
                for j in 0..right {
                    buffer[left + n + j] = buffer[left + n - 1 - j];
                }
            }
        }
    }

    /// `dst = spectrum * conj(wavelet of row) * normalization`, ready for the inverse FFT.
    #[inline]
    fn fill_row(
        &self,
        row: usize,
        spectrum: &[Complex<T>],
        dst: &mut [Complex<T>],
        wavelet_buffer: &mut [Complex<T>],
    ) -> Result<(), ScaletError> {
        let scale = self.scales[row];
        let layout = &self.rows[row];
        // Multiplication by zero keeps NaNs and infinities from disappearing in skipped bins.
        for (v, x) in dst[layout.zeros.clone()]
            .iter_mut()
            .zip(&spectrum[layout.zeros.clone()])
        {
            *v = Complex::new(x.re * T::zero(), x.im * T::zero());
        }
        for (band, cache) in layout.bands(self.fft_length) {
            let dst = &mut dst[band.clone()];
            let input = &spectrum[band.clone()];
            match &self.cache {
                WaveletCache::Real(gains) => mul_by_real(dst, input, &gains[cache]),
                WaveletCache::Complex(wavelets) => {
                    self.complex_arithmetic.mul_by_b_conj_normalize(
                        dst,
                        input,
                        &wavelets[cache],
                        norm_factor(self.l1_norm, self.fft_length, scale),
                    );
                }
                WaveletCache::Uncached(psi) => {
                    let wavelet = &mut wavelet_buffer[..band.len()];
                    self.wavelet
                        .make_scaled_wavelet_into(&psi[band], scale, wavelet)?;
                    let norm = norm_factor(self.l1_norm, self.fft_length, scale);
                    if self.real_wavelet {
                        mul_by_real_part_normalize(dst, input, wavelet, norm);
                    } else {
                        self.complex_arithmetic
                            .mul_by_b_conj_normalize(dst, input, wavelet, norm);
                    }
                }
            }
        }
        Ok(())
    }

    /// Runs the transform. `load` writes the signal into the slice it is given, which has
    /// `execution_length` elements.
    fn execute_impl(
        &self,
        into: &mut ScaletFrameMut<'_, Complex<T>>,
        scratch: &mut [Complex<T>],
        load: impl FnOnce(&mut [Complex<T>]),
    ) -> Result<(), ScaletError> {
        let n = self.execution_length;

        if scratch.len() < self.scratch_length {
            return Err(ScaletError::InvalidScratchSize(
                self.scratch_length,
                scratch.len(),
            ));
        }
        if n != into.width {
            return Err(ScaletError::InvalidFrame(
                format_args!(
                    "Invalid frame width, expected {} but it was {}",
                    n, into.width
                )
                .to_string(),
            ));
        }
        if self.scales.len() != into.height {
            return Err(ScaletError::InvalidFrame(
                format_args!(
                    "Invalid frame height, expected {} but it was {}",
                    self.scales.len(),
                    into.height
                )
                .to_string(),
            ));
        }
        into.validate()?;

        let (spectrum, work) = scratch.split_at_mut(self.fft_length);
        self.forward(spectrum, work, load)?;
        self.execute_rows(spectrum, 0, into.data.borrow_mut(), work)
    }

    fn execute_owned(
        &self,
        load: impl FnOnce(&mut [Complex<T>]),
    ) -> Result<ScaletFrameMut<'static, Complex<T>>, ScaletError> {
        let mut frame = self.new_frame()?;
        #[cfg(feature = "parallel")]
        if let Some(pool) = &self.pool {
            use novtb::{ParallelZonedIterator, TbSliceMut};

            let work_len = (self.scratch_length - self.fft_length).max(1);
            let total = work_len
                .checked_mul(pool.thread_count())
                .and_then(|len| len.checked_add(self.fft_length))
                .ok_or(ScaletError::PointerOverlow)?;
            let mut scratch = try_vec![Complex::zero(); total];
            let (spectrum, work) = scratch.split_at_mut(self.fft_length);
            self.forward(spectrum, work, load)?;

            // Each participating thread takes one scratch slice when it starts. It can
            // then take more rows without locking, even when some scales cost more.
            let buffers = std::sync::Mutex::new(work.chunks_exact_mut(work_len));
            let error = std::sync::OnceLock::new();
            frame
                .data
                .borrow_mut()
                .tb_par_chunks_exact_mut(self.execution_length)
                .for_each_enumerated_with_context(
                    pool,
                    || {
                        buffers
                            .lock()
                            .expect("scratch iterator poisoned")
                            .next()
                            .expect("one buffer per thread")
                    },
                    |row, scratch, out| {
                        if error.get().is_none()
                            && let Err(err) = self.execute_rows(spectrum, row, out, scratch)
                        {
                            let _ = error.set(err);
                        }
                    },
                );
            if let Some(err) = error.into_inner() {
                return Err(err);
            }
            return Ok(frame);
        }
        let mut scratch = try_vec![Complex::zero(); self.scratch_length];
        self.execute_impl(&mut frame, &mut scratch, load)?;
        Ok(frame)
    }

    fn forward(
        &self,
        spectrum: &mut [Complex<T>],
        work: &mut [Complex<T>],
        load: impl FnOnce(&mut [Complex<T>]),
    ) -> Result<(), ScaletError> {
        load(&mut spectrum[self.pad_left..self.pad_left + self.execution_length]);
        self.apply_padding(spectrum);
        self.fft_forward
            .execute_with_scratch(spectrum, &mut work[..self.fft_scratch_length])
            .map_err(|x| ScaletError::FftError(x.to_string()))
    }

    fn execute_rows(
        &self,
        spectrum: &[Complex<T>],
        start: usize,
        output: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
    ) -> Result<(), ScaletError> {
        let n = self.execution_length;
        let fft_length = self.fft_length;
        let padded = self.is_padded();
        let (row_buffer, rest) = scratch.split_at_mut(if padded { fft_length } else { 0 });
        let (fft_scratch, wavelet_buffer) = rest.split_at_mut(self.fft_scratch_length);

        // Each scale uses the same signal spectrum and one independent inverse FFT.
        for (row, out) in (start..).zip(output.chunks_exact_mut(n)) {
            let dst = if padded { &mut *row_buffer } else { &mut *out };
            self.fill_row(row, spectrum, dst, wavelet_buffer)?;
            self.fft_inverse
                .execute_with_scratch(dst, fft_scratch)
                .map_err(|x| ScaletError::FftError(x.to_string()))?;
            if padded {
                out.copy_from_slice(&row_buffer[self.pad_left..self.pad_left + n]);
            }
        }

        Ok(())
    }

    fn check_input_length(&self, length: usize) -> Result<(), ScaletError> {
        if self.execution_length != length {
            return Err(ScaletError::InvalidInputSize(self.execution_length, length));
        }
        Ok(())
    }

    /// Frequency of the spectral peak of the wavelet at `scale`.
    #[inline]
    fn scale_frequency(&self, scale: T, sample_rate: T) -> T {
        // The same operations, in the same order, as `freqs::scale_to_frequencies_impl`.
        self.peak_omega / T::TWO_PI * sample_rate / scale
    }

    /// Lowest and highest row frequency.
    fn frequency_range(&self, sample_rate: T) -> (T, T) {
        let mut min_scale = self.scales[0];
        let mut max_scale = self.scales[0];
        for &scale in self.scales.iter() {
            if scale < min_scale {
                min_scale = scale;
            }
            if scale > max_scale {
                max_scale = scale;
            }
        }
        (
            self.scale_frequency(max_scale, sample_rate),
            self.scale_frequency(min_scale, sample_rate),
        )
    }

    fn check_sample_rate(sample_rate: T) -> Result<(), ScaletError> {
        // Written so that NaN fails.
        let valid = sample_rate > T::zero() && sample_rate < T::INFINITY;
        if !valid {
            return Err(ScaletError::Generic(format!(
                "Sample rate must be positive and finite, but it was {}",
                sample_rate
            )));
        }
        Ok(())
    }
}

fn load_real<T: CwtSample>(dst: &mut [Complex<T>], input: &[T]) {
    for (dst, &src) in dst.iter_mut().zip(input) {
        *dst = Complex::new(src, T::zero());
    }
}

/// Phase advance from `from` to `to`, in `(-pi, pi]`.
#[inline(always)]
fn phase_advance<T: CwtSample>(to: Complex<T>, from: Complex<T>) -> T {
    let re = fmla(to.re, from.re, to.im * from.im);
    let im = fmla(to.im, from.re, -(to.re * from.im));
    im.atan2(re)
}

impl<T: CwtSample> CwtExecutor<T> for CommonCwtExecutor<T>
where
    f64: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    fn execute(&self, input: &[T]) -> Result<ScaletFrameMut<'_, Complex<T>>, ScaletError> {
        self.check_input_length(input.len())?;
        self.execute_owned(|dst| load_real(dst, input))
    }

    fn execute_with_scratch(
        &self,
        input: &[T],
        into_frame: &mut ScaletFrameMut<'_, Complex<T>>,
        scratch: &mut [Complex<T>],
    ) -> Result<(), ScaletError> {
        self.check_input_length(input.len())?;
        self.execute_impl(into_frame, scratch, |dst| load_real(dst, input))
    }

    fn execute_complex(
        &self,
        input: &[Complex<T>],
    ) -> Result<ScaletFrameMut<'_, Complex<T>>, ScaletError> {
        self.check_input_length(input.len())?;
        self.execute_owned(|dst| dst.copy_from_slice(input))
    }

    fn execute_complex_with_scratch(
        &self,
        input: &[Complex<T>],
        into: &mut ScaletFrameMut<'_, Complex<T>>,
        scratch: &mut [Complex<T>],
    ) -> Result<(), ScaletError> {
        self.check_input_length(input.len())?;
        self.execute_impl(into, scratch, |dst| dst.copy_from_slice(input))
    }

    fn synchrosqueeze(
        &self,
        cwt_frame: &ScaletFrame<'_, Complex<T>>,
        options: SynchrosqueezeOptions<T>,
    ) -> Result<ScaletFrameMut<'_, Complex<T>>, ScaletError> {
        let total_frame_size = isize::try_from(self.execution_length)
            .map_err(|_| ScaletError::PointerOverlow)?
            .checked_mul(
                isize::try_from(options.num_freq_bins).map_err(|_| ScaletError::PointerOverlow)?,
            )
            .ok_or(ScaletError::PointerOverlow)? as usize;
        let mut frame = ScaletFrameMut {
            data: BufferStoreMut::Owned(try_vec![Complex::zero(); total_frame_size]),
            height: options.num_freq_bins,
            width: self.execution_length,
        };
        self.synchrosqueeze_into(cwt_frame, &mut frame, options)?;
        Ok(frame)
    }

    fn synchrosqueeze_into(
        &self,
        cwt_frame: &ScaletFrame<'_, Complex<T>>,
        into: &mut ScaletFrameMut<'_, Complex<T>>,
        options: SynchrosqueezeOptions<T>,
    ) -> Result<(), ScaletError> {
        if self.execution_length != cwt_frame.width {
            return Err(ScaletError::InvalidFrame(
                format_args!(
                    "Frame width should be {}, but it is {}",
                    self.execution_length, cwt_frame.width
                )
                .to_string(),
            ));
        }
        cwt_frame.validate()?;
        if options.num_freq_bins == 0 {
            return Err(ScaletError::InvalidFrame(
                "The number of frequency bins must be at least 1".to_string(),
            ));
        }
        if into.height != options.num_freq_bins || into.width != self.execution_length {
            return Err(ScaletError::InvalidFrame(
                format_args!(
                    "Frame width should be {} and height {} but it was {}x{}",
                    self.execution_length, options.num_freq_bins, into.width, into.height
                )
                .to_string(),
            ));
        }
        into.validate()?;
        Self::check_sample_rate(options.sample_rate)?;
        let n = self.execution_length;
        if self.scales.len() != cwt_frame.height {
            return Err(ScaletError::InvalidFrame(
                format_args!(
                    "CWT frame height is expected to be {} but it was {}",
                    self.scales.len(),
                    cwt_frame.height
                )
                .to_string(),
            ));
        }

        let data = cwt_frame.data.as_ref();
        let sst_data = into.data.borrow_mut();
        sst_data.fill(Complex::zero());

        let (f_min, f_max) = self.frequency_range(options.sample_rate);
        let last_bin = options.num_freq_bins - 1;
        let log_span = (f_max / f_min).ln();
        // Bins are spaced evenly in log-frequency from `f_max` (bin 0) down to `f_min`.
        let bins_per_log: T = if last_bin > 0 && log_span > T::zero() {
            last_bin.as_() / log_span
        } else {
            T::zero()
        };
        // A phase advance per sample, in radians, to a frequency.
        let radians_to_frequency = options.sample_rate / T::TWO_PI;

        for (row, &weight) in data.chunks_exact(n).zip(self.weights.iter()) {
            // Phase advance from the previous sample to the current one, when it is already known.
            let mut known_advance: Option<T> = None;
            for (b, &w_ab) in row.iter().enumerate() {
                let backward_known = known_advance.take();

                let magnitude = fmla(w_ab.re, w_ab.re, w_ab.im * w_ab.im).sqrt();
                // Written so that NaN is skipped too.
                let significant = magnitude >= options.threshold && magnitude > T::zero();
                if !significant {
                    continue;
                }

                // Instantaneous frequency from the phase advance to both neighbors. Unlike a
                // finite difference of the coefficients, it is exact for a steady tone at any
                // frequency below Nyquist.
                let mut advance = T::zero();
                let mut steps = T::zero();
                if b > 0 {
                    advance += backward_known.unwrap_or_else(|| phase_advance(w_ab, row[b - 1]));
                    steps += T::one();
                }
                if b + 1 < n {
                    let forward = phase_advance(row[b + 1], w_ab);
                    known_advance = Some(forward);
                    advance += forward;
                    steps += T::one();
                }
                if steps == T::zero() {
                    // A single sample has no phase derivative.
                    continue;
                }
                let frequency = (advance / steps).abs() * radians_to_frequency;

                // Written so that NaN is skipped too.
                let in_range = frequency >= f_min && frequency <= f_max;
                if !in_range {
                    continue;
                }

                let bin = ((f_max / frequency).ln() * bins_per_log)
                    .round_to_usize()
                    .min(last_bin);

                let cell = &mut sst_data[bin * n + b];
                cell.re = fmla(w_ab.re, weight, cell.re);
                cell.im = fmla(w_ab.im, weight, cell.im);
            }
        }
        Ok(())
    }

    fn length(&self) -> usize {
        self.execution_length
    }

    fn view_scales(&self) -> &[T] {
        &self.scales
    }

    fn scratch_length(&self) -> usize {
        self.scratch_length
    }

    fn frequencies(&self, sample_rate: T) -> Result<Vec<T>, ScaletError> {
        Self::check_sample_rate(sample_rate)?;
        let mut frequencies = try_vec![T::zero(); self.scales.len()];
        for (dst, &scale) in frequencies.iter_mut().zip(self.scales.iter()) {
            *dst = self.scale_frequency(scale, sample_rate);
        }
        Ok(frequencies)
    }

    fn synchrosqueeze_frequencies(
        &self,
        sample_rate: T,
        num_freq_bins: usize,
    ) -> Result<Vec<T>, ScaletError> {
        Self::check_sample_rate(sample_rate)?;
        let mut frequencies = try_vec![T::zero(); num_freq_bins];
        if num_freq_bins == 0 {
            return Ok(frequencies);
        }
        let (f_min, f_max) = self.frequency_range(sample_rate);
        let last_bin = num_freq_bins - 1;
        let log_span = (f_max / f_min).ln();
        for (bin, dst) in frequencies.iter_mut().enumerate() {
            *dst = if last_bin == 0 {
                f_max
            } else if bin == last_bin {
                f_min
            } else {
                let fraction: T = bin.as_() / last_bin.as_();
                f_max * (-(log_span * fraction)).exp()
            };
        }
        Ok(frequencies)
    }
}
