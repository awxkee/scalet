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
//! Continuous wavelet transform (CWT) for `f32` and `f64` signals, computed with FFTs.
//!
//! A plan is created once for a signal length and then executed any number of times, from any
//! number of threads:
//!
//! ```
//! use scalet::{CwtOptions, Scalet};
//!
//! # fn main() -> Result<(), scalet::ScaletError> {
//! let signal: Vec<f32> = (0..512).map(|i| (i as f32 * 0.2).sin()).collect();
//! let cwt = Scalet::make_morlet_f32(signal.len(), CwtOptions::default())?;
//! let result = cwt.execute(&signal)?;
//! // One row per scale, one column per sample; rows go from the highest frequency down.
//! assert_eq!(result.width, signal.len());
//! assert_eq!(result.height, cwt.view_scales().len());
//! # Ok(())
//! # }
//! ```
//!
//! When the band of interest is known, compute only that band, optionally with padding so that
//! the two ends of the signal do not leak into each other:
//!
//! ```
//! use scalet::{CwtPadding, CwtScalesOptions, MorletWavelet, Scalet};
//! use std::sync::Arc;
//!
//! # fn main() -> Result<(), scalet::ScaletError> {
//! let sample_rate = 30.0;
//! let signal: Vec<f64> = (0..240).map(|i| (i as f64 * 0.25).sin()).collect();
//! let wavelet = Arc::new(MorletWavelet::<f64>::default());
//! // 0.5 to 4 Hz, 16 voices per octave.
//! let scales = Scalet::band_scales_f64(wavelet.clone(), sample_rate, 0.5, 4.0, 16)?;
//! let cwt = Scalet::make_cwt_with_scales_f64(
//!     wavelet,
//!     signal.len(),
//!     &scales,
//!     CwtScalesOptions {
//!         padding: CwtPadding::Zero,
//!         ..Default::default()
//!     },
//! )?;
//! let frequencies = cwt.frequencies(sample_rate)?; // Hz, one per row
//! let result = cwt.execute(&signal)?;
//! assert_eq!(result.height, frequencies.len());
//! # Ok(())
//! # }
//! ```
//!
//! The path a component traces through a transform, with its frequency, amplitude and phase at
//! every sample, is found by a [`RidgeExtractor`]; it accepts any map with one row per frequency.
//!
//! Conventions:
//!
//! - A scale is measured in samples; the row of scale `a` answers to the frequency
//!   `w_peak * sample_rate / (2 pi a)`, where `w_peak` is where the spectrum of the wavelet peaks.
//! - With L1 normalization (the default) a sinusoid of amplitude `A` gives
//!   `|W| = A |psi^(w_peak)| / 2` in the row of its frequency, `0.9414 A` for the Morlet wavelet;
//!   L2 multiplies the coefficients by `sqrt(a)`.
//! - Without padding the transform is circular. A wavelet at scale `a` reaches about `3 a` samples.
//! - A NaN or infinite sample makes the whole output non-finite; no error is returned for it.
#![allow(clippy::excessive_precision)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
#![cfg_attr(
    all(feature = "fcma", target_arch = "aarch64"),
    feature(stdarch_neon_fcma)
)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#[cfg(all(target_arch = "x86_64", feature = "avx"))]
mod avx;
mod complex_arith;
mod cwt_executor;
mod cwt_filter;
mod err;
mod factory;
mod freqs;
mod mla;
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
mod neon;
mod ridge;
mod sample;
mod scale_bounds;
mod scales;
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
mod sse;
#[cfg(all(target_arch = "wasm32", feature = "wasm"))]
mod wasm;
mod wavelets;

use crate::factory::{create_cwt, create_cwt_with_scales};
use crate::freqs::{band_scales_impl, frequencies_to_scales_impl, scale_to_frequencies_impl};
use crate::ridge::create_ridge_extractor;
pub use cwt_filter::CwtWavelet;
pub use err::ScaletError;
use num_complex::Complex;
pub use ridge::{
    Ridge, RidgeDistance, RidgeExtractor, RidgeHarmonic, RidgeInput, RidgeMap, RidgeOptions,
    RidgeReference, RidgeScratch,
};
use std::sync::Arc;
pub use wavelets::{CmhatWavelet, GaborWavelet, HhhatWavelet, MorletWavelet};

/// Configuration options for the Continuous Wavelet Transform (CWT) with an automatic scale range.
///
/// `CwtOptions` controls how scales are generated and how the resulting
/// wavelet coefficients are normalized. These parameters affect the
/// time–frequency resolution, redundancy, and amplitude interpretation
/// of the transform.
///
/// The automatic range depends on the wavelet only, not on the signal length: it is the range that
/// suits a 4096-sample signal. The smallest scales peak above the Nyquist frequency, and for a
/// short signal the largest scales peak below its first frequency bin. When the band of interest
/// is known, [`Scalet::band_scales_f32`] with [`Scalet::make_cwt_with_scales_f32`] (or their `f64`
/// versions) compute only the rows that are needed.
#[derive(Debug, Copy, Clone, Hash, Ord, PartialOrd, Eq, PartialEq)]
pub struct CwtOptions {
    /// Scale generation strategy.
    ///
    /// Determines how scales are distributed (e.g. logarithmic or linear)
    /// and how `nv` is interpreted.
    pub scale_type: ScaleType,
    /// Number of voices per octave **or** total number of scales. Must be at least 1.
    ///
    /// The exact meaning depends on `scale_type`:
    /// - For logarithmic scales, `nv` specifies the number of voices per octave.
    /// - For linear scales, `nv` specifies the total number of scales.
    ///
    /// Larger values increase frequency resolution and redundancy at the
    /// cost of higher computational complexity.
    pub nv: usize,
    /// Normalization of the coefficients, `true` (L1) by default.
    ///
    /// - L1 (`true`): `W(a, b) = (1 / a) sum x[n] conj(psi((n - b) / a))`. A sinusoid of amplitude
    ///   `A` gives `|W| = A |psi^(w_peak)| / 2` at the scale that matches its frequency, whatever
    ///   the scale; for the Morlet wavelet that is `0.9414 A`.
    /// - L2 (`false`): the L1 coefficients multiplied by `sqrt(a)`, so that every scaled wavelet
    ///   has the same energy.
    pub l1_norm: bool,
    /// Whether to compute the wavelet spectra once, when the plan is created (`false` by default).
    ///
    /// Caching saves repeated wavelet evaluations when a plan is reused. The cache holds at
    /// most `fft_length * number of scales` values. Built-in wavelets omit frequency ranges
    /// known to be exactly zero. Each retained bin stores one real number for wavelets that
    /// report [`CwtWavelet::is_real`] and one complex number otherwise.
    pub full_cache: bool,
}

impl Default for CwtOptions {
    fn default() -> Self {
        Self {
            nv: 32,
            scale_type: ScaleType::Log,
            l1_norm: true,
            full_cache: false,
        }
    }
}

/// How the signal is extended before the transform.
///
/// The transform is computed with FFTs and is therefore circular: without padding, a wavelet that
/// reaches past one end of the signal picks up the other end. The wavelet at scale `a` has an
/// envelope with a standard deviation of about `a` samples (exactly `a` for the Morlet wavelet), so
/// roughly `3 a` samples at each end are affected.
#[derive(Debug, Copy, Clone, Hash, Ord, PartialOrd, Eq, PartialEq, Default)]
pub enum CwtPadding {
    /// No padding: the signal is treated as periodic.
    #[default]
    None,
    /// The signal is extended with zeros to twice its length, half a length on each side.
    /// Coefficients near the ends decay, they are not contaminated by the opposite end.
    Zero,
    /// The signal is extended by its mirror image to twice its length, half a length on each
    /// side, with the edge sample repeated. The extended signal has no jump anywhere.
    Reflect,
}

/// Configuration of a transform with caller-provided scales, see
/// [`Scalet::make_cwt_with_scales_f32`].
#[derive(Debug, Copy, Clone, Hash, Ord, PartialOrd, Eq, PartialEq)]
pub struct CwtScalesOptions {
    /// Normalization of the coefficients, see [`CwtOptions::l1_norm`]. `true` by default.
    pub l1_norm: bool,
    /// Whether to compute the wavelet spectra once, when the plan is created, see
    /// [`CwtOptions::full_cache`]. `true` by default.
    pub full_cache: bool,
    /// How the signal is extended before the transform. [`CwtPadding::None`] by default.
    ///
    /// A padded plan transforms twice the signal length per scale and costs about twice as much;
    /// the output keeps the length of the signal.
    pub padding: CwtPadding,
}

impl Default for CwtScalesOptions {
    fn default() -> Self {
        Self {
            l1_norm: true,
            full_cache: true,
            padding: CwtPadding::None,
        }
    }
}

/// Parameters of [`CwtExecutor::synchrosqueeze`].
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct SynchrosqueezeOptions<T> {
    /// Sample rate of the signal; the output bins are frequencies in the same unit.
    pub sample_rate: T,
    /// Number of output frequency bins, at least 1.
    pub num_freq_bins: usize,
    /// Coefficients with a magnitude below this value are ignored. The magnitude is that of the
    /// coefficients as the plan normalizes them (L1 or L2).
    pub threshold: T,
    /// Not used: the weight of each scale is derived from the scales of the plan.
    /// Kept so that existing code keeps compiling.
    pub nv: usize,
}

/// Defines the core functionality for executing a Continuous Wavelet Transform (CWT).
///
/// Implementors of this trait handle the pre-calculation of wavelet filters
/// and the efficient execution of the CWT against an input signal.
///
/// With the optional `parallel` feature, large plans own a dedicated `novtb` thread pool.
/// [`execute`](Self::execute) and [`execute_complex`](Self::execute_complex) reuse its workers
/// across calls. Each worker uses its own scratch space. Methods taking caller-provided
/// scratch buffers always run on the calling thread.
pub trait CwtExecutor<T>
where
    [Complex<T>]: ToOwned<Owned = Vec<Complex<T>>>,
{
    /// Executes the Continuous Wavelet Transform on the input signal.
    ///
    /// The output is a 2D vector representing the drawing. Each inner `Vec<Complex<T>>`
    /// corresponds to the wavelet coefficients for one scale (row), containing coefficients
    /// across the time axis (columns).
    /// The resulting dimensions are: `[num_scales, input_length]`.
    fn execute(&self, input: &[T]) -> Result<ScaletFrameMut<'_, Complex<T>>, ScaletError>;
    /// Executes the Continuous Wavelet Transform using caller-provided buffers.
    ///
    /// This method performs no allocation (with the built-in wavelets; a custom wavelet in a plan
    /// without a cache allocates unless it implements
    /// [`CwtWavelet::make_scaled_wavelet_into`]) and allows the caller
    /// to reuse memory for performance-sensitive workloads.
    ///
    /// # Parameters
    /// - `input`: Real-valued time-domain signal.
    /// - `into_frame`: Preallocated output frame that will receive the coefficients.
    /// - `scratch`: Temporary working buffer. Must be at least
    ///   [`Self::scratch_length`] elements long.
    fn execute_with_scratch(
        &self,
        input: &[T],
        into_frame: &mut ScaletFrameMut<'_, Complex<T>>,
        scratch: &mut [Complex<T>],
    ) -> Result<(), ScaletError>;
    /// Executes the Continuous Wavelet Transform on a **complex-valued** input signal.
    ///
    /// This method allows direct analysis of analytic signals or signals that
    /// have already been transformed into the complex domain.
    ///
    /// # Parameters
    /// - `input`: Complex-valued time-domain signal to be analyzed.
    ///
    /// # Returns
    /// A two-dimensional vector representing the **drawing**, with the same
    /// layout and interpretation as [`execute`](Self::execute).
    ///
    /// # Errors
    /// Returns `ScaletError` if the input length is incompatible with the
    /// executor configuration or if an internal FFT operation fails.
    fn execute_complex(
        &self,
        input: &[Complex<T>],
    ) -> Result<ScaletFrameMut<'_, Complex<T>>, ScaletError>;
    /// Executes the Continuous Wavelet Transform on a complex-valued signal
    /// using caller-provided buffers.
    ///
    /// This variant avoids internal allocations and is intended for
    /// high-performance or real-time scenarios.
    ///
    /// # Parameters
    /// - `input`: Complex-valued time-domain signal.
    /// - `into`: Preallocated output frame that will receive the coefficients.
    /// - `scratch`: Temporary working buffer. Must be at least
    ///   [`Self::scratch_length`] elements long.
    fn execute_complex_with_scratch(
        &self,
        input: &[Complex<T>],
        into: &mut ScaletFrameMut<'_, Complex<T>>,
        scratch: &mut [Complex<T>],
    ) -> Result<(), ScaletError>;

    /// Synchrosqueezes a transform computed by this executor: every coefficient is moved to the
    /// bin of its instantaneous frequency, which sharpens the picture along the frequency axis.
    ///
    /// The instantaneous frequency is the phase advance per sample between a coefficient and its
    /// neighbors in time; it is exact for a steady tone at any frequency below Nyquist.
    /// Coefficients are summed with the weight `da / a` of their scale (and `a^(-1/2)` more for
    /// L2-normalized plans), so the sum over all bins at one instant approximates
    /// `integral W(a, b) da / a`, which is the analytic signal times a constant of the wavelet.
    ///
    /// The result has `options.num_freq_bins` rows and [`length`](Self::length) columns. Rows are
    /// spaced evenly in log-frequency from the highest row frequency of the plan (row 0) down to
    /// the lowest one; [`synchrosqueeze_frequencies`](Self::synchrosqueeze_frequencies) returns
    /// them. Coefficients whose instantaneous frequency falls outside that range are dropped.
    fn synchrosqueeze(
        &self,
        cwt_frame: &ScaletFrame<'_, Complex<T>>,
        options: SynchrosqueezeOptions<T>,
    ) -> Result<ScaletFrameMut<'_, Complex<T>>, ScaletError>;

    /// [`synchrosqueeze`](Self::synchrosqueeze) into a caller-provided frame of
    /// `options.num_freq_bins` rows and [`length`](Self::length) columns.
    /// The previous content of the frame is overwritten.
    fn synchrosqueeze_into(
        &self,
        cwt_frame: &ScaletFrame<'_, Complex<T>>,
        into: &mut ScaletFrameMut<'_, Complex<T>>,
        options: SynchrosqueezeOptions<T>,
    ) -> Result<(), ScaletError>;

    /// Center frequency of each row of [`synchrosqueeze`](Self::synchrosqueeze) for the given
    /// sample rate and number of bins, highest first.
    ///
    /// Executors created by [`Scalet`] implement it; the provided implementation, which exists so
    /// that adding this method did not break other implementors of the trait, returns an error.
    fn synchrosqueeze_frequencies(
        &self,
        sample_rate: T,
        num_freq_bins: usize,
    ) -> Result<Vec<T>, ScaletError> {
        let _ = (sample_rate, num_freq_bins);
        Err(ScaletError::Generic(
            "This executor does not report synchrosqueezing frequencies".to_string(),
        ))
    }

    /// Frequency of each row of the transform for the given sample rate, in the order of
    /// [`view_scales`](Self::view_scales): `w_peak * sample_rate / (2 pi * scale)`, where `w_peak`
    /// is where the spectrum of the wavelet peaks.
    ///
    /// A sinusoid of that frequency gives the largest coefficients in that row. Values above
    /// `sample_rate / 2` mean that the wavelet of the row peaks beyond the Nyquist frequency.
    ///
    /// Executors created by [`Scalet`] implement it; the provided implementation, which exists so
    /// that adding this method did not break other implementors of the trait, returns an error.
    fn frequencies(&self, sample_rate: T) -> Result<Vec<T>, ScaletError> {
        let _ = sample_rate;
        Err(ScaletError::Generic(
            "This executor does not report row frequencies".to_string(),
        ))
    }

    /// Returns the expected length of the input signal this executor was built for.
    ///
    /// This is typically used to pre-calculate necessary internal parameters or
    /// check against the input signal length during `execute`.
    fn length(&self) -> usize;
    /// Provides a zero-copy view of the scale values used for this CWT instance.
    ///
    /// These values represent the dilation parameter 'a' for each step in the transform,
    /// and they are inversely proportional to the pseudo-frequency. A scale is measured in
    /// samples: the wavelet at scale `a` is the mother wavelet stretched `a` times.
    ///
    /// # Returns
    ///
    /// An immutable slice (`&[T]`) containing the pre-calculated scale values.
    fn view_scales(&self) -> &[T];
    /// Returns the required scratch buffer length for `_with_scratch` methods.
    ///
    /// The caller must allocate a scratch slice of at least this size
    /// before invoking `execute_with_scratch` or
    /// `execute_complex_with_scratch`. Besides the FFT scratch it holds the signal spectrum
    /// and, depending on the plan, one padded row and one wavelet.
    fn scratch_length(&self) -> usize;
}

/// The main entry point for constructing CWT executors.
///
/// `Scalet` provides convenient factory methods for creating pre-configured CWT executors,
/// handling the initialization of the chosen wavelet (e.g., Morlet) and the scale generation.
pub struct Scalet {}

impl Scalet {
    /// Creates a CWT executor configured for single-precision floating-point numbers (`f32`)
    /// using the default **Morlet Wavelet**.
    ///
    /// The resulting `CwtExecutor` is wrapped in an `Arc` for thread-safe sharing and
    /// object-safe dynamic dispatch.
    ///
    /// # Arguments
    ///
    /// * `length` - The expected length of the signal the executor will process.
    ///
    /// # Returns
    ///
    /// A `Result` containing an `Arc<dyn CwtExecutor<f32>>` or a `ScaletError`.
    pub fn make_morlet_f32(
        length: usize,
        options: CwtOptions,
    ) -> Result<Arc<dyn CwtExecutor<f32> + Send + Sync>, ScaletError> {
        create_cwt(
            Arc::new(MorletWavelet::default()),
            length,
            options.scale_type,
            options,
        )
    }

    /// Creates a CWT executor configured for double-precision floating-point numbers (`f64`)
    /// using the default **Morlet Wavelet**.
    ///
    /// This is suitable for applications requiring higher precision. See `make_morlet_f32`
    /// for argument details.
    ///
    /// # Arguments
    ///
    /// * `length` - The expected length of the signal the executor will process.
    ///
    /// # Returns
    ///
    /// A `Result` containing an `Arc<dyn CwtExecutor<f64>>` or a `ScaletError`.
    pub fn make_morlet_f64(
        length: usize,
        options: CwtOptions,
    ) -> Result<Arc<dyn CwtExecutor<f64> + Send + Sync>, ScaletError> {
        create_cwt(
            Arc::new(MorletWavelet::default()),
            length,
            options.scale_type,
            options,
        )
    }

    /// Creates a CWT executor for **single-precision (`f32`)** using a custom wavelet.
    ///
    /// # Arguments
    ///
    /// * `wavelet` – A reference-counted, thread-safe wavelet implementing `CwtWavelet<f32>`.
    /// * `length` – The expected length of the signal the executor will process.
    /// * `options` – CWT configuration parameters controlling scales, voices, and normalization.
    ///
    /// # Returns
    ///
    /// A `Result` containing an `Arc<dyn CwtExecutor<f32> + Send + Sync>` on success,
    /// or a `ScaletError` if creation fails.
    pub fn make_cwt_f32(
        wavelet: Arc<dyn CwtWavelet<f32> + Send + Sync>,
        length: usize,
        options: CwtOptions,
    ) -> Result<Arc<dyn CwtExecutor<f32> + Send + Sync>, ScaletError> {
        create_cwt(wavelet, length, options.scale_type, options)
    }

    /// Creates a CWT executor for **double-precision (`f64`)** using a custom wavelet.
    ///
    /// # Arguments
    ///
    /// * `wavelet` – A reference-counted, thread-safe wavelet implementing `CwtWavelet<f64>`.
    /// * `length` – The expected length of the signal the executor will process.
    /// * `options` – CWT configuration parameters controlling scales, voices, and normalization.
    ///
    /// # Returns
    ///
    /// A `Result` containing an `Arc<dyn CwtExecutor<f64> + Send + Sync>` on success,
    /// or a `ScaletError` if creation fails.
    pub fn make_cwt_f64(
        wavelet: Arc<dyn CwtWavelet<f64> + Send + Sync>,
        length: usize,
        options: CwtOptions,
    ) -> Result<Arc<dyn CwtExecutor<f64> + Send + Sync>, ScaletError> {
        create_cwt(wavelet, length, options.scale_type, options)
    }

    /// Creates a CWT executor for **single-precision (`f32`)** that computes exactly the given
    /// scales, in the given order.
    ///
    /// Scales are measured in samples and must be positive and finite.
    /// [`Scalet::band_scales_f32`] and [`Scalet::frequencies_to_scales_f32`] produce them from
    /// frequencies. Computing only the rows that are needed is the largest saving available: the
    /// cost of a transform is proportional to the number of scales.
    ///
    /// # Arguments
    ///
    /// * `wavelet` – A reference-counted, thread-safe wavelet implementing `CwtWavelet<f32>`.
    /// * `length` – The expected length of the signal the executor will process.
    /// * `scales` – The scales to compute, one output row each.
    /// * `options` – Normalization, caching and padding.
    pub fn make_cwt_with_scales_f32(
        wavelet: Arc<dyn CwtWavelet<f32> + Send + Sync>,
        length: usize,
        scales: &[f32],
        options: CwtScalesOptions,
    ) -> Result<Arc<dyn CwtExecutor<f32> + Send + Sync>, ScaletError> {
        create_cwt_with_scales(
            wavelet,
            length,
            scales,
            options.l1_norm,
            options.full_cache,
            options.padding,
        )
    }

    /// Creates a CWT executor for **double-precision (`f64`)** that computes exactly the given
    /// scales, in the given order. See [`Scalet::make_cwt_with_scales_f32`].
    pub fn make_cwt_with_scales_f64(
        wavelet: Arc<dyn CwtWavelet<f64> + Send + Sync>,
        length: usize,
        scales: &[f64],
        options: CwtScalesOptions,
    ) -> Result<Arc<dyn CwtExecutor<f64> + Send + Sync>, ScaletError> {
        create_cwt_with_scales(
            wavelet,
            length,
            scales,
            options.l1_norm,
            options.full_cache,
            options.padding,
        )
    }

    /// Log-spaced scales with `nv` voices per octave that cover the band from `min_frequency` to
    /// `max_frequency` (f32 version).
    ///
    /// The first scale is the one of `max_frequency`, and each next scale is `2^(1 / nv)` times
    /// larger, down to the first row at or just below `min_frequency` (a row that would start
    /// less than a ten-thousandth of a voice inside the band is not added). Frequencies are in the
    /// unit of `sampling_frequency`, and `max_frequency` must not exceed half of it.
    pub fn band_scales_f32(
        wavelet: Arc<dyn CwtWavelet<f32> + Send + Sync>,
        sampling_frequency: f32,
        min_frequency: f32,
        max_frequency: f32,
        nv: usize,
    ) -> Result<Vec<f32>, ScaletError> {
        band_scales_impl(
            wavelet,
            sampling_frequency,
            min_frequency,
            max_frequency,
            nv,
        )
    }

    /// Log-spaced scales with `nv` voices per octave that cover the band from `min_frequency` to
    /// `max_frequency` (f64 version). See [`Scalet::band_scales_f32`].
    pub fn band_scales_f64(
        wavelet: Arc<dyn CwtWavelet<f64> + Send + Sync>,
        sampling_frequency: f64,
        min_frequency: f64,
        max_frequency: f64,
        nv: usize,
    ) -> Result<Vec<f64>, ScaletError> {
        band_scales_impl(
            wavelet,
            sampling_frequency,
            min_frequency,
            max_frequency,
            nv,
        )
    }

    /// Converts frequencies to the wavelet scales whose spectral peak is at those frequencies
    /// (f32 version): `scale = w_peak * sampling_frequency / (2 pi * frequency)`.
    ///
    /// The inverse of [`Scalet::scales_to_frequencies_f32`].
    pub fn frequencies_to_scales_f32(
        wavelet: Arc<dyn CwtWavelet<f32> + Send + Sync>,
        frequencies: &[f32],
        sampling_frequency: f32,
    ) -> Result<Vec<f32>, ScaletError> {
        frequencies_to_scales_impl(wavelet, frequencies, sampling_frequency)
    }

    /// Converts frequencies to wavelet scales (f64 version).
    /// See [`Scalet::frequencies_to_scales_f32`].
    pub fn frequencies_to_scales_f64(
        wavelet: Arc<dyn CwtWavelet<f64> + Send + Sync>,
        frequencies: &[f64],
        sampling_frequency: f64,
    ) -> Result<Vec<f64>, ScaletError> {
        frequencies_to_scales_impl(wavelet, frequencies, sampling_frequency)
    }

    /// Converts wavelet scales to corresponding frequencies (f32 version).
    ///
    /// The frequency of a scale is where the spectrum of the scaled wavelet peaks:
    /// `w_peak * sampling_frequency / (2 pi * scale)`. It does not depend on the signal length.
    /// [`CwtExecutor::frequencies`] returns the same values for the scales of a plan.
    ///
    /// # Arguments
    ///
    /// * `wavelet` - An `Arc` to a type implementing `CwtWavelet<f32>`; its spectral peak is located numerically.
    /// * `scales` - Slice of wavelet scales. Smaller scales correspond to higher frequencies.
    /// * `filter_length` - Not used. Earlier versions rounded every frequency to a bin of an FFT
    ///   of this length.
    /// * `sampling_frequency` - Sampling frequency of the original signal.
    ///
    /// # Returns
    ///
    /// Returns a `Result` containing a `Vec<f32>` of frequencies corresponding to the input scales,
    /// or a `ScaletError` if the computation fails.
    ///
    /// # Behavior
    ///
    /// The output frequencies are in **natural order**, meaning that if `scales` are provided in
    /// **ascending order**, the resulting frequencies will be in **descending order** (high → low),
    /// because frequency is inversely proportional to scale.
    pub fn scales_to_frequencies_f32(
        wavelet: Arc<dyn CwtWavelet<f32> + Send + Sync>,
        scales: &[f32],
        filter_length: usize,
        sampling_frequency: f32,
    ) -> Result<Vec<f32>, ScaletError> {
        let _ = filter_length;
        scale_to_frequencies_impl(wavelet, scales, sampling_frequency)
    }

    /// Converts wavelet scales to corresponding frequencies (f64 version).
    ///
    /// Same behavior and parameters as [`Scalet::scales_to_frequencies_f32`], but for `f64` data.
    pub fn scales_to_frequencies_f64(
        wavelet: Arc<dyn CwtWavelet<f64> + Send + Sync>,
        scales: &[f64],
        filter_length: usize,
        sampling_frequency: f64,
    ) -> Result<Vec<f64>, ScaletError> {
        let _ = filter_length;
        scale_to_frequencies_impl(wavelet, scales, sampling_frequency)
    }

    /// Creates a ridge extractor for **single-precision (`f32`)** maps with one row per given
    /// frequency. See [`RidgeExtractor`] for what it computes.
    ///
    /// # Arguments
    ///
    /// * `frequencies` – The frequency of each row of the maps that will be given to the
    ///   extractor, in any unit. They must be finite and strictly increasing or strictly
    ///   decreasing, and positive when distances are measured in octaves.
    ///   [`CwtExecutor::frequencies`] returns them for a transform and
    ///   [`CwtExecutor::synchrosqueeze_frequencies`] for a synchrosqueezed one.
    /// * `options` – Jump penalty, number of ridges, harmonic template, band.
    ///
    /// # Errors
    ///
    /// [`ScaletError::ZeroBaseSized`] without frequencies, [`ScaletError::InvalidFrequencyAxis`]
    /// for an unusable axis, [`ScaletError::ZeroRidges`] and
    /// [`ScaletError::InvalidRidgeOption`] for options out of range, the latter also when no row
    /// lies inside the band.
    pub fn make_ridge_extractor_f32(
        frequencies: &[f32],
        options: RidgeOptions<f32>,
    ) -> Result<Arc<dyn RidgeExtractor<f32> + Send + Sync>, ScaletError> {
        create_ridge_extractor(frequencies, options)
    }

    /// Creates a ridge extractor for **double-precision (`f64`)** maps with one row per given
    /// frequency. See [`Scalet::make_ridge_extractor_f32`].
    pub fn make_ridge_extractor_f64(
        frequencies: &[f64],
        options: RidgeOptions<f64>,
    ) -> Result<Arc<dyn RidgeExtractor<f64> + Send + Sync>, ScaletError> {
        create_ridge_extractor(frequencies, options)
    }
}

/// Specifies how the wavelet scales are distributed in a Continuous Wavelet Transform (CWT).
///
/// The choice of `ScaleType` affects the time–frequency resolution of the transform
/// and how the `nv` parameter in `CwtOptions` is interpreted.
#[derive(Debug, Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Hash)]
pub enum ScaleType {
    /// **Logarithmic spacing (Geometric):** Scales are spaced by powers of two (octaves).
    /// This is the standard choice for multi-resolution analysis, providing better frequency
    /// resolution at lower frequencies. The `nv` parameter represents the **voices per octave**.
    Log,
    /// **Linear spacing (Uniform):** Scales are spaced with a constant step size.
    /// This is typically used for narrowband analysis where a uniform resolution in the
    /// scale parameter is desired. The `nv` parameter represents the **total number of scales**,
    /// evenly spaced from the smallest to the largest automatic scale, both included.
    Linear,
}

pub struct ScaletFrameMut<'a, T>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    pub data: BufferStoreMut<'a, T>,
    pub width: usize,
    pub height: usize,
}

pub struct ScaletFrame<'a, T>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    pub data: std::borrow::Cow<'a, [T]>,
    pub width: usize,
    pub height: usize,
}

impl<'a, T> ScaletFrameMut<'a, T>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    pub fn validate(&self) -> Result<(), ScaletError> {
        let total_size = isize::try_from(self.width)
            .map_err(|_| ScaletError::PointerOverlow)?
            .checked_mul(isize::try_from(self.height).map_err(|_| ScaletError::PointerOverlow)?)
            .ok_or(ScaletError::PointerOverlow)?;

        _ = total_size
            .checked_mul(size_of::<T>() as isize)
            .ok_or(ScaletError::PointerOverlow)? as usize;
        if self.data.borrow().len() != total_size as usize {
            return Err(ScaletError::InvalidFrame(
                format_args!(
                    "Invalid frame size, expected {} but it was {}",
                    total_size,
                    self.data.borrow().len()
                )
                .to_string(),
            ));
        }
        Ok(())
    }

    pub fn as_ref(&'a self) -> ScaletFrame<'a, T>
    where
        T: Clone,
    {
        ScaletFrame {
            data: std::borrow::Cow::Borrowed(self.data.borrow()),
            width: self.width,
            height: self.height,
        }
    }

    /// Turns the frame into a read-only one without copying its data.
    pub fn into_ref(self) -> ScaletFrame<'a, T>
    where
        T: Clone,
        <[T] as ToOwned>::Owned: From<Vec<T>>,
    {
        let data = match self.data {
            BufferStoreMut::Owned(owned) => std::borrow::Cow::Owned(owned),
            BufferStoreMut::Borrowed(borrowed) => std::borrow::Cow::Borrowed(&*borrowed),
        };
        ScaletFrame {
            data,
            width: self.width,
            height: self.height,
        }
    }

    pub fn matches(&self, other: &ScaletFrame<'_, T>) -> Result<(), ScaletError> {
        if self.width == other.width && self.height == other.height {
            Ok(())
        } else {
            Err(ScaletError::DimensionMismatch {
                expected: (self.width, self.height),
                got: (other.width, other.height),
            })
        }
    }

    pub fn matches_transposed(&self, other: &ScaletFrame<'_, T>) -> Result<(), ScaletError> {
        if self.width == other.height && self.height == other.width {
            Ok(())
        } else {
            Err(ScaletError::DimensionMismatch {
                expected: (self.width, self.height),
                got: (other.width, other.height),
            })
        }
    }
}

impl<'a, T> ScaletFrame<'a, T>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    pub fn validate(&self) -> Result<(), ScaletError> {
        let total_size = isize::try_from(self.width)
            .map_err(|_| ScaletError::PointerOverlow)?
            .checked_mul(isize::try_from(self.height).map_err(|_| ScaletError::PointerOverlow)?)
            .ok_or(ScaletError::PointerOverlow)?;

        _ = total_size
            .checked_mul(size_of::<T>() as isize)
            .ok_or(ScaletError::PointerOverlow)? as usize;
        if self.data.as_ref().len() != total_size as usize {
            return Err(ScaletError::InvalidFrame(
                format_args!(
                    "Invalid frame size, expected {} but it was {}",
                    total_size,
                    self.data.as_ref().len()
                )
                .to_string(),
            ));
        }
        Ok(())
    }

    pub fn matches(&self, other: &ScaletFrameMut<'_, T>) -> Result<(), ScaletError> {
        if self.width == other.width && self.height == other.height {
            Ok(())
        } else {
            Err(ScaletError::DimensionMismatch {
                expected: (self.width, self.height),
                got: (other.width, other.height),
            })
        }
    }

    pub fn matches_transposed(&self, other: &ScaletFrameMut<'_, T>) -> Result<(), ScaletError> {
        if self.width == other.height && self.height == other.width {
            Ok(())
        } else {
            Err(ScaletError::DimensionMismatch {
                expected: (self.width, self.height),
                got: (other.width, other.height),
            })
        }
    }
}

/// Shared storage type
pub enum BufferStoreMut<'a, T> {
    Borrowed(&'a mut [T]),
    Owned(Vec<T>),
}

impl<T> BufferStoreMut<'_, T> {
    #[allow(clippy::should_implement_trait)]
    pub fn borrow(&self) -> &[T] {
        match self {
            Self::Borrowed(p_ref) => p_ref,
            Self::Owned(vec) => vec,
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn borrow_mut(&mut self) -> &mut [T] {
        match self {
            Self::Borrowed(p_ref) => p_ref,
            Self::Owned(vec) => vec,
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[cfg(test)]
macro_rules! platform_test {
    ($(#[$meta:meta])* fn $name:ident() $body:block) => {
        #[wasm_bindgen_test::wasm_bindgen_test]
        $(#[$meta])*
        fn $name() $body
    };
}

#[cfg(not(target_arch = "wasm32"))]
#[cfg(test)]
macro_rules! platform_test {
    ($(#[$meta:meta])* fn $name:ident() $body:block) => {
        #[test]
        $(#[$meta])*
        fn $name() $body
    };
}

#[cfg(test)]
mod cwt_tests {
    use super::*;
    use num_complex::Complex;
    use std::f32::consts::PI as PI32;
    use std::f64::consts::PI as PI64;
    use std::sync::Arc;

    #[cfg(target_arch = "wasm32")]
    wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_node_experimental);

    // ------------------------------------------------------------------ //
    // Helpers                                                              //
    // ------------------------------------------------------------------ //

    fn sine_f32(freq: f32, sample_rate: f32, length: usize) -> Vec<f32> {
        (0..length)
            .map(|i| (2.0 * PI32 * freq * i as f32 / sample_rate).sin())
            .collect()
    }

    fn sine_f64(freq: f64, sample_rate: f64, length: usize) -> Vec<f64> {
        (0..length)
            .map(|i| (2.0 * PI64 * freq * i as f64 / sample_rate).sin())
            .collect()
    }

    fn complex_sine_f32(freq: f32, sample_rate: f32, length: usize) -> Vec<Complex<f32>> {
        (0..length)
            .map(|i| {
                let phase = 2.0 * PI32 * freq * i as f32 / sample_rate;
                Complex::new(phase.cos(), phase.sin())
            })
            .collect()
    }

    fn energy(frame: &ScaletFrameMut<'_, Complex<f32>>) -> Vec<f32> {
        let data = frame.data.borrow();
        let w = frame.width;
        (0..frame.height)
            .map(|row| {
                data[row * w..(row + 1) * w]
                    .iter()
                    .map(|c| c.norm_sqr())
                    .sum::<f32>()
            })
            .collect()
    }

    fn energy_f64(frame: &ScaletFrameMut<'_, Complex<f64>>) -> Vec<f64> {
        let data = frame.data.borrow();
        let w = frame.width;
        (0..frame.height)
            .map(|row| {
                data[row * w..(row + 1) * w]
                    .iter()
                    .map(|c| c.norm_sqr())
                    .sum::<f64>()
            })
            .collect()
    }

    fn peak_scale_index(energies: &[f32]) -> usize {
        energies
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn default_opts() -> CwtOptions {
        CwtOptions {
            nv: 16,
            scale_type: ScaleType::Log,
            l1_norm: true,
            full_cache: false,
        }
    }

    // ------------------------------------------------------------------ //
    // Basic construction                                                   //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_make_morlet_f32_succeeds() {
            let result = Scalet::make_morlet_f32(256, default_opts());
            assert!(result.is_ok(), "make_morlet_f32 should succeed");
        }
    }

    platform_test! {
        fn test_make_morlet_f64_succeeds() {
            let result = Scalet::make_morlet_f64(256, default_opts());
            assert!(result.is_ok(), "make_morlet_f64 should succeed");
        }
    }

    platform_test! {
        fn test_reported_length_matches_input() {
            let n = 512;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            assert_eq!(cwt.length(), n);
        }
    }

    platform_test! {
        fn test_scales_nonempty() {
            let cwt = Scalet::make_morlet_f32(256, default_opts()).unwrap();
            assert!(!cwt.view_scales().is_empty(), "scales should be non-empty");
        }
    }

    platform_test! {
        fn test_scales_all_positive() {
            let cwt = Scalet::make_morlet_f32(256, default_opts()).unwrap();
            assert!(
                cwt.view_scales().iter().all(|&s| s > 0.0),
                "all scales must be positive"
            );
        }
    }

    // ------------------------------------------------------------------ //
    // Output shape                                                         //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_output_width_equals_input_length() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = sine_f32(10.0, 256.0, n);
            let frame = cwt.execute(&signal).unwrap();
            assert_eq!(frame.width, n, "output width must equal signal length");
        }
    }

    platform_test! {
        fn test_output_height_equals_num_scales() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = sine_f32(10.0, 256.0, n);
            let frame = cwt.execute(&signal).unwrap();
            assert_eq!(
                frame.height,
                cwt.view_scales().len(),
                "output height must equal number of scales"
            );
        }
    }

    platform_test! {
        fn test_output_data_length_is_width_times_height() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = sine_f32(10.0, 256.0, n);
            let frame = cwt.execute(&signal).unwrap();
            assert_eq!(
                frame.data.borrow().len(),
                frame.width * frame.height,
                "data buffer size must be width*height"
            );
        }
    }

    platform_test! {
        fn test_frame_validates_ok() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = sine_f32(10.0, 256.0, n);
            let frame = cwt.execute(&signal).unwrap();
            assert!(frame.validate().is_ok(), "frame.validate() must pass");
        }
    }

    // ------------------------------------------------------------------ //
    // Zero signal                                                          //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_zero_signal_produces_near_zero_output_f32() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = vec![0.0f32; n];
            let frame = cwt.execute(&signal).unwrap();
            let max_amp = frame
                .data
                .borrow()
                .iter()
                .map(|c| c.norm())
                .fold(0.0f32, f32::max);
            assert!(
                max_amp < 1e-6,
                "zero input should produce near-zero output, got {max_amp}"
            );
        }
    }

    platform_test! {
        fn test_zero_signal_produces_near_zero_output_f64() {
            let n = 256;
            let cwt = Scalet::make_morlet_f64(n, default_opts()).unwrap();
            let signal = vec![0.0f64; n];
            let frame = cwt.execute(&signal).unwrap();
            let max_amp = frame
                .data
                .borrow()
                .iter()
                .map(|c| c.norm())
                .fold(0.0f64, f64::max);
            assert!(max_amp < 1e-12, "zero f64 input should give ~zero output");
        }
    }

    // ------------------------------------------------------------------ //
    // Frequency localisation                                               //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_peak_energy_at_correct_frequency() {
            let n = 512;
            let sample_rate = 512.0f32;
            let target_freq = 32.0f32;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = sine_f32(target_freq, sample_rate, n);
            let frame = cwt.execute(&signal).unwrap();
            let energies = energy(&frame);
            let peak_idx = peak_scale_index(&energies);

            let scales = cwt.view_scales().to_vec();
            let freqs = Scalet::scales_to_frequencies_f32(
                Arc::new(MorletWavelet::default()),
                &scales,
                n,
                sample_rate,
            )
            .unwrap();

            let peak_freq = freqs[peak_idx];
            let ratio = (peak_freq - target_freq).abs() / target_freq;
            assert!(
                ratio < 0.25,
                "peak frequency {peak_freq:.2} Hz should be within 25% of {target_freq} Hz"
            );
        }
    }

    platform_test! {
        fn test_two_frequencies_produce_two_peaks() {
            let n = 512;
            let sample_rate = 512.0f32;
            let (f1, f2) = (16.0f32, 64.0f32);
            let signal: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f32 / sample_rate;
                    (2.0 * PI32 * f1 * t).sin() + (2.0 * PI32 * f2 * t).sin()
                })
                .collect();

            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let frame = cwt.execute(&signal).unwrap();
            let energies = energy(&frame);

            let mut sorted: Vec<(usize, f32)> = energies.iter().cloned().enumerate().collect();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

            let peak1 = sorted[0].0;
            let peak2 = sorted
                .iter()
                .find(|&&(idx, _)| idx.abs_diff(peak1) > 2)
                .map(|&(idx, _)| idx);

            assert!(
                peak2.is_some(),
                "expected two separated energy peaks for two-frequency input"
            );
        }
    }

    // ------------------------------------------------------------------ //
    // Linearity                                                            //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_linearity_f32() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let s1 = sine_f32(10.0, 256.0, n);
            let s2 = sine_f32(30.0, 256.0, n);
            let sum: Vec<f32> = s1.iter().zip(s2.iter()).map(|(a, b)| a + b).collect();

            let f1 = cwt.execute(&s1).unwrap();
            let f2 = cwt.execute(&s2).unwrap();
            let fsum = cwt.execute(&sum).unwrap();

            let d1 = f1.data.borrow();
            let d2 = f2.data.borrow();
            let ds = fsum.data.borrow();

            let max_err = d1
                .iter()
                .zip(d2.iter())
                .zip(ds.iter())
                .map(|((a, b), s)| ((*a + *b) - *s).norm())
                .fold(0.0f32, f32::max);

            assert!(max_err < 1e-4, "CWT must be linear: max deviation was {max_err}");
        }
    }

    // ------------------------------------------------------------------ //
    // Scaling                                                              //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_double_amplitude_doubles_output_f32() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let s = sine_f32(20.0, 256.0, n);
            let s2: Vec<f32> = s.iter().map(|x| x * 2.0).collect();

            let f1 = cwt.execute(&s).unwrap();
            let f2 = cwt.execute(&s2).unwrap();

            let norm1: f32 = f1.data.borrow().iter().map(|c| c.norm()).sum();
            let norm2: f32 = f2.data.borrow().iter().map(|c| c.norm()).sum();

            let ratio = norm2 / norm1;
            assert!(
                (ratio - 2.0).abs() < 0.1,
                "doubling amplitude should double CWT magnitude, got ratio {ratio:.3}"
            );
        }
    }

    // ------------------------------------------------------------------ //
    // Complex input                                                        //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_execute_complex_returns_correct_shape() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = complex_sine_f32(20.0, 256.0, n);
            let frame = cwt.execute_complex(&signal).unwrap();
            assert_eq!(frame.width, n);
            assert_eq!(frame.height, cwt.view_scales().len());
        }
    }

    platform_test! {
        fn test_execute_complex_zero_input() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = vec![Complex::new(0.0f32, 0.0); n];
            let frame = cwt.execute_complex(&signal).unwrap();
            let max_amp = frame
                .data
                .borrow()
                .iter()
                .map(|c| c.norm())
                .fold(0.0f32, f32::max);
            assert!(max_amp < 1e-6);
        }
    }

    // ------------------------------------------------------------------ //
    // Scratch buffer API                                                   //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_execute_with_scratch_matches_execute() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = sine_f32(20.0, 256.0, n);
            let ref_frame = cwt.execute(&signal).unwrap();

            let num_scales = cwt.view_scales().len();
            let mut out_data = vec![Complex::new(0.0f32, 0.0); n * num_scales];
            let mut scratch = vec![Complex::new(0.0f32, 0.0); cwt.scratch_length()];
            let mut frame = ScaletFrameMut {
                data: BufferStoreMut::Borrowed(out_data.as_mut_slice()),
                width: n,
                height: num_scales,
            };

            cwt.execute_with_scratch(&signal, &mut frame, &mut scratch).unwrap();

            let max_err = ref_frame
                .data
                .borrow()
                .iter()
                .zip(frame.data.borrow().iter())
                .map(|(a, b)| (a - b).norm())
                .fold(0.0f32, f32::max);

            assert!(max_err < 1e-5, "scratch API must match execute(), max diff: {max_err}");
        }
    }

    platform_test! {
        fn test_execute_complex_with_scratch_matches_execute_complex() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = complex_sine_f32(20.0, 256.0, n);
            let ref_frame = cwt.execute_complex(&signal).unwrap();

            let num_scales = cwt.view_scales().len();
            let mut out_data = vec![Complex::new(0.0f32, 0.0); n * num_scales];
            let mut scratch = vec![Complex::new(0.0f32, 0.0); cwt.scratch_length()];
            let mut frame = ScaletFrameMut {
                data: BufferStoreMut::Borrowed(out_data.as_mut_slice()),
                width: n,
                height: num_scales,
            };

            cwt.execute_complex_with_scratch(&signal, &mut frame, &mut scratch).unwrap();

            let max_err = ref_frame
                .data
                .borrow()
                .iter()
                .zip(frame.data.borrow().iter())
                .map(|(a, b)| (a - b).norm())
                .fold(0.0f32, f32::max);

            assert!(max_err < 1e-5);
        }
    }

    // ------------------------------------------------------------------ //
    // ScaletFrame / validation helpers                                     //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_frame_as_ref_preserves_dimensions() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = sine_f32(10.0, 256.0, n);
            let frame = cwt.execute(&signal).unwrap();
            let r = frame.as_ref();
            assert_eq!(r.width, frame.width);
            assert_eq!(r.height, frame.height);
        }
    }

    platform_test! {
        fn test_frame_matches_itself() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let signal = sine_f32(10.0, 256.0, n);
            let frame = cwt.execute(&signal).unwrap();
            let r = frame.as_ref();
            assert!(frame.matches(&r).is_ok());
        }
    }

    // ------------------------------------------------------------------ //
    // Scale type: Linear                                                   //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_linear_scale_type_succeeds() {
            let opts = CwtOptions {
                nv: 32,
                scale_type: ScaleType::Linear,
                l1_norm: true,
                full_cache: false,
            };
            let cwt = Scalet::make_morlet_f32(256, opts).unwrap();
            let signal = sine_f32(10.0, 256.0, 256);
            let frame = cwt.execute(&signal).unwrap();
            assert!(frame.validate().is_ok());
        }
    }

    // ------------------------------------------------------------------ //
    // L1 vs L2 norm                                                        //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_l1_and_l2_norm_both_succeed() {
            let signal = sine_f32(10.0, 256.0, 256);
            for l1_norm in [true, false] {
                let opts = CwtOptions {
                    nv: 16,
                    scale_type: ScaleType::Log,
                    l1_norm,
                    full_cache: false,
                };
                let cwt = Scalet::make_morlet_f32(256, opts).unwrap();
                let frame = cwt.execute(&signal).unwrap();
                assert!(frame.validate().is_ok(), "failed with l1_norm={l1_norm}");
            }
        }
    }

    // ------------------------------------------------------------------ //
    // scales_to_frequencies                                                //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_scales_to_frequencies_f32_length_matches() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let scales = cwt.view_scales().to_vec();
            let freqs = Scalet::scales_to_frequencies_f32(
                Arc::new(MorletWavelet::default()),
                &scales,
                n,
                256.0,
            )
            .unwrap();
            assert_eq!(freqs.len(), scales.len());
        }
    }

    platform_test! {
        fn test_scales_to_frequencies_f32_all_positive() {
            let n = 256;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let scales = cwt.view_scales().to_vec();
            let freqs = Scalet::scales_to_frequencies_f32(
                Arc::new(MorletWavelet::default()),
                &scales,
                n,
                256.0,
            )
            .unwrap();
            assert!(freqs.iter().all(|&f| f > 0.0), "all converted frequencies must be positive");
        }
    }

    platform_test! {
        fn test_scales_to_frequencies_f64_length_matches() {
            let n = 256;
            let cwt = Scalet::make_morlet_f64(n, default_opts()).unwrap();
            let scales = cwt.view_scales().to_vec();
            let freqs = Scalet::scales_to_frequencies_f64(
                Arc::new(MorletWavelet::default()),
                &scales,
                n,
                256.0,
            )
            .unwrap();
            assert_eq!(freqs.len(), scales.len());
        }
    }

    platform_test! {
        fn test_scales_ascending_frequencies_descending() {
            let n = 512;
            let cwt = Scalet::make_morlet_f32(n, default_opts()).unwrap();
            let scales = cwt.view_scales().to_vec();
            let scales_asc = scales.windows(2).all(|w| w[0] <= w[1]);
            if !scales_asc {
                return;
            }
            let freqs = Scalet::scales_to_frequencies_f32(
                Arc::new(MorletWavelet::default()),
                &scales,
                n,
                512.0,
            )
            .unwrap();
            let freqs_desc = freqs.windows(2).all(|w| w[0] >= w[1]);
            assert!(freqs_desc, "ascending scales must yield descending frequencies");
        }
    }

    // ------------------------------------------------------------------ //
    // full_cache option                                                    //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_full_cache_produces_same_result_as_no_cache() {
            let n = 256;
            let signal = sine_f32(20.0, 256.0, n);
            let cwt_no_cache = Scalet::make_morlet_f32(n, CwtOptions { full_cache: false, ..default_opts() }).unwrap();
            let cwt_cache    = Scalet::make_morlet_f32(n, CwtOptions { full_cache: true,  ..default_opts() }).unwrap();
            let f1 = cwt_no_cache.execute(&signal).unwrap();
            let f2 = cwt_cache.execute(&signal).unwrap();
            let max_err = f1.data.borrow()
                .iter()
                .zip(f2.data.borrow().iter())
                .map(|(a, b)| (a - b).norm())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "full_cache should not change results, max diff: {max_err}");
        }
    }

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    #[test]
    fn parallel_rows_match_serial_scratch_execution() {
        // An uneven number of rows with different frequency ranges across the frame.
        let n = 1024;
        let scales: Vec<f32> = (1..=197).map(|i| i as f32 * 0.5).collect();
        let real = sine_f32(20.0, 256.0, n);
        let complex = complex_sine_f32(20.0, 256.0, n);
        for (full_cache, padding) in [(true, CwtPadding::None), (false, CwtPadding::Reflect)] {
            let plan = Scalet::make_cwt_with_scales_f32(
                Arc::new(GaborWavelet::new(1.0, 5.0, 0.5)),
                n,
                &scales,
                CwtScalesOptions {
                    l1_norm: false,
                    full_cache,
                    padding,
                },
            )
            .unwrap();
            let mut scratch = vec![Complex::default(); plan.scratch_length()];
            let mut serial = ScaletFrameMut {
                data: BufferStoreMut::Owned(vec![Complex::default(); n * scales.len()]),
                width: n,
                height: scales.len(),
            };
            // Concurrent calls share the plan's workers but need independent scratch buffers.
            let (real_frame, complex_frame) = std::thread::scope(|scope| {
                let other = scope.spawn(|| plan.execute(&real).unwrap());
                let complex_frame = plan.execute_complex(&complex).unwrap();
                (other.join().unwrap(), complex_frame)
            });
            plan.execute_with_scratch(&real, &mut serial, &mut scratch)
                .unwrap();
            assert_eq!(real_frame.data.borrow(), serial.data.borrow());

            plan.execute_complex_with_scratch(&complex, &mut serial, &mut scratch)
                .unwrap();
            assert_eq!(complex_frame.data.borrow(), serial.data.borrow());
        }
    }

    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    #[test]
    fn parallel_execution_returns_wavelet_errors() {
        struct FailingRow(MorletWavelet<f32>);
        impl CwtWavelet<f32> for FailingRow {
            fn make_wavelet(&self, w: &[f32]) -> Result<Vec<Complex<f32>>, ScaletError> {
                self.0.make_wavelet(w)
            }
            fn center_frequency(&self) -> f32 {
                self.0.center_frequency()
            }
            fn make_scaled_wavelet_into(
                &self,
                w: &[f32],
                scale: f32,
                out: &mut [Complex<f32>],
            ) -> Result<(), ScaletError> {
                if scale == 17.0 {
                    return Err(ScaletError::Generic("failed row".into()));
                }
                self.0.make_scaled_wavelet_into(w, scale, out)
            }
        }
        let scales: Vec<_> = (1..=128).map(|i| i as f32).collect();
        let plan = Scalet::make_cwt_with_scales_f32(
            Arc::new(FailingRow(MorletWavelet::default())),
            1024,
            &scales,
            CwtScalesOptions {
                full_cache: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(matches!(
            plan.execute(&[0.0; 1024]),
            Err(ScaletError::Generic(message)) if message == "failed row"
        ));
    }

    // ------------------------------------------------------------------ //
    // f64 smoke test                                                       //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_f64_execute_basic() {
            let n = 256;
            let cwt = Scalet::make_morlet_f64(n, default_opts()).unwrap();
            let signal = sine_f64(20.0, 256.0, n);
            let frame = cwt.execute(&signal).unwrap();
            assert_eq!(frame.width, n);
            assert!(frame.validate().is_ok());
            let total_energy: f64 = frame.data.borrow().iter().map(|c| c.norm_sqr()).sum();
            assert!(total_energy > 0.0, "f64 CWT output should have nonzero energy");
        }
    }

    platform_test! {
        fn test_f64_peak_at_correct_frequency() {
            let n = 512;
            let sample_rate = 512.0f64;
            let target_freq = 32.0f64;
            let cwt = Scalet::make_morlet_f64(n, default_opts()).unwrap();
            let signal = sine_f64(target_freq, sample_rate, n);
            let frame = cwt.execute(&signal).unwrap();

            let energies = energy_f64(&frame);
            let peak_idx = energies
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();

            let scales = cwt.view_scales().to_vec();
            let freqs = Scalet::scales_to_frequencies_f64(
                Arc::new(MorletWavelet::default()),
                &scales,
                n,
                sample_rate,
            )
            .unwrap();

            let peak_freq = freqs[peak_idx];
            let ratio = (peak_freq - target_freq).abs() / target_freq;
            assert!(ratio < 0.25, "f64 peak at {peak_freq:.2} Hz, expected ~{target_freq} Hz");
        }
    }

    // ------------------------------------------------------------------ //
    // Ridge extraction                                                     //
    // ------------------------------------------------------------------ //

    platform_test! {
        fn test_ridge_of_a_tone_f32() {
            let n = 512;
            let sample_rate = 100.0f32;
            let wavelet: Arc<dyn CwtWavelet<f32> + Send + Sync> =
                Arc::new(MorletWavelet::default());
            let scales =
                Scalet::band_scales_f32(wavelet.clone(), sample_rate, 2.0, 20.0, 24).unwrap();
            let cwt = Scalet::make_cwt_with_scales_f32(
                wavelet,
                n,
                &scales,
                CwtScalesOptions {
                    padding: CwtPadding::Reflect,
                    ..Default::default()
                },
            )
            .unwrap();
            let frame = cwt.execute(&sine_f32(8.0, sample_rate, n)).unwrap();
            let extractor = Scalet::make_ridge_extractor_f32(
                &cwt.frequencies(sample_rate).unwrap(),
                RidgeOptions::default(),
            )
            .unwrap();
            let ridges = extractor.extract(&RidgeInput::from_frame_mut(&frame)).unwrap();
            assert_eq!(ridges.len(), 1);
            assert_eq!(ridges[0].phase.len(), n);
            for &frequency in ridges[0].frequency[n / 4..3 * n / 4].iter() {
                assert!((frequency - 8.0).abs() < 0.02, "ridge at {frequency} Hz");
            }
        }
    }

    platform_test! {
        fn test_ridge_of_an_energy_map_f64() {
            // The middle row is the loudest in the first half, the top row in the second.
            let frequencies = [4.0f64, 2.0, 1.0];
            let width = 8;
            let mut map = vec![0.01f64; 3 * width];
            for t in 0..width {
                map[if t < 4 { width + t } else { t }] = 1.0;
            }
            let extractor = Scalet::make_ridge_extractor_f64(
                &frequencies,
                RidgeOptions {
                    jump_penalty: 1.0,
                    max_jump: 1.0,
                    ..Default::default()
                },
            )
            .unwrap();
            let ridges = extractor.extract(&RidgeInput::energy(&map, width, 3)).unwrap();
            assert_eq!(ridges.len(), 1);
            assert_eq!(ridges[0].rows, vec![1, 1, 1, 1, 0, 0, 0, 0]);
            assert!(ridges[0].phase.is_empty());
            // 8 cells at the peak, and one jump of one octave at 1 nat per octave.
            let expected = 8.0 * (1.0f64 + 1e-12).ln() - 1.0;
            assert!((ridges[0].score - expected).abs() < 1e-9);

            let zeros = vec![0f64; 3 * width];
            assert!(extractor.extract(&RidgeInput::energy(&zeros, width, 3)).unwrap().is_empty());
            assert!(matches!(
                Scalet::make_ridge_extractor_f64(
                    &frequencies,
                    RidgeOptions { num_ridges: 0, ..Default::default() },
                ),
                Err(ScaletError::ZeroRidges)
            ));
        }
    }
}
