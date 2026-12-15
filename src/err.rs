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
use std::error::Error;
use std::fmt::{Debug, Display, Formatter};

/// Errors returned when a transform is planned or executed.
#[derive(Debug)]
pub enum ScaletError {
    /// Indicates a failure to allocate the memory required for the resulting vector.
    /// The associated value is the requested size (`usize`) of the allocation.
    Allocation(usize),
    Generic(String),
    FftError(String),
    InvalidInputSize(usize, usize),
    ZeroBaseSized,
    WaveletInvalidSize(usize, usize),
    InvalidFrame(String),
    InvalidScratchSize(usize, usize),
    DimensionMismatch {
        expected: (usize, usize),
        got: (usize, usize),
    },
    PointerOverlow,
    /// A value of a time-frequency map that is NaN or infinite, or whose square is; or a value of
    /// a penalty map that is NaN or minus infinity. `row` and `column` locate the first one.
    NonFiniteValue {
        row: usize,
        column: usize,
    },
    /// A negative value in an energy or magnitude map. `row` and `column` locate the first one.
    NegativeEnergy {
        row: usize,
        column: usize,
    },
    /// A ridge extractor was asked for zero ridges.
    ZeroRidges,
    /// The frequency axis of a ridge extractor is not usable: the frequency at `index` is not
    /// finite, is not positive while distances are measured in octaves, or breaks the strictly
    /// increasing or strictly decreasing order of the axis.
    InvalidFrequencyAxis {
        index: usize,
    },
    /// An option of a ridge extractor is out of range; the value names the field of
    /// `RidgeOptions`.
    InvalidRidgeOption(&'static str),
}

impl Display for ScaletError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            ScaletError::Allocation(size) => {
                f.write_fmt(format_args!("Failed to allocate buffer with size {size}"))
            }
            ScaletError::Generic(msg) => f.write_str(msg),
            ScaletError::FftError(msg) => f.write_str(msg),
            ScaletError::InvalidInputSize(expected, got) => f.write_fmt(format_args!(
                "Input size expected to be {expected} but it was {got}"
            )),
            ScaletError::ZeroBaseSized => f.write_str("Zero sized CWT is not supported"),
            ScaletError::WaveletInvalidSize(expected, actual) => f.write_fmt(format_args!(
                "Wavelet is supposed to return size {expected} but it was {actual}"
            )),
            ScaletError::InvalidFrame(s) => f.write_str(s),
            ScaletError::InvalidScratchSize(expected, actual) => {
                f.write_fmt(format_args!("Scratch size {expected} but it was {actual}"))
            }
            ScaletError::DimensionMismatch { expected, got } => f.write_fmt(format_args!(
                "Frame dimensions do not match. expected {:?} but got {:?}",
                expected, got
            )),
            ScaletError::PointerOverlow => f.write_str("Pointer size overflow"),
            ScaletError::NonFiniteValue { row, column } => f.write_fmt(format_args!(
                "Value at row {row}, column {column} is not finite"
            )),
            ScaletError::NegativeEnergy { row, column } => f.write_fmt(format_args!(
                "Energy at row {row}, column {column} is negative"
            )),
            ScaletError::ZeroRidges => f.write_str("The number of ridges must be at least 1"),
            ScaletError::InvalidFrequencyAxis { index } => f.write_fmt(format_args!(
                "Frequency at index {index} is not finite, not positive, or out of order"
            )),
            ScaletError::InvalidRidgeOption(name) => {
                f.write_fmt(format_args!("Ridge option `{name}` is out of range"))
            }
        }
    }
}

impl Error for ScaletError {}

macro_rules! try_vec {
    () => {
        Vec::new()
    };
    ($elem:expr; $n:expr) => {{
        let mut v = Vec::new();
        v.try_reserve_exact($n)
            .map_err(|_| crate::err::ScaletError::Allocation($n))?;
        v.resize($n, $elem);
        v
    }};
}

pub(crate) use try_vec;
