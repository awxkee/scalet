/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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
use crate::mla::fmla;
use crate::sample::CwtSample;
use crate::{ScaletFrame, ScaletFrameMut};
use num_complex::Complex;
use num_traits::AsPrimitive;
use pxfm::{f_log, f_log2};
use std::sync::Arc;

/// Unit in which a ridge extractor measures every distance along the frequency axis: the jump
/// penalty, the largest jump, the separation of ridges and the concentration neighbourhood.
///
/// Distances are computed from the frequencies of the rows, never from row indices, so the same
/// options select the same paths whatever the spacing of the axis.
#[derive(Debug, Copy, Clone, Hash, Ord, PartialOrd, Eq, PartialEq, Default)]
pub enum RidgeDistance {
    /// `|log2(f1 / f2)|`: the distance between a frequency and its double is 1.
    ///
    /// The natural unit for a wavelet transform, where one row of a transform with `nv` voices
    /// per octave is `1 / nv`, and for its synchrosqueezed version. Every frequency of the axis
    /// must be positive, which excludes the 0 Hz bin of a Fourier transform.
    #[default]
    Octaves,
    /// `|f1 - f2|`, in the unit of the frequencies given to the extractor.
    ///
    /// The natural unit for a short-time Fourier transform, where one row is
    /// `sample_rate / fft_size`.
    Frequency,
}

/// The energy that the cells of a map are measured against, see [`RidgeOptions::reference`].
#[derive(Debug, Copy, Clone, PartialEq, Default)]
pub enum RidgeReference<T> {
    /// The largest energy of the map among the rows of the band. One value for the whole map, so
    /// a quiet stretch of a recording scores lower than a loud one, and a single burst lowers
    /// every other cell: with an [`energy_floor`](RidgeOptions::energy_floor) of `1e-3`, a burst
    /// with 1000 times the energy of the signal leaves the signal at the floor.
    #[default]
    MapPeak,
    /// The largest energy of each column among the rows of the band. Every column is measured
    /// against itself, so a burst only affects the columns it occupies, and the loudness of a
    /// column no longer counts: a column of noise weighs as much as a column of signal. A column
    /// without energy in the band is empty.
    ColumnPeak,
    /// An energy chosen by the caller, in the unit of the energies of the map (the square of the
    /// unit of a complex or magnitude map): the typical energy of the component of interest, for
    /// example the median over the columns of the largest energy in the band. Positive and
    /// finite. Cells stronger than it score above zero.
    Energy(T),
}

/// One term of a harmonic template, see [`RidgeOptions::harmonics`].
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct RidgeHarmonic<T> {
    /// Multiple of the candidate frequency at which the map is read: 2 for the second harmonic,
    /// 0.5 for the subharmonic. Positive and finite.
    pub multiple: T,
    /// Weight of the log energy read there in the score of the candidate. Finite; a negative
    /// weight makes energy at the multiple count against the candidate.
    pub weight: T,
}

/// Parameters of a ridge extractor, see [`RidgeExtractor`].
///
/// Scores and penalties are in nats: natural logarithms of an energy ratio. One nat is a factor
/// of `e` in energy, 4.34 dB.
#[derive(Debug, Clone, PartialEq)]
pub struct RidgeOptions<T> {
    /// Unit of `jump_penalty`, `max_jump`, `separation` and `concentration_half_width`.
    /// [`RidgeDistance::Octaves`] by default.
    pub distance: RidgeDistance,
    /// Cost, in nats per unit of distance, of the ridge moving between two adjacent columns.
    /// Not negative. 48 by default: 2 nats per row of a transform with 24 voices per octave.
    ///
    /// The cost is proportional to the distance, so over a whole path it adds up to
    /// `jump_penalty` times the total travel of the path up and down the axis, however many rows
    /// or columns that travel is spread over. Zero picks the best row of every column that
    /// `max_jump` allows.
    pub jump_penalty: T,
    /// Largest move of the ridge between two adjacent columns, in units of distance. Not negative;
    /// infinity removes the limit. `1 / 12` by default: 2 rows at 24 voices per octave.
    ///
    /// It is a limit per column: divide the fastest change expected per second by the number of
    /// columns per second. A value below the spacing of the rows keeps the ridge in one row.
    /// Distances are compared with a tolerance of a thousandth, so that `2 / nv` reaches exactly
    /// two rows of a transform with `nv` voices per octave.
    pub max_jump: T,
    /// Number of ridges to look for, at least 1. 1 by default.
    pub num_ridges: usize,
    /// After a ridge is found, the cells within this distance of it are treated as empty in the
    /// search for the next one, and with a harmonic template so are the cells within this
    /// distance of its harmonics. Not negative. 0.5 by default.
    pub separation: T,
    /// Harmonic template: for every term, `weight` times the log energy at `multiple` times the
    /// frequency of a candidate cell is added to the score of that cell. Empty by default.
    ///
    /// For a signal whose fundamental comes with harmonics this keeps the ridge on the fundamental
    /// when a harmonic is stronger, and off half the fundamental. The energy at a multiple is
    /// read between the two rows around it; a multiple that falls outside the axis counts as an
    /// empty cell, so the axis has to reach `multiple` times the highest frequency of interest
    /// (use [`band`](Self::band) to keep the ridge itself below).
    ///
    /// Two things decide how a template behaves. Weights below 1 keep the candidate's own energy
    /// the leading term: with a weight of 1 a tone without harmonics scores the same at its
    /// frequency and at half of it. And a missing harmonic costs a candidate up to
    /// `weight * -ln(energy_floor)` nats per column, which with the default floor is far more
    /// than the map can tell apart: set [`energy_floor`](Self::energy_floor) near the noise level
    /// of the map (`1e-3` for a map that is clean 30 dB below its peak), or faint energy at half
    /// the frequency of a tone, such as the transient at the ends of a signal, wins over the
    /// tone. A floor that high is a share of the [`reference`](Self::reference): where a map can
    /// hold a burst much stronger than the signal, use [`RidgeReference::ColumnPeak`] or
    /// [`RidgeReference::Energy`], or the burst puts the whole signal under the floor.
    ///
    /// The weights are limited: the sum of their magnitudes times `-ln(energy_floor)` must stay
    /// below `1e30`.
    pub harmonics: Vec<RidgeHarmonic<T>>,
    /// Lowest and highest frequency a ridge may take, both included, in the unit of the axis.
    /// `None`, the default, allows every row.
    ///
    /// Rows outside the band are still read for the harmonic template and for refining the
    /// frequency of a ridge in the first or last row of the band; the refined frequency is kept
    /// inside the band.
    pub band: Option<(T, T)>,
    /// The energy that every cell is measured against. [`RidgeReference::MapPeak`] by default.
    pub reference: RidgeReference<T>,
    /// Energy below this share of the [`reference`](Self::reference) counts as this share, and
    /// energy above the reference divided by this share counts as that. Positive and below 1.
    /// `1e-12` by default.
    ///
    /// It bounds what an empty cell can cost: `-ln(energy_floor)` nats, 27.6 by default. A
    /// larger floor makes the path readier to cross gaps and a missing harmonic cheaper, and
    /// hides the slopes of the map below it, which carry no information once they are under the
    /// noise. See [`harmonics`](Self::harmonics) for why a template needs a floor near the noise
    /// level.
    pub energy_floor: T,
    /// Half-width, in units of distance, of the neighbourhood of the ridge whose share of the
    /// energy is reported as [`Ridge::concentration`]. Not negative. `1 / 8` by default.
    pub concentration_half_width: T,
}

impl<T: CwtSample> Default for RidgeOptions<T>
where
    f64: AsPrimitive<T>,
{
    fn default() -> Self {
        Self {
            distance: RidgeDistance::Octaves,
            jump_penalty: 48f64.as_(),
            max_jump: (1f64 / 12f64).as_(),
            num_ridges: 1,
            separation: 0.5f64.as_(),
            harmonics: Vec::new(),
            band: None,
            reference: RidgeReference::MapPeak,
            energy_floor: 1e-12f64.as_(),
            concentration_half_width: 0.125f64.as_(),
        }
    }
}

/// The values of a time-frequency map given to a ridge extractor.
///
/// Every variant is a slice of `height * width` values with one row per frequency and one column
/// per time step: the value of row `r` and column `t` is at `r * width + t`. This is the layout of
/// [`ScaletFrame`].
#[derive(Debug, Copy, Clone)]
pub enum RidgeMap<'a, T> {
    /// Complex coefficients: a wavelet transform, a synchrosqueezed transform, a complex
    /// short-time Fourier transform. The energy of a cell is its squared magnitude, and the
    /// phase along the ridge is reported.
    Complex(&'a [Complex<T>]),
    /// Energies (squared magnitudes), not negative.
    Energy(&'a [T]),
    /// Magnitudes, not negative. The energy of a cell is its square.
    Magnitude(&'a [T]),
}

/// A time-frequency map and what goes with it, the input of [`RidgeExtractor::extract`].
#[derive(Debug, Copy, Clone)]
pub struct RidgeInput<'a, T> {
    /// The map, `height * width` values.
    pub map: RidgeMap<'a, T>,
    /// Number of columns: time steps.
    pub width: usize,
    /// Number of rows; it must be the number of frequencies of the extractor.
    pub height: usize,
    /// Optional cost of every cell in nats, `height * width` values in the layout of the map.
    ///
    /// The cost of a cell is subtracted from its score, so a positive value pushes the ridge
    /// away, for example from cells where a reference map shows interference, and a negative
    /// value attracts it. Plus infinity forbids a cell. NaN and minus infinity are errors. The
    /// score of a cell with a finite cost is limited to `1e30` either way, so a finite cost never
    /// forbids a cell and never makes a score infinite.
    pub penalty: Option<&'a [T]>,
}

impl<'a, T> RidgeInput<'a, T> {
    /// A map of complex coefficients, see [`RidgeMap::Complex`].
    pub fn complex(data: &'a [Complex<T>], width: usize, height: usize) -> Self {
        Self {
            map: RidgeMap::Complex(data),
            width,
            height,
            penalty: None,
        }
    }

    /// A map of energies, see [`RidgeMap::Energy`].
    pub fn energy(data: &'a [T], width: usize, height: usize) -> Self {
        Self {
            map: RidgeMap::Energy(data),
            width,
            height,
            penalty: None,
        }
    }

    /// A map of magnitudes, see [`RidgeMap::Magnitude`].
    pub fn magnitude(data: &'a [T], width: usize, height: usize) -> Self {
        Self {
            map: RidgeMap::Magnitude(data),
            width,
            height,
            penalty: None,
        }
    }

    /// The same input with a cost per cell, see [`penalty`](Self::penalty).
    pub fn with_penalty(mut self, penalty: &'a [T]) -> Self {
        self.penalty = Some(penalty);
        self
    }
}

impl<'a, T> RidgeInput<'a, T>
where
    T: Clone,
{
    /// The coefficients of a frame, as [`CwtExecutor::synchrosqueeze`](crate::CwtExecutor::synchrosqueeze)
    /// takes it.
    pub fn from_frame(frame: &'a ScaletFrame<'_, Complex<T>>) -> Self {
        Self::complex(frame.data.as_ref(), frame.width, frame.height)
    }

    /// The coefficients of a frame, as [`CwtExecutor::execute`](crate::CwtExecutor::execute) and
    /// [`CwtExecutor::synchrosqueeze`](crate::CwtExecutor::synchrosqueeze) return it.
    pub fn from_frame_mut(frame: &'a ScaletFrameMut<'_, Complex<T>>) -> Self {
        Self::complex(frame.data.borrow(), frame.width, frame.height)
    }
}

/// One ridge: a path through a time-frequency map with one cell per column.
///
/// Every vector has one value per column of the map, except `phase`, which is empty when the map
/// is not complex. Nothing is trimmed at the two ends of the map, where a transform is affected
/// by its boundary; that is left to the caller.
///
/// Amplitude, phase, frequency and concentration are read from the map as given. A ridge found
/// after another one can pass through cells that were emptied for its search, within
/// [`RidgeOptions::separation`] of the earlier ridge; what it reports there belongs to the
/// component of the earlier ridge.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Ridge<T> {
    /// Row of the ridge at each column.
    pub rows: Vec<usize>,
    /// Frequency of the ridge at each column, in the unit of the axis of the extractor.
    ///
    /// It is the frequency of the row moved to the top of the parabola through the log energy of
    /// the row and of its two neighbours, by at most half a row either way and never out of
    /// [`RidgeOptions::band`]. Where the ridge cell is on a slope, with one neighbour stronger
    /// than it and the top of the parabola further away, that is half a row towards the stronger
    /// neighbour. In the first and last row of the axis, and where the three log energies do not
    /// curve downwards, it is the frequency of the row.
    pub frequency: Vec<T>,
    /// Magnitude of the ridge cell at each column: the modulus of a complex coefficient, the
    /// square root of an energy, or a magnitude as given.
    pub amplitude: Vec<T>,
    /// Phase of the ridge cell at each column, radians in `[-pi, pi]`: the two-argument
    /// arctangent of the imaginary and real part, which gives `-pi` rather than `pi` for a
    /// negative real value whose imaginary part is negative zero. Empty unless the map is
    /// [`RidgeMap::Complex`].
    pub phase: Vec<T>,
    /// Share of the energy of the column that lies within
    /// [`RidgeOptions::concentration_half_width`] of the ridge, from 0 to 1, at each column.
    /// Only the rows of the band are counted, in both sums, and the energy is that of the map as
    /// given: the energy of ridges found earlier is not taken out. Zero where the band holds no
    /// energy.
    pub concentration: Vec<T>,
    /// Value of the objective for this path in nats: the sum of the scores of its cells minus
    /// the cost of its jumps. For a ridge found after others, the scores are those of the map
    /// with the earlier ridges emptied. It is summed in double precision whatever the sample
    /// type.
    pub score: T,
}

/// Working memory of [`RidgeExtractor::extract_into`].
///
/// It holds one value and one index per cell of the largest map it has been used with, and is
/// grown when a larger map arrives. One scratch can serve any number of extractors of the same
/// sample type, one call at a time.
#[derive(Debug, Clone, Default)]
pub struct RidgeScratch<T> {
    /// Log energy of every cell relative to the peak, with the cells of found ridges emptied.
    /// Column after column, unlike the map: the search reads it one column at a time.
    log_energy: Vec<T>,
    /// Row of the band the best path to each cell comes from, column after column.
    from: Vec<u32>,
    score: Vec<T>,
    next: Vec<T>,
    /// Scores of the cells of one column.
    column: Vec<T>,
    /// Energy of each column, summed over the rows of the band.
    column_energy: Vec<T>,
    /// Energy that the cells of each column are measured against.
    reference: Vec<T>,
    /// Rows of the ridge being traced.
    path: Vec<u32>,
}

impl<T> RidgeScratch<T> {
    /// An empty scratch; it allocates on first use.
    pub fn new() -> Self {
        Self {
            log_energy: Vec::new(),
            from: Vec::new(),
            score: Vec::new(),
            next: Vec::new(),
            column: Vec::new(),
            column_energy: Vec::new(),
            reference: Vec::new(),
            path: Vec::new(),
        }
    }
}

/// Finds ridges in time-frequency maps: the smoothest paths of high energy, one cell per column.
///
/// An extractor is created by [`Scalet::make_ridge_extractor_f32`](crate::Scalet::make_ridge_extractor_f32)
/// or [`Scalet::make_ridge_extractor_f64`](crate::Scalet::make_ridge_extractor_f64) for one
/// frequency axis and one set of [`RidgeOptions`], and is then run on any number of maps with
/// that axis, from any number of threads. It knows nothing about the signal: the map can be a
/// wavelet transform, its synchrosqueezed version, or any other map with one row per frequency.
///
/// # Method
///
/// Every cell of the band gets a score,
///
/// ```text
/// score(r, t) = L(f_r, t) + sum_k weight_k * L(multiple_k * f_r, t) - penalty(r, t)
/// L(f, t)     = ln(min(E(f, t) / E_ref, 1 / energy_floor) + energy_floor)
/// ```
///
/// where `E` is the energy of the map, `E_ref` the [`RidgeOptions::reference`] (by default the
/// largest energy of the map among the rows of the band), the sum runs over the harmonic
/// template, and `L` at a frequency between two rows is interpolated linearly between them along
/// the axis of distance. A ridge is the path `r(t)` that maximizes
///
/// ```text
/// sum_t score(r(t), t) - jump_penalty * sum_t distance(f_r(t), f_r(t - 1))
/// ```
///
/// among the paths that stay in the band and move by at most `max_jump` between adjacent columns.
/// The maximum is global, over the whole map, and is found by dynamic programming in
/// `rows * columns * rows within max_jump` steps. Ties are broken towards the lower row index.
///
/// For the next ridge the cells within `separation` of the ridge just found, and of its
/// harmonics, are emptied (set to the energy floor) and the search is repeated.
///
/// # Crossing components
///
/// The objective penalizes movement, not a change of direction. Where two components cross, a
/// path that arrives on one and leaves on the other costs the same in jumps as one that goes
/// straight through, so the first ridge follows whichever is stronger on each side: components of
/// clearly different strength are each followed through the crossing, components of equal
/// strength may be exchanged at it. The ridge of the weaker component passes through the emptied
/// neighbourhood of the stronger one, where its frequency is not measured but bridged.
///
/// # Example
///
/// ```
/// use scalet::{
///     CwtPadding, CwtScalesOptions, MorletWavelet, RidgeInput, RidgeOptions, Scalet,
/// };
/// use std::sync::Arc;
///
/// # fn main() -> Result<(), scalet::ScaletError> {
/// let sample_rate = 100.0;
/// // A tone that glides from 5 Hz to 10 Hz.
/// let signal: Vec<f64> = (0..1024)
///     .map(|i| {
///         let t = i as f64 / sample_rate;
///         (2.0 * std::f64::consts::PI * (5.0 * t + 0.244 * t * t)).cos()
///     })
///     .collect();
///
/// let wavelet = Arc::new(MorletWavelet::<f64>::default());
/// let scales = Scalet::band_scales_f64(wavelet.clone(), sample_rate, 2.0, 20.0, 24)?;
/// let cwt = Scalet::make_cwt_with_scales_f64(
///     wavelet,
///     signal.len(),
///     &scales,
///     CwtScalesOptions {
///         padding: CwtPadding::Reflect,
///         ..Default::default()
///     },
/// )?;
/// let frame = cwt.execute(&signal)?;
///
/// let extractor =
///     Scalet::make_ridge_extractor_f64(&cwt.frequencies(sample_rate)?, RidgeOptions::default())?;
/// let ridges = extractor.extract(&RidgeInput::from_frame_mut(&frame))?;
/// let ridge = &ridges[0];
/// // In the middle of the signal the frequency is 5 + 0.488 * 5.12 = 7.5 Hz.
/// assert!((ridge.frequency[512] - 7.5).abs() < 0.05);
/// assert_eq!(ridge.phase.len(), signal.len());
/// # Ok(())
/// # }
/// ```
pub trait RidgeExtractor<T> {
    /// Finds up to [`RidgeOptions::num_ridges`] ridges, strongest path first.
    ///
    /// Fewer ridges are returned when the map runs out: a ridge is not reported if every cell
    /// of it is empty (zero energy, or emptied for an earlier ridge) or if the penalties forbid
    /// every path. A map without energy in the band gives no ridges.
    ///
    /// # Errors
    ///
    /// [`ScaletError::ZeroBaseSized`] for a map without columns,
    /// [`ScaletError::DimensionMismatch`] when its height is not the number of frequencies,
    /// [`ScaletError::InvalidInputSize`] when the map or the penalty is not `height * width`
    /// long, [`ScaletError::NonFiniteValue`] and [`ScaletError::NegativeEnergy`] for values that
    /// cannot be used.
    fn extract(&self, input: &RidgeInput<'_, T>) -> Result<Vec<Ridge<T>>, ScaletError>;

    /// [`extract`](Self::extract) into caller-provided ridges; returns how many were found.
    ///
    /// `ridges` must hold at least [`RidgeOptions::num_ridges`] elements
    /// ([`ScaletError::InvalidInputSize`] otherwise). The first ones, as many
    /// as the returned count, are overwritten and their vectors resized to the width of the map;
    /// the others are left as they were. Vectors of `ridges` and of `scratch` are only grown, so
    /// calls with maps of the same size allocate nothing after the first one.
    fn extract_into(
        &self,
        input: &RidgeInput<'_, T>,
        ridges: &mut [Ridge<T>],
        scratch: &mut RidgeScratch<T>,
    ) -> Result<usize, ScaletError>;

    /// The frequency of each row, as given when the extractor was created.
    fn frequencies(&self) -> &[T];

    /// The options the extractor was created with.
    fn options(&self) -> &RidgeOptions<T>;
}

/// Marks a harmonic that falls outside the axis.
const ABSENT: u32 = u32::MAX;
/// Relative tolerance of every comparison of a distance with a limit.
const SLACK: f64 = 1e-3;
/// Largest magnitude of the score of a cell that is not forbidden. Finite in single precision
/// with room for the sums the search forms, and far above any score a map can produce.
const SCORE_LIMIT: f64 = 1e30;

/// Where the ridges of one call go.
enum RidgeSink<'a, T> {
    /// Ridges of the caller, at least as many as can be found.
    Slice(&'a mut [Ridge<T>]),
    /// A vector that gets one more ridge each time one is found.
    Grow(&'a mut Vec<Ridge<T>>),
}

/// Where on the axis one harmonic of one row is read.
#[derive(Debug, Copy, Clone)]
struct HarmonicTap<T> {
    /// Rows around the harmonic, `ABSENT` when it is outside the axis.
    lo: u32,
    hi: u32,
    /// Position between them: 0 at `lo`, 1 at `hi`.
    fraction: T,
    /// The closer of the two.
    nearest: u32,
}

pub(crate) struct CommonRidgeExtractor<T> {
    frequencies: Vec<T>,
    options: RidgeOptions<T>,
    /// Position of each row on the axis of distance: `log2(f)` or `f`.
    position: Vec<T>,
    /// First and last row of the band.
    band_lo: usize,
    band_hi: usize,
    /// Position of each row of the band.
    band_position: Vec<T>,
    /// For each row of the band, the first and last row of the band within `max_jump` of it,
    /// counted from the first row of the band.
    reach: Vec<(u32, u32)>,
    /// First and last row within `separation` of each row.
    apart: Vec<(u32, u32)>,
    /// First and last row within `concentration_half_width` of each row.
    near: Vec<(u32, u32)>,
    /// One tap per row and harmonic, row after row.
    taps: Vec<HarmonicTap<T>>,
}

#[inline(always)]
fn is_finite<T: CwtSample>(value: T) -> bool {
    // Written so that NaN fails.
    value.abs() < T::INFINITY
}

/// Grows `vec` to at least `len` elements without ever shrinking it.
fn try_grow<V: Clone>(vec: &mut Vec<V>, len: usize, value: V) -> Result<(), ScaletError> {
    if vec.len() < len {
        vec.try_reserve_exact(len - vec.len())
            .map_err(|_| ScaletError::Allocation(len))?;
        vec.resize(len, value);
    }
    Ok(())
}

/// Sets the length of `vec` to exactly `len`, reusing its storage.
fn try_resize<V: Clone>(vec: &mut Vec<V>, len: usize, value: V) -> Result<(), ScaletError> {
    vec.clear();
    vec.try_reserve_exact(len)
        .map_err(|_| ScaletError::Allocation(len))?;
    vec.resize(len, value);
    Ok(())
}

/// First and last row within `limit` of each row; `position` is strictly monotonic.
fn windows(position: &[f64], limit: f64) -> Result<Vec<(u32, u32)>, ScaletError> {
    let rows = position.len();
    let limit = limit * (1.0 + SLACK);
    let mut out = Vec::new();
    out.try_reserve_exact(rows)
        .map_err(|_| ScaletError::Allocation(rows))?;
    // Both ends of the window only move forward as the row does.
    let (mut lo, mut hi) = (0usize, 0usize);
    for row in 0..rows {
        while (position[row] - position[lo]).abs() > limit {
            lo += 1;
        }
        hi = hi.max(row);
        while hi + 1 < rows && (position[hi + 1] - position[row]).abs() <= limit {
            hi += 1;
        }
        out.push((lo as u32, hi as u32));
    }
    Ok(out)
}

/// Rows around `target` on a strictly monotonic axis and the position between them.
fn locate(position: &[f64], target: f64) -> Option<(usize, usize, f64)> {
    let rows = position.len();
    let last = rows - 1;
    if rows == 1 {
        let tolerance = SLACK * position[0].abs().max(1.0);
        return ((target - position[0]).abs() <= tolerance).then_some((0, 0, 0.0));
    }
    let ascending = position[last] > position[0];
    // Number of rows at or before the target, in the direction of the axis.
    let before = if ascending {
        position.partition_point(|&p| p <= target)
    } else {
        position.partition_point(|&p| p >= target)
    };
    if before == 0 {
        // Just outside the first row: rounding, not a harmonic that is off the axis.
        let tolerance = SLACK * (position[1] - position[0]).abs();
        return ((target - position[0]).abs() <= tolerance).then_some((0, 0, 0.0));
    }
    if before == rows {
        let tolerance = SLACK * (position[last] - position[last - 1]).abs();
        return ((target - position[last]).abs() <= tolerance).then_some((last, last, 0.0));
    }
    let lo = before - 1;
    let fraction = (target - position[lo]) / (position[lo + 1] - position[lo]);
    Some((lo, lo + 1, fraction.clamp(0.0, 1.0)))
}

pub(crate) fn create_ridge_extractor<T: CwtSample>(
    frequencies: &[T],
    options: RidgeOptions<T>,
) -> Result<Arc<dyn RidgeExtractor<T> + Send + Sync>, ScaletError>
where
    f64: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    let rows = frequencies.len();
    if rows == 0 {
        return Err(ScaletError::ZeroBaseSized);
    }
    // Rows are stored as `u32`, and `u32::MAX` marks an absent harmonic.
    if rows >= u32::MAX as usize {
        return Err(ScaletError::PointerOverlow);
    }

    // Written so that NaN fails every check.
    let not_negative = |value: T| value >= T::zero();
    if options.num_ridges == 0 {
        return Err(ScaletError::ZeroRidges);
    }
    if !(not_negative(options.jump_penalty) && is_finite(options.jump_penalty)) {
        return Err(ScaletError::InvalidRidgeOption("jump_penalty"));
    }
    if !not_negative(options.max_jump) {
        return Err(ScaletError::InvalidRidgeOption("max_jump"));
    }
    if !not_negative(options.separation) {
        return Err(ScaletError::InvalidRidgeOption("separation"));
    }
    if !not_negative(options.concentration_half_width) {
        return Err(ScaletError::InvalidRidgeOption("concentration_half_width"));
    }
    if !(options.energy_floor > T::zero() && options.energy_floor < T::one()) {
        return Err(ScaletError::InvalidRidgeOption("energy_floor"));
    }
    // What the template can add to the score of a cell must stay far from overflow.
    let mut template_reach = 0f64;
    for harmonic in options.harmonics.iter() {
        let valid = harmonic.multiple > T::zero()
            && is_finite(harmonic.multiple)
            && is_finite(harmonic.weight);
        if !valid {
            return Err(ScaletError::InvalidRidgeOption("harmonics"));
        }
        template_reach += AsPrimitive::<f64>::as_(harmonic.weight).abs();
    }
    // The log energy of a cell lies between `ln(floor)` and `-ln(floor) + ln(2)`.
    let depth = 1.0 - f_log(AsPrimitive::<f64>::as_(options.energy_floor));
    let bounded = template_reach * depth < SCORE_LIMIT;
    if !bounded {
        return Err(ScaletError::InvalidRidgeOption("harmonics"));
    }
    if let RidgeReference::Energy(energy) = options.reference
        && !(energy > T::zero() && is_finite(energy))
    {
        return Err(ScaletError::InvalidRidgeOption("reference"));
    }

    let octaves = options.distance == RidgeDistance::Octaves;
    // The plan is laid out in double precision whatever the sample type.
    let mut position: Vec<f64> = Vec::new();
    position
        .try_reserve_exact(rows)
        .map_err(|_| ScaletError::Allocation(rows))?;
    for (index, &frequency) in frequencies.iter().enumerate() {
        let frequency: f64 = frequency.as_();
        if !frequency.is_finite() || (octaves && frequency <= 0.0) {
            return Err(ScaletError::InvalidFrequencyAxis { index });
        }
        position.push(if octaves {
            f_log2(frequency)
        } else {
            frequency
        });
    }
    if rows > 1 {
        let ascending = position[1] > position[0];
        for index in 1..rows {
            let step = position[index] - position[index - 1];
            let in_order = if ascending { step > 0.0 } else { step < 0.0 };
            if !in_order {
                return Err(ScaletError::InvalidFrequencyAxis { index });
            }
        }
    }

    let (band_lo, band_hi) = match options.band {
        None => (0, rows - 1),
        Some((low, high)) => {
            if !(is_finite(low) && is_finite(high) && low <= high) {
                return Err(ScaletError::InvalidRidgeOption("band"));
            }
            let inside = |&frequency: &T| frequency >= low && frequency <= high;
            // The axis is monotonic, so the rows of the band are contiguous.
            let first = frequencies.iter().position(inside);
            let last = frequencies.iter().rposition(inside);
            match (first, last) {
                (Some(first), Some(last)) => (first, last),
                _ => return Err(ScaletError::InvalidRidgeOption("band")),
            }
        }
    };

    let mut reach = windows(&position, options.max_jump.as_())?;
    reach.truncate(band_hi + 1);
    reach.drain(..band_lo);
    for (lo, hi) in reach.iter_mut() {
        *lo = (*lo).max(band_lo as u32) - band_lo as u32;
        *hi = (*hi).min(band_hi as u32) - band_lo as u32;
    }
    let apart = windows(&position, options.separation.as_())?;
    let near = windows(&position, options.concentration_half_width.as_())?;

    let count = options.harmonics.len();
    let total = rows.checked_mul(count).ok_or(ScaletError::PointerOverlow)?;
    let mut taps = Vec::new();
    taps.try_reserve_exact(total)
        .map_err(|_| ScaletError::Allocation(total))?;
    for (row, &frequency) in frequencies.iter().enumerate() {
        for harmonic in options.harmonics.iter() {
            let multiple: f64 = harmonic.multiple.as_();
            let target = if octaves {
                position[row] + f_log2(multiple)
            } else {
                AsPrimitive::<f64>::as_(frequency) * multiple
            };
            taps.push(match locate(&position, target) {
                Some((lo, hi, fraction)) => HarmonicTap {
                    lo: lo as u32,
                    hi: hi as u32,
                    fraction: fraction.as_(),
                    nearest: if fraction < 0.5 { lo as u32 } else { hi as u32 },
                },
                None => HarmonicTap {
                    lo: ABSENT,
                    hi: ABSENT,
                    fraction: T::zero(),
                    nearest: ABSENT,
                },
            });
        }
    }

    let mut owned_frequencies = Vec::new();
    owned_frequencies
        .try_reserve_exact(rows)
        .map_err(|_| ScaletError::Allocation(rows))?;
    owned_frequencies.extend_from_slice(frequencies);
    let mut sample_position = Vec::new();
    sample_position
        .try_reserve_exact(rows)
        .map_err(|_| ScaletError::Allocation(rows))?;
    sample_position.extend(position.iter().map(|&p| AsPrimitive::<T>::as_(p)));

    let band_rows = band_hi - band_lo + 1;
    let mut band_position = Vec::new();
    band_position
        .try_reserve_exact(band_rows)
        .map_err(|_| ScaletError::Allocation(band_rows))?;
    band_position.extend_from_slice(&sample_position[band_lo..=band_hi]);

    Ok(Arc::new(CommonRidgeExtractor {
        frequencies: owned_frequencies,
        options,
        position: sample_position,
        band_position,
        band_lo,
        band_hi,
        reach,
        apart,
        near,
        taps,
    }))
}

impl<T: CwtSample> RidgeMap<'_, T> {
    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            RidgeMap::Complex(data) => data.len(),
            RidgeMap::Energy(data) | RidgeMap::Magnitude(data) => data.len(),
        }
    }

    #[inline(always)]
    fn energy(&self, index: usize) -> T {
        match self {
            RidgeMap::Complex(data) => {
                let c = data[index];
                fmla(c.re, c.re, c.im * c.im)
            }
            RidgeMap::Energy(data) => data[index],
            RidgeMap::Magnitude(data) => data[index] * data[index],
        }
    }

    #[inline(always)]
    fn amplitude(&self, index: usize) -> T {
        match self {
            RidgeMap::Complex(data) => {
                let c = data[index];
                fmla(c.re, c.re, c.im * c.im).sqrt()
            }
            RidgeMap::Energy(data) => data[index].sqrt(),
            RidgeMap::Magnitude(data) => data[index],
        }
    }

    /// Writes the energy of every cell into `energy`, column after column (the cell of row `r`
    /// and column `t` goes to `t * rows + r`), the energy of every column summed over the rows of
    /// `band` into `column_energy` and its largest value among them into `column_peak`. Returns
    /// the largest energy among the rows of `band`. Fails on the first value that cannot be used.
    fn load_energy(
        &self,
        energy: &mut [T],
        column_energy: &mut [T],
        column_peak: &mut [T],
        rows: usize,
        band: std::ops::RangeInclusive<usize>,
    ) -> Result<T, ScaletError> {
        /// `cell` returns the energy of a value and whether the value is negative.
        #[inline(always)]
        fn load_rows<T: CwtSample, V: Copy>(
            data: &[V],
            energy: &mut [T],
            column_energy: &mut [T],
            column_peak: &mut [T],
            rows: usize,
            band: std::ops::RangeInclusive<usize>,
            cell: impl Fn(V) -> (T, bool),
        ) -> Result<T, ScaletError> {
            let width = column_energy.len();
            column_energy.fill(T::zero());
            column_peak.fill(T::zero());
            for (row, src) in data.chunks_exact(width).enumerate() {
                let in_band = band.contains(&row);
                for (column, (&value, (sum, top))) in src
                    .iter()
                    .zip(column_energy.iter_mut().zip(column_peak.iter_mut()))
                    .enumerate()
                {
                    let (value, negative) = cell(value);
                    if !is_finite(value) {
                        return Err(ScaletError::NonFiniteValue { row, column });
                    }
                    if negative {
                        return Err(ScaletError::NegativeEnergy { row, column });
                    }
                    energy[column * rows + row] = value;
                    if in_band {
                        *sum += value;
                        *top = top.max(value);
                    }
                }
            }
            Ok(column_peak
                .iter()
                .fold(T::zero(), |peak, &value| peak.max(value)))
        }
        match self {
            RidgeMap::Complex(data) => {
                let cell = |c: Complex<T>| (fmla(c.re, c.re, c.im * c.im), false);
                load_rows(data, energy, column_energy, column_peak, rows, band, cell)
            }
            RidgeMap::Energy(data) => {
                let cell = |value: T| (value, value < T::zero());
                load_rows(data, energy, column_energy, column_peak, rows, band, cell)
            }
            RidgeMap::Magnitude(data) => {
                let cell = |value: T| (value * value, value < T::zero());
                load_rows(data, energy, column_energy, column_peak, rows, band, cell)
            }
        }
    }
}

impl<T: CwtSample> CommonRidgeExtractor<T>
where
    f64: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    /// `L` of the trait documentation for one energy. A column without a reference is empty.
    #[inline(always)]
    fn log_energy(&self, energy: T, reference: T, ceiling: T) -> T {
        let floor = self.options.energy_floor;
        if reference > T::zero() {
            ((energy / reference).min(ceiling) + floor).ln()
        } else {
            floor.ln()
        }
    }

    /// Scores of the cells of the band in one column: their own log energy, that of their
    /// harmonics, and their penalty. `log_energy` is the column, one value per row of the map.
    #[inline(always)]
    fn column_scores(
        &self,
        log_energy: &[T],
        penalty: Option<&[T]>,
        column: usize,
        width: usize,
        empty: T,
        scores: &mut [T],
    ) {
        let count = self.options.harmonics.len();
        let limit: T = SCORE_LIMIT.as_();
        for (j, dst) in scores.iter_mut().enumerate() {
            let row = self.band_lo + j;
            let mut score = log_energy[row];
            let taps = &self.taps[row * count..(row + 1) * count];
            for (tap, harmonic) in taps.iter().zip(self.options.harmonics.iter()) {
                let value = if tap.lo == ABSENT {
                    empty
                } else {
                    let lo = log_energy[tap.lo as usize];
                    let hi = log_energy[tap.hi as usize];
                    fmla(tap.fraction, hi - lo, lo)
                };
                score = fmla(harmonic.weight, value, score);
            }
            if let Some(penalty) = penalty {
                let cost = penalty[row * width + column];
                // Only plus infinity forbids a cell: a finite cost, however large, leaves the
                // score finite, so that sums of scores are never infinite or NaN.
                score = if cost == T::INFINITY {
                    T::NEG_INFINITY
                } else {
                    (score - cost).max(-limit).min(limit)
                };
            }
            *dst = score;
        }
    }

    /// Frequency of the top of the parabola through the log energies `below`, `center` and
    /// `above` of rows `row - 1`, `row` and `row + 1`.
    #[inline(always)]
    fn refine(&self, row: usize, below: T, center: T, above: T) -> T {
        let frequency = self.frequencies[row];
        // Positions of the neighbours relative to the row; they have opposite signs.
        let a = self.position[row - 1] - self.position[row];
        let b = self.position[row + 1] - self.position[row];
        // y = center + slope u + curvature u^2 through the three points.
        let slope_a = (below - center) / a;
        let slope_b = (above - center) / b;
        let curvature = (slope_a - slope_b) / (a - b);
        // Written so that NaN leaves the row where it is.
        let has_top = curvature < T::zero();
        if !has_top {
            return frequency;
        }
        let slope = slope_a - curvature * a;
        let half: T = 0.5f64.as_();
        let top = -slope / (curvature + curvature);
        let (first, second) = (a * half, b * half);
        let offset = top.max(first.min(second)).min(first.max(second));
        if !is_finite(offset) {
            return frequency;
        }
        match self.options.distance {
            RidgeDistance::Octaves => frequency * offset.exp2(),
            RidgeDistance::Frequency => frequency + offset,
        }
    }

    /// Empties the cells within `separation` of `row` in one column of log energies.
    #[inline(always)]
    fn empty_around(&self, log_energy: &mut [T], row: usize, empty: T) {
        let (lo, hi) = self.apart[row];
        log_energy[lo as usize..=hi as usize].fill(empty);
    }
}

impl<T: CwtSample> RidgeExtractor<T> for CommonRidgeExtractor<T>
where
    f64: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    fn extract(&self, input: &RidgeInput<'_, T>) -> Result<Vec<Ridge<T>>, ScaletError> {
        // A ridge is allocated when it is found, not `num_ridges` of them in advance.
        let mut ridges: Vec<Ridge<T>> = Vec::new();
        let mut scratch = RidgeScratch::new();
        self.run(input, RidgeSink::Grow(&mut ridges), &mut scratch)?;
        Ok(ridges)
    }

    fn extract_into(
        &self,
        input: &RidgeInput<'_, T>,
        ridges: &mut [Ridge<T>],
        scratch: &mut RidgeScratch<T>,
    ) -> Result<usize, ScaletError> {
        self.run(input, RidgeSink::Slice(ridges), scratch)
    }

    fn frequencies(&self) -> &[T] {
        &self.frequencies
    }

    fn options(&self) -> &RidgeOptions<T> {
        &self.options
    }
}

impl<T: CwtSample> CommonRidgeExtractor<T>
where
    f64: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    /// Finds the ridges of `input` and returns how many went into `sink`.
    fn run(
        &self,
        input: &RidgeInput<'_, T>,
        mut sink: RidgeSink<'_, T>,
        scratch: &mut RidgeScratch<T>,
    ) -> Result<usize, ScaletError> {
        let rows = self.frequencies.len();
        let width = input.width;
        if width == 0 || input.height == 0 {
            return Err(ScaletError::ZeroBaseSized);
        }
        if input.height != rows {
            return Err(ScaletError::DimensionMismatch {
                expected: (width, rows),
                got: (width, input.height),
            });
        }
        let total = rows.checked_mul(width).ok_or(ScaletError::PointerOverlow)?;
        if input.map.len() != total {
            return Err(ScaletError::InvalidInputSize(total, input.map.len()));
        }
        if let Some(penalty) = input.penalty {
            if penalty.len() != total {
                return Err(ScaletError::InvalidInputSize(total, penalty.len()));
            }
            // Written so that NaN fails.
            let unusable = |&p: &T| {
                let usable = p > T::NEG_INFINITY;
                !usable
            };
            if let Some(index) = penalty.iter().position(unusable) {
                return Err(ScaletError::NonFiniteValue {
                    row: index / width,
                    column: index % width,
                });
            }
        }
        if let RidgeSink::Slice(ridges) = &sink
            && ridges.len() < self.options.num_ridges
        {
            return Err(ScaletError::InvalidInputSize(
                self.options.num_ridges,
                ridges.len(),
            ));
        }

        let (band_lo, band_hi) = (self.band_lo, self.band_hi);
        let band_rows = band_hi - band_lo + 1;
        let band_total = band_rows * width;

        try_grow(&mut scratch.log_energy, total, T::zero())?;
        try_grow(&mut scratch.from, band_total, 0u32)?;
        try_grow(&mut scratch.score, band_rows, T::zero())?;
        try_grow(&mut scratch.next, band_rows, T::zero())?;
        try_grow(&mut scratch.column, band_rows, T::zero())?;
        try_grow(&mut scratch.column_energy, width, T::zero())?;
        try_grow(&mut scratch.reference, width, T::zero())?;
        try_grow(&mut scratch.path, width, 0u32)?;
        let log_energy = &mut scratch.log_energy[..total];
        let from = &mut scratch.from[..band_total];
        let mut score = &mut scratch.score[..band_rows];
        let mut next = &mut scratch.next[..band_rows];
        let column_scores = &mut scratch.column[..band_rows];
        let column_energy = &mut scratch.column_energy[..width];
        let reference = &mut scratch.reference[..width];
        let path = &mut scratch.path[..width];

        // 1. Energy of every cell, the largest one in the band, and what each column is measured
        // against.
        let peak = input.map.load_energy(
            log_energy,
            column_energy,
            reference,
            rows,
            band_lo..=band_hi,
        )?;
        if peak == T::zero() {
            return Ok(0);
        }
        match self.options.reference {
            RidgeReference::MapPeak => reference.fill(peak),
            // The peak of each column is already there.
            RidgeReference::ColumnPeak => {}
            RidgeReference::Energy(energy) => reference.fill(energy),
        }

        // 2. Log energy relative to the reference. Cells may exceed it; they are capped so that
        // a tiny reference cannot make them infinite.
        let floor = self.options.energy_floor;
        let ceiling = T::one() / floor;
        let empty = floor.ln();
        for (cells, &reference) in log_energy.chunks_exact_mut(rows).zip(reference.iter()) {
            let inverse = T::one() / reference;
            if is_finite(inverse) {
                // One multiplication per cell instead of a division.
                for value in cells.iter_mut() {
                    *value = ((*value * inverse).min(ceiling) + floor).ln();
                }
            } else {
                for value in cells.iter_mut() {
                    *value = self.log_energy(*value, reference, ceiling);
                }
            }
        }

        let jump_penalty = self.options.jump_penalty;
        let position = &self.band_position[..];
        // Without a template and without penalties the score of a cell is its log energy.
        let plain = self.options.harmonics.is_empty() && input.penalty.is_none();
        let mut found = 0usize;
        while found < self.options.num_ridges {
            // 3. Best path ending at each row of the band, one column at a time. The scores of
            // a column are kept relative to the best score of the column before it, and what was
            // taken off is summed in double precision: a running total in the sample type would
            // grow with the width of the map until single precision could no longer tell two
            // cells apart.
            let mut offset = 0f64;
            let mut top = T::NEG_INFINITY;
            for (column, (cells, from)) in log_energy
                .chunks_exact(rows)
                .zip(from.chunks_exact_mut(band_rows))
                .enumerate()
            {
                let scores: &[T] = if plain {
                    &cells[band_lo..=band_hi]
                } else {
                    self.column_scores(cells, input.penalty, column, width, empty, column_scores);
                    column_scores
                };
                if column == 0 {
                    score.copy_from_slice(scores);
                    top = scores.iter().fold(top, |top, &value| top.max(value));
                    continue;
                }
                // No finite score when every path so far runs into a forbidden cell.
                let shift = if is_finite(top) { top } else { T::zero() };
                offset += AsPrimitive::<f64>::as_(shift);
                top = T::NEG_INFINITY;
                for (j, ((dst, source), &cell)) in next
                    .iter_mut()
                    .zip(from.iter_mut())
                    .zip(scores.iter())
                    .enumerate()
                {
                    let (lo, hi) = self.reach[j];
                    let (lo, hi) = (lo as usize, hi as usize);
                    let here = position[j];
                    // Staying is the answer when nothing reaches this row.
                    let (mut best, mut best_row) = (T::NEG_INFINITY, j);
                    for (p, (&previous, &there)) in score[lo..=hi]
                        .iter()
                        .zip(position[lo..=hi].iter())
                        .enumerate()
                    {
                        let value = previous - jump_penalty * (there - here).abs();
                        // Selects, not a branch: which row wins is not predictable.
                        let better = value > best;
                        best = if better { value } else { best };
                        best_row = if better { lo + p } else { best_row };
                    }
                    let total = (best - shift) + cell;
                    top = top.max(total);
                    *dst = total;
                    *source = best_row as u32;
                }
                std::mem::swap(&mut score, &mut next);
            }

            // 4. The best end, and the way back from it.
            let (mut best, mut best_row) = (T::NEG_INFINITY, 0usize);
            for (j, &value) in score.iter().enumerate() {
                if value > best {
                    best = value;
                    best_row = j;
                }
            }
            if best == T::NEG_INFINITY {
                // Every path runs into a forbidden cell.
                break;
            }
            let mut j = best_row;
            let mut occupied = false;
            for column in (0..width).rev() {
                let row = band_lo + j;
                path[column] = row as u32;
                occupied |= log_energy[column * rows + row] > empty;
                if column > 0 {
                    j = from[column * band_rows + j] as usize;
                }
            }
            if !occupied {
                // Nothing but empty cells is left for this ridge.
                break;
            }

            // 5. What the map says along the path.
            let ridge = match &mut sink {
                RidgeSink::Slice(ridges) => &mut ridges[found],
                RidgeSink::Grow(ridges) => {
                    ridges
                        .try_reserve(1)
                        .map_err(|_| ScaletError::Allocation(found + 1))?;
                    ridges.push(Ridge {
                        rows: Vec::new(),
                        frequency: Vec::new(),
                        amplitude: Vec::new(),
                        phase: Vec::new(),
                        concentration: Vec::new(),
                        score: T::zero(),
                    });
                    &mut ridges[found]
                }
            };
            try_resize(&mut ridge.rows, width, 0usize)?;
            try_resize(&mut ridge.frequency, width, T::zero())?;
            try_resize(&mut ridge.amplitude, width, T::zero())?;
            try_resize(&mut ridge.concentration, width, T::zero())?;
            match input.map {
                RidgeMap::Complex(data) => {
                    try_resize(&mut ridge.phase, width, T::zero())?;
                    for (column, (dst, &row)) in ridge.phase.iter_mut().zip(path.iter()).enumerate()
                    {
                        let c = data[row as usize * width + column];
                        *dst = c.im.atan2(c.re);
                    }
                }
                RidgeMap::Energy(_) | RidgeMap::Magnitude(_) => ridge.phase.clear(),
            }
            ridge.score = (AsPrimitive::<f64>::as_(best) + offset).as_();
            for (column, &row) in path.iter().enumerate() {
                let row = row as usize;
                let at = |r: usize| input.map.energy(r * width + column);
                ridge.rows[column] = row;
                ridge.amplitude[column] = input.map.amplitude(row * width + column);
                ridge.frequency[column] = if row > 0 && row + 1 < rows {
                    let reference = reference[column];
                    let refined = self.refine(
                        row,
                        self.log_energy(at(row - 1), reference, ceiling),
                        self.log_energy(at(row), reference, ceiling),
                        self.log_energy(at(row + 1), reference, ceiling),
                    );
                    // The row is in the band; the top of the parabola may be just outside.
                    match self.options.band {
                        Some((low, high)) => refined.max(low).min(high),
                        None => refined,
                    }
                } else {
                    self.frequencies[row]
                };

                let (lo, hi) = self.near[row];
                let lo = (lo as usize).max(band_lo);
                let hi = (hi as usize).min(band_hi);
                let mut local = T::zero();
                for r in lo..=hi {
                    local += at(r);
                }
                let whole = column_energy[column];
                // Written so that an overflowing sum gives zero, not NaN.
                ridge.concentration[column] = if whole > T::zero() && is_finite(whole) {
                    (local / whole).min(T::one())
                } else {
                    T::zero()
                };
            }
            found += 1;

            // 6. Take the ridge, and what the template attributes to it, out of the map.
            if found < self.options.num_ridges {
                let count = self.options.harmonics.len();
                for (cells, &row) in log_energy.chunks_exact_mut(rows).zip(path.iter()) {
                    let row = row as usize;
                    self.empty_around(cells, row, empty);
                    for tap in self.taps[row * count..(row + 1) * count].iter() {
                        if tap.nearest != ABSENT {
                            self.empty_around(cells, tap.nearest as usize, empty);
                        }
                    }
                }
            }
        }
        Ok(found)
    }
}
