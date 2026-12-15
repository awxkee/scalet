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
//! Follows two components through a wavelet transform and prints what the ridges report.
//!
//! ```text
//! cargo run --release --example ridge
//! ```
use scalet::{
    CwtPadding, CwtScalesOptions, MorletWavelet, RidgeHarmonic, RidgeInput, RidgeOptions, Scalet,
    ScaletError, SynchrosqueezeOptions,
};
use std::f64::consts::PI;
use std::sync::Arc;

fn main() -> Result<(), ScaletError> {
    let sample_rate = 100.0;
    let n = 2048;
    let seconds = n as f64 / sample_rate;

    // A chirp that rises from 4 Hz to 12 Hz, and a weaker steady tone at 20 Hz.
    let chirp_frequency = |t: f64| 4.0 + 8.0 * t / seconds;
    let signal: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / sample_rate;
            let chirp = (2.0 * PI * (4.0 * t + 4.0 * t * t / seconds)).cos();
            let tone = 0.4 * (2.0 * PI * 20.0 * t).cos();
            chirp + tone
        })
        .collect();

    // Only the band of interest is transformed: 2 to 40 Hz, 24 rows per octave.
    let wavelet = Arc::new(MorletWavelet::<f64>::default());
    let scales = Scalet::band_scales_f64(wavelet.clone(), sample_rate, 2.0, 40.0, 24)?;
    let cwt = Scalet::make_cwt_with_scales_f64(
        wavelet,
        n,
        &scales,
        CwtScalesOptions {
            padding: CwtPadding::Reflect,
            ..Default::default()
        },
    )?;
    let frequencies = cwt.frequencies(sample_rate)?;
    let frame = cwt.execute(&signal)?;

    // Two ridges. Distances are in octaves: a ridge may move a twelfth of an octave per sample
    // and pays 48 nats for every octave it travels.
    let extractor = Scalet::make_ridge_extractor_f64(
        &frequencies,
        RidgeOptions {
            num_ridges: 2,
            ..Default::default()
        },
    )?;
    let ridges = extractor.extract(&RidgeInput::from_frame_mut(&frame))?;

    println!(
        "wavelet transform, {} rows x {} columns",
        frame.height, frame.width
    );
    println!("   time   chirp is  ridge 1  amplitude  share   ridge 2  amplitude");
    for i in (128..n - 128).step_by(256) {
        let t = i as f64 / sample_rate;
        println!(
            "{t:6.2} s {:7.3} Hz {:7.3}  {:9.3}  {:5.2}   {:7.3}  {:9.3}",
            chirp_frequency(t),
            ridges[0].frequency[i],
            ridges[0].amplitude[i],
            ridges[0].concentration[i],
            ridges[1].frequency[i],
            ridges[1].amplitude[i],
        );
    }

    // The phase along a ridge wraps once per cycle of its component: counting the wraps counts
    // the cycles. The chirp makes (4 + 12) / 2 = 8 cycles per second on average.
    let phase = &ridges[0].phase;
    let wraps = phase.windows(2).filter(|w| w[1] - w[0] < -PI).count();
    println!(
        "\nphase wraps along ridge 1: {wraps} in {seconds:.2} s, the chirp makes {:.1} cycles",
        8.0 * seconds
    );

    // The same extractor options on the synchrosqueezed transform, whose axis has four times as
    // many rows: nothing changes, because distances are measured in octaves, not in rows.
    let bins = 4 * frequencies.len();
    let squeezed = cwt.synchrosqueeze(
        &frame.as_ref(),
        SynchrosqueezeOptions {
            sample_rate,
            num_freq_bins: bins,
            threshold: 1e-6,
            nv: 0,
        },
    )?;
    let squeezed_extractor = Scalet::make_ridge_extractor_f64(
        &cwt.synchrosqueeze_frequencies(sample_rate, bins)?,
        RidgeOptions {
            num_ridges: 2,
            ..Default::default()
        },
    )?;
    let squeezed_ridges = squeezed_extractor.extract(&RidgeInput::from_frame_mut(&squeezed))?;
    let middle = n / 2;
    println!(
        "\nat {:.2} s: wavelet ridge {:.3} Hz, synchrosqueezed ridge {:.3} Hz, chirp {:.3} Hz",
        middle as f64 / sample_rate,
        ridges[0].frequency[middle],
        squeezed_ridges[0].frequency[middle],
        chirp_frequency(middle as f64 / sample_rate),
    );

    // A harmonic signal: a fundamental at 3 Hz under a second harmonic twice as strong. Without
    // a template the ridge takes the harmonic; with one it takes the fundamental.
    let harmonic_signal: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / sample_rate;
            0.5 * (2.0 * PI * 3.0 * t).cos() + (2.0 * PI * 6.0 * t).cos()
        })
        .collect();
    let frame = cwt.execute(&harmonic_signal)?;
    let band = Some((2.0, 10.0));
    let plain = Scalet::make_ridge_extractor_f64(
        &frequencies,
        RidgeOptions {
            band,
            ..Default::default()
        },
    )?;
    let with_template = Scalet::make_ridge_extractor_f64(
        &frequencies,
        RidgeOptions {
            band,
            harmonics: vec![RidgeHarmonic {
                multiple: 2.0,
                weight: 0.5,
            }],
            // With a template, the floor is set near the noise level of the map.
            energy_floor: 1e-3,
            ..Default::default()
        },
    )?;
    let input = RidgeInput::from_frame_mut(&frame);
    println!(
        "\nharmonic signal: {:.3} Hz without a template, {:.3} Hz with one",
        plain.extract(&input)?[0].frequency[middle],
        with_template.extract(&input)?[0].frequency[middle],
    );
    Ok(())
}
