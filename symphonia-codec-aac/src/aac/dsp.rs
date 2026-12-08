// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// Previous Author: Kostya Shishkov <kostya.shiskov@gmail.com>
//
// This source file includes code originally written for the NihAV
// project. With the author's permission, it has been relicensed for,
// and ported to the Symphonia project.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::sync::Arc;

use symphonia_core::dsp::complex::Complex;
use symphonia_core::dsp::mdct::Imdct;

use crate::aac::common::*;
use crate::aac::window::*;

/// The maximum length of a frame, and of a long window, in spectral coefficients.
const MAX_LONG_LEN: usize = 1024;
/// The maximum length of a short window in spectral coefficients.
const MAX_SHORT_LEN: usize = 128;

/// An IMDCT of a length that is not a power of two, as used by 960-sample frames (960 and 120
/// spectral coefficients).
///
/// The transform is computed like [`Imdct`]: pre-twiddling, a complex FFT of N/2 points, and
/// post-twiddling. The FFT is planned once, and all work buffers are allocated on creation.
struct ImdctArb {
    fft: Arc<dyn rustfft::Fft<f32>>,
    fft_scratch: Box<[Complex<f32>]>,
    scratch: Box<[Complex<f32>]>,
    twiddle: Box<[Complex<f32>]>,
}

impl ImdctArb {
    /// Instantiate an N-point IMDCT with scaling, where N is the number of spectral samples and
    /// must be a multiple of 4.
    fn new_scaled(n: usize, scale: f64) -> Self {
        assert!(n > 0 && n % 4 == 0, "n must be a multiple of 4");

        let n2 = n / 2;

        let alpha = 1.0 / 8.0 + if scale.is_sign_positive() { 0.0 } else { n2 as f64 };
        let pi_n = std::f64::consts::PI / n as f64;
        let sqrt_scale = scale.abs().sqrt();

        let twiddle = (0..n2)
            .map(|k| {
                let theta = pi_n * (alpha + k as f64);
                Complex::new((sqrt_scale * theta.cos()) as f32, (sqrt_scale * theta.sin()) as f32)
            })
            .collect();

        let fft = rustfft::FftPlanner::<f32>::new().plan_fft_forward(n2);
        let fft_scratch = vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        ImdctArb {
            fft,
            fft_scratch: fft_scratch.into_boxed_slice(),
            scratch: vec![Complex::new(0.0, 0.0); n2].into_boxed_slice(),
            twiddle,
        }
    }

    /// Perform the N-point IMDCT of the N spectral samples `spec`, and write the 2N output samples
    /// to `out`.
    fn imdct(&mut self, spec: &[f32], out: &mut [f32]) {
        let n2 = self.scratch.len();
        let n = 2 * n2;
        let n4 = n2 / 2;

        assert_eq!(spec.len(), n);
        assert_eq!(out.len(), 2 * n);

        // Pre-FFT twiddling and packing of the real input into complex values.
        for (i, (&w, t)) in self.twiddle.iter().zip(self.scratch.iter_mut()).enumerate() {
            let even = spec[i * 2];
            let odd = -spec[n - 1 - i * 2];

            let re = odd * w.im - even * w.re;
            let im = odd * w.re + even * w.im;
            *t = Complex::new(re, im);
        }

        self.fft.process_with_scratch(&mut self.scratch, &mut self.fft_scratch);

        // Post-FFT twiddling, and expansion of the N/2 complex values into 2N real samples, as four
        // vectors of N/2 samples.
        let (vec0, vec1) = out.split_at_mut(n2);
        let (vec1, vec2) = vec1.split_at_mut(n2);
        let (vec2, vec3) = vec2.split_at_mut(n2);

        for (i, (x, &w)) in self.scratch[..n4].iter().zip(self.twiddle[..n4].iter()).enumerate() {
            let val = w * x.conj();

            let fi = 2 * i;
            let ri = n2 - 1 - 2 * i;

            vec0[ri] = -val.im;
            vec1[fi] = val.im;
            vec2[ri] = val.re;
            vec3[fi] = val.re;
        }

        for (i, (x, &w)) in self.scratch[n4..].iter().zip(self.twiddle[n4..].iter()).enumerate() {
            let val = w * x.conj();

            let fi = 2 * i;
            let ri = n2 - 1 - 2 * i;

            vec0[fi] = -val.re;
            vec1[ri] = val.re;
            vec2[fi] = val.im;
            vec3[ri] = val.im;
        }
    }
}

/// The IMDCTs of the long and short windows of one frame length.
enum Transforms {
    /// 1024-sample frames: power-of-two IMDCTs of 1024 and 128 spectral samples.
    Len1024 { long: Imdct, short: Imdct },
    /// 960-sample frames: IMDCTs of 960 and 120 spectral samples.
    Len960 { long: ImdctArb, short: ImdctArb },
}

pub struct Dsp {
    kbd_long_win: [f32; MAX_LONG_LEN],
    kbd_short_win: [f32; MAX_SHORT_LEN],
    sine_long_win: [f32; MAX_LONG_LEN],
    sine_short_win: [f32; MAX_SHORT_LEN],
    transforms: Transforms,
    pcm_long: [f32; 2 * MAX_LONG_LEN],
    pcm_short: [f32; 9 * MAX_SHORT_LEN],
}

impl Dsp {
    /// Create the filterbank for frames of `frame_len` samples, 1024 or 960.
    pub fn new(frame_len: usize) -> Self {
        assert!(frame_len == 1024 || frame_len == 960, "unsupported frame length");

        // The windows are generated for half of the window lengths N of 4.6.11.3.2: 1024 and 128
        // samples, or 960 and 120 samples for 960-sample frames (N = 1920 and 240).
        let long_len = frame_len;
        let short_len = frame_len / 8;

        let mut kbd_long_win: [f32; MAX_LONG_LEN] = [0.0; MAX_LONG_LEN];
        let mut kbd_short_win: [f32; MAX_SHORT_LEN] = [0.0; MAX_SHORT_LEN];
        generate_window(WindowType::KaiserBessel(4.0), 1.0, long_len, true, &mut kbd_long_win);
        generate_window(WindowType::KaiserBessel(6.0), 1.0, short_len, true, &mut kbd_short_win);
        let mut sine_long_win: [f32; MAX_LONG_LEN] = [0.0; MAX_LONG_LEN];
        let mut sine_short_win: [f32; MAX_SHORT_LEN] = [0.0; MAX_SHORT_LEN];
        generate_window(WindowType::Sine, 1.0, long_len, true, &mut sine_long_win);
        generate_window(WindowType::Sine, 1.0, short_len, true, &mut sine_short_win);

        // The IMDCTs are scaled by 1/N, half the scale of 4.6.11.3.1, such that the output is
        // normalized to [-1, 1].
        let transforms = if frame_len == 1024 {
            Transforms::Len1024 {
                long: Imdct::new_scaled(1024, 1.0 / 2048.0),
                short: Imdct::new_scaled(128, 1.0 / 256.0),
            }
        }
        else {
            Transforms::Len960 {
                long: ImdctArb::new_scaled(960, 1.0 / 1920.0),
                short: ImdctArb::new_scaled(120, 1.0 / 240.0),
            }
        };

        Self {
            kbd_long_win,
            kbd_short_win,
            sine_long_win,
            sine_short_win,
            transforms,
            pcm_long: [0.0; 2 * MAX_LONG_LEN],
            pcm_short: [0.0; 9 * MAX_SHORT_LEN],
        }
    }

    /// Synthesize one frame of one channel from the spectral coefficients `coeffs` (4.6.11.3): the
    /// IMDCT, windowing, and overlap-add with `delay`. The frame is written to `dst`, and the
    /// overlap with the next frame is saved in `delay`.
    ///
    /// Only the first frame length (1024 or 960) entries of `coeffs`, `delay`, and `dst` are used.
    pub fn synth(
        &mut self,
        coeffs: &[f32; 1024],
        delay: &mut [f32; 1024],
        seq: u8,
        window_shape: bool,
        prev_window_shape: bool,
        dst: &mut [f32],
    ) {
        match self.transforms {
            Transforms::Len1024 { .. } => self.synth_len::<1024, 128>(
                coeffs,
                delay,
                seq,
                window_shape,
                prev_window_shape,
                dst,
            ),
            Transforms::Len960 { .. } => {
                self.synth_len::<960, 120>(coeffs, delay, seq, window_shape, prev_window_shape, dst)
            }
        }
    }

    /// The IMDCT of a long window, written to the first `2 * spec.len()` samples of `pcm_long`.
    fn imdct_long(&mut self, spec: &[f32]) {
        let out = &mut self.pcm_long[..2 * spec.len()];
        match &mut self.transforms {
            Transforms::Len1024 { long, .. } => long.imdct(spec, out),
            Transforms::Len960 { long, .. } => long.imdct(spec, out),
        }
    }

    /// The IMDCT of short window `w`, written to `pcm_long[2 * w * S..2 * (w + 1) * S]`, where S is
    /// `spec.len()`.
    fn imdct_short(&mut self, spec: &[f32], w: usize) {
        let len = 2 * spec.len();
        let out = &mut self.pcm_long[w * len..(w + 1) * len];
        match &mut self.transforms {
            Transforms::Len1024 { short, .. } => short.imdct(spec, out),
            Transforms::Len960 { short, .. } => short.imdct(spec, out),
        }
    }

    /// `synth` for frames of `N` samples with short windows of `S` samples.
    #[allow(clippy::cognitive_complexity)]
    fn synth_len<const N: usize, const S: usize>(
        &mut self,
        coeffs: &[f32; 1024],
        delay: &mut [f32; 1024],
        seq: u8,
        window_shape: bool,
        prev_window_shape: bool,
        dst: &mut [f32],
    ) {
        // The eight short windows of an EIGHT_SHORT_SEQUENCE start at N/2 - S/2 (448, or 420 for
        // 960-sample frames). LONG_START_SEQUENCE and LONG_STOP_SEQUENCE windows have the slope of
        // a short window at the same position.
        let short_win_point0 = N / 2 - S / 2;
        let short_win_point1 = N / 2 + S / 2;

        // Inverse MDCT
        if seq != EIGHT_SHORT_SEQUENCE {
            self.imdct_long(&coeffs[..N]);
        }
        else {
            for (w, ain) in coeffs[..8 * S].chunks_exact(S).enumerate() {
                self.imdct_short(ain, w);
            }
        }

        let (long_win, short_win) = match window_shape {
            true => (&self.kbd_long_win[..N], &self.kbd_short_win[..S]),
            false => (&self.sine_long_win[..N], &self.sine_short_win[..S]),
        };

        let (prev_long_win, prev_short_win) = match prev_window_shape {
            true => (&self.kbd_long_win[..N], &self.kbd_short_win[..S]),
            false => (&self.sine_long_win[..N], &self.sine_short_win[..S]),
        };

        let pcm_long = &self.pcm_long[..2 * N];
        let pcm_short = &mut self.pcm_short[..9 * S];

        if seq == EIGHT_SHORT_SEQUENCE {
            // Zero the eight short sequence buffer.
            pcm_short.fill(0.0);

            for (w, src) in pcm_long.chunks_exact(2 * S).enumerate() {
                if w > 0 {
                    for i in 0..S {
                        pcm_short[w * S + i] += src[i] * short_win[i];
                        pcm_short[w * S + i + S] += src[i + S] * short_win[S - 1 - i];
                    }
                }
                else {
                    for i in 0..S {
                        pcm_short[i] = src[i] * prev_short_win[i];
                        pcm_short[i + S] = src[i + S] * short_win[S - 1 - i];
                    }
                }
            }
        }

        let delay = &mut delay[..N];
        let dst = &mut dst[..N];

        // Output new audio samples.
        match seq {
            ONLY_LONG_SEQUENCE | LONG_START_SEQUENCE => {
                for i in 0..N {
                    dst[i] = delay[i] + (pcm_long[i] * prev_long_win[i]);
                }
            }
            EIGHT_SHORT_SEQUENCE => {
                dst[..short_win_point0].copy_from_slice(&delay[..short_win_point0]);

                for i in short_win_point0..N {
                    dst[i] = delay[i] + pcm_short[i - short_win_point0];
                }
            }
            LONG_STOP_SEQUENCE => {
                dst[..short_win_point0].copy_from_slice(&delay[..short_win_point0]);

                for i in short_win_point0..short_win_point1 {
                    dst[i] = delay[i] + pcm_long[i] * prev_short_win[i - short_win_point0];
                }
                for i in short_win_point1..N {
                    dst[i] = delay[i] + pcm_long[i];
                }
            }
            _ => unreachable!(),
        };

        // Save delay for overlap.
        match seq {
            ONLY_LONG_SEQUENCE | LONG_STOP_SEQUENCE => {
                for i in 0..N {
                    delay[i] = pcm_long[i + N] * long_win[N - 1 - i];
                }
            }
            EIGHT_SHORT_SEQUENCE => {
                // Last part is already windowed.
                delay[..short_win_point1]
                    .copy_from_slice(&pcm_short[short_win_point1..2 * short_win_point1]);

                delay[short_win_point1..].fill(0.0);
            }
            LONG_START_SEQUENCE => {
                delay[..short_win_point0].copy_from_slice(&pcm_long[N..(short_win_point0 + N)]);

                for i in short_win_point0..short_win_point1 {
                    delay[i] = pcm_long[i + N] * short_win[S - 1 - (i - short_win_point0)];
                }

                delay[short_win_point1..].fill(0.0);
            }
            _ => unreachable!(),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    /// A simple linear congruential generator.
    struct Lcg(u64);

    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// The IMDCT computed directly in double precision, with the convention of [`Imdct`]:
    /// y(n) = scale * sum_k X(k) cos(pi / N * (n + 1/2 + N/2) * (k + 1/2)), 0 <= n < 2N.
    fn direct_imdct(spec: &[f32], scale: f64) -> Vec<f64> {
        let n = spec.len();
        (0..2 * n)
            .map(|i| {
                let phase = PI / n as f64 * (i as f64 + 0.5 + n as f64 / 2.0);
                let sum: f64 = spec
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| f64::from(x) * (phase * (k as f64 + 0.5)).cos())
                    .sum();
                scale * sum
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(&a, &b)| (f64::from(a) - b).abs()).fold(0.0, f64::max)
    }

    /// The rising half of the sine window of length 2 * `len` (4.6.11.3.2).
    fn sine(len: usize, n: usize) -> f64 {
        (PI / (2 * len) as f64 * (n as f64 + 0.5)).sin()
    }

    #[test]
    fn verify_imdct_convention() {
        // The direct IMDCT has the convention of the power-of-two IMDCT.
        let mut rng = Lcg(3);
        let spec: Vec<f32> = (0..128).map(|_| rng.next_f32()).collect();
        let mut out = vec![0.0; 256];
        Imdct::new_scaled(128, 1.0 / 256.0).imdct(&spec, &mut out);
        assert!(max_abs_diff(&out, &direct_imdct(&spec, 1.0 / 256.0)) < 1e-5);
    }

    #[test]
    fn verify_arbitrary_length_imdct() {
        let mut rng = Lcg(7);
        for (n, scale) in [(120, 1.0 / 240.0), (960, 1.0 / 1920.0), (1024, 1.0 / 2048.0)] {
            let spec: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
            let mut out = vec![0.0; 2 * n];
            let mut imdct = ImdctArb::new_scaled(n, scale);
            // The transform has no state.
            for _ in 0..2 {
                imdct.imdct(&spec, &mut out);
                let err = max_abs_diff(&out, &direct_imdct(&spec, scale));
                assert!(err < 1e-5, "n={n} err={err}");
            }
        }
    }

    /// Synthesize a sequence of frames of the given window sequences and spectra with sine
    /// windows, and return the output signal.
    fn synthesize(frame_len: usize, seqs: &[u8], spectra: &[[f32; 1024]]) -> Vec<f32> {
        let mut dsp = Dsp::new(frame_len);
        let mut delay = [0.0; 1024];
        let mut out = vec![0.0; frame_len * seqs.len()];
        for ((&seq, spec), dst) in seqs.iter().zip(spectra).zip(out.chunks_mut(frame_len)) {
            dsp.synth(spec, &mut delay, seq, false, false, dst);
        }
        out
    }

    #[test]
    fn verify_960_synthesis() {
        // The filterbank of 960-sample frames (4.6.11.3) computed directly: the IMDCT of each
        // window, windowed with the sine windows of N = 1920 and N = 240, overlapped and added.
        const N: usize = 960;
        const S: usize = 120;
        const P0: usize = N / 2 - S / 2;
        const P1: usize = N / 2 + S / 2;

        let seqs = [
            ONLY_LONG_SEQUENCE,
            LONG_START_SEQUENCE,
            EIGHT_SHORT_SEQUENCE,
            EIGHT_SHORT_SEQUENCE,
            LONG_STOP_SEQUENCE,
            ONLY_LONG_SEQUENCE,
        ];

        let mut rng = Lcg(11);
        let spectra: Vec<[f32; 1024]> = seqs
            .iter()
            .map(|_| {
                let mut s = [0.0; 1024];
                for x in s[..N].iter_mut() {
                    *x = 100.0 * rng.next_f32();
                }
                s
            })
            .collect();

        let out = synthesize(N, &seqs, &spectra);

        // Frame f contributes 2N windowed samples starting at f * N.
        let mut expected = vec![0.0f64; N * (seqs.len() + 1)];
        for (f, (&seq, spec)) in seqs.iter().zip(&spectra).enumerate() {
            let frame = &mut expected[f * N..(f + 2) * N];
            if seq == EIGHT_SHORT_SEQUENCE {
                for w in 0..8 {
                    let x = direct_imdct(&spec[w * S..(w + 1) * S], 1.0 / 240.0);
                    for (i, x) in x.iter().enumerate() {
                        let win = if i < S { sine(S, i) } else { sine(S, 2 * S - 1 - i) };
                        frame[P0 + w * S + i] += x * win;
                    }
                }
            }
            else {
                let x = direct_imdct(&spec[..N], 1.0 / 1920.0);
                for (i, x) in x.iter().enumerate() {
                    let win = match (i < N, seq) {
                        (true, LONG_STOP_SEQUENCE) if i < P0 => 0.0,
                        (true, LONG_STOP_SEQUENCE) if i < P1 => sine(S, i - P0),
                        (true, LONG_STOP_SEQUENCE) => 1.0,
                        (true, _) => sine(N, i),
                        (false, LONG_START_SEQUENCE) if i - N < P0 => 1.0,
                        (false, LONG_START_SEQUENCE) if i - N < P1 => sine(S, P1 - 1 - (i - N)),
                        (false, LONG_START_SEQUENCE) => 0.0,
                        (false, _) => sine(N, 2 * N - 1 - i),
                    };
                    frame[i] += x * win;
                }
            }
        }

        // The output has an amplitude of about 1.
        let err = max_abs_diff(&out, &expected[..out.len()]);
        assert!(err < 1e-4, "err={err}");
        assert!(out.iter().map(|x| x * x).sum::<f32>() > 1000.0);
    }

    #[test]
    fn verify_960_reconstruction() {
        // The windows of 960-sample frames satisfy the Princen-Bradley condition: a signal
        // analysed by the forward MDCT is reconstructed by the filterbank, delayed by one frame.
        const N: usize = 960;
        const S: usize = 120;

        let mut rng = Lcg(13);
        let signal: Vec<f64> = (0..N * 8).map(|_| f64::from(rng.next_f32())).collect();

        // The forward MDCT of 2N samples with the scale such that the IMDCT of `synth` inverts it.
        // The IMDCT is scaled by 1/(2N), half the scale of 4.6.11.3.1, so the forward MDCT is
        // X(k) = 4 * sum_n x(n) w(n) cos(pi / N * (n + 1/2 + N/2) * (k + 1/2)).
        let mdct = |x: &[f64], win: &dyn Fn(usize) -> f64| -> Vec<f32> {
            let n = x.len() / 2;
            (0..n)
                .map(|k| {
                    let sum: f64 = x
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| {
                            x * win(i)
                                * (PI / n as f64
                                    * (i as f64 + 0.5 + n as f64 / 2.0)
                                    * (k as f64 + 0.5))
                                    .cos()
                        })
                        .sum();
                    (4.0 * sum) as f32
                })
                .collect()
        };

        let long_win = |i: usize| if i < N { sine(N, i) } else { sine(N, 2 * N - 1 - i) };
        let short_win = |i: usize| if i < S { sine(S, i) } else { sine(S, 2 * S - 1 - i) };

        let seqs =
            [ONLY_LONG_SEQUENCE, ONLY_LONG_SEQUENCE, EIGHT_SHORT_SEQUENCE, ONLY_LONG_SEQUENCE];
        let seqs = [seqs[0], seqs[1], LONG_START_SEQUENCE, seqs[2], LONG_STOP_SEQUENCE, seqs[3]];

        let mut spectra = Vec::new();
        for (f, &seq) in seqs.iter().enumerate() {
            let x = &signal[f * N..(f + 2) * N];
            let mut spec = [0.0f32; 1024];
            match seq {
                EIGHT_SHORT_SEQUENCE => {
                    for w in 0..8 {
                        let start = N / 2 - S / 2 + w * S;
                        let coeffs = mdct(&x[start..start + 2 * S], &short_win);
                        spec[w * S..(w + 1) * S].copy_from_slice(&coeffs);
                    }
                }
                LONG_START_SEQUENCE => {
                    let win = |i: usize| match i {
                        i if i < N => sine(N, i),
                        i if i < N + N / 2 - S / 2 => 1.0,
                        i if i < N + N / 2 + S / 2 => sine(S, N + N / 2 + S / 2 - 1 - i),
                        _ => 0.0,
                    };
                    spec[..N].copy_from_slice(&mdct(x, &win));
                }
                LONG_STOP_SEQUENCE => {
                    let win = |i: usize| match i {
                        i if i < N / 2 - S / 2 => 0.0,
                        i if i < N / 2 + S / 2 => sine(S, i - (N / 2 - S / 2)),
                        i if i < N => 1.0,
                        i => sine(N, 2 * N - 1 - i),
                    };
                    spec[..N].copy_from_slice(&mdct(x, &win));
                }
                _ => spec[..N].copy_from_slice(&mdct(x, &long_win)),
            }
            spectra.push(spec);
        }

        let out = synthesize(N, &seqs, &spectra);

        // Frame f outputs the signal of frame f, after the first frame which lacks the overlap.
        let err = max_abs_diff(&out[N..], &signal[N..seqs.len() * N]);
        assert!(err < 1e-4, "err={err}");
    }
}
