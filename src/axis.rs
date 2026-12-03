use crate::rng::Rng;
use std::collections::VecDeque;

/// Physical parameters of one insertion axis (SI units).
#[derive(Debug, Clone)]
pub struct AxisParams {
    /// Moving mass, kg.
    pub mass: f64,
    /// Viscous damping, N·s/m.
    pub damping: f64,
    /// Force per unit of motor command, N.
    pub force_gain: f64,
    /// Command saturation, in command units (|u| <= max_command).
    pub max_command: f64,
    /// Travel limits, m.
    pub min_pos: f64,
    pub max_pos: f64,
}

impl Default for AxisParams {
    fn default() -> Self {
        Self {
            mass: 0.05,
            damping: 2.0,
            force_gain: 1.0,
            max_command: 1.0,
            min_pos: 0.0,
            max_pos: 0.010, // 10 mm of travel
        }
    }
}

/// Encoder model: quantization, noise, and latency.
#[derive(Debug, Clone)]
pub struct EncoderParams {
    /// Resolution, m per count.
    pub resolution: f64,
    /// Measurement noise standard deviation, m.
    pub noise_std: f64,
    /// Latency, in ticks.
    pub latency_ticks: usize,
}

impl Default for EncoderParams {
    fn default() -> Self {
        Self {
            resolution: 1e-6,  // 1 µm per count
            noise_std: 0.5e-6, // 0.5 µm
            latency_ticks: 2,
        }
    }
}

/// True physical state of the axis, which the controller never sees directly.
#[derive(Debug, Clone)]
pub struct Axis {
    pub params: AxisParams,
    pub pos: f64,
    pub vel: f64,
    /// When true the motor produces no force (a mechanical stall).
    pub stalled: bool,
}

impl Axis {
    pub fn new(params: AxisParams, start_pos: f64) -> Self {
        Self {
            params,
            pos: start_pos,
            vel: 0.0,
            stalled: false,
        }
    }

    /// Advance the physics by `dt` seconds with motor command `u`.
    pub fn step(&mut self, u: f64, dt: f64) {
        let p = &self.params;
        let u = u.clamp(-p.max_command, p.max_command);
        let force = if self.stalled { 0.0 } else { p.force_gain * u };
        let acc = (force - p.damping * self.vel) / p.mass;
        // Semi-implicit Euler: stable for this stiff-ish first-order system.
        self.vel += acc * dt;
        self.pos += self.vel * dt;
        if self.stalled {
            self.vel = 0.0;
        }
        // Hard stops at the travel limits.
        if self.pos < p.min_pos {
            self.pos = p.min_pos;
            self.vel = 0.0;
        } else if self.pos > p.max_pos {
            self.pos = p.max_pos;
            self.vel = 0.0;
        }
    }
}

/// Encoder that reports the true position through noise, quantization and a
/// latency buffer. A reading of `None` means the sample was lost.
#[derive(Debug, Clone)]
pub struct Encoder {
    pub params: EncoderParams,
    buffer: VecDeque<f64>,
}

impl Encoder {
    pub fn new(params: EncoderParams, initial_pos: f64) -> Self {
        let buffer = std::iter::repeat_n(initial_pos, params.latency_ticks + 1).collect();
        Self { params, buffer }
    }

    /// Sample the true position this tick and return the delayed, noisy,
    /// quantized reading. Returns `None` when `dropped` is true.
    pub fn read(&mut self, true_pos: f64, rng: &mut Rng, dropped: bool) -> Option<f64> {
        let noisy = true_pos + self.params.noise_std * rng.gaussian();
        self.buffer.push_back(noisy);
        let delayed = self.buffer.pop_front().expect("buffer is never empty");
        if dropped {
            return None;
        }
        let counts = (delayed / self.params.resolution).round();
        Some(counts * self.params.resolution)
    }
}
