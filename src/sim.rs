use crate::axis::{Axis, AxisParams, Encoder, EncoderParams};
use crate::clock::SimClock;
use crate::controller::{Controller, ControllerParams, SafeReason};
use crate::faults::Fault;
use crate::rng::Rng;

/// Number of axes: x, y and insertion depth.
pub const AXES: usize = 3;
/// Index of the insertion depth axis. Faults are applied to this one.
pub const DEPTH: usize = 2;

/// Settings for one axis and the parts attached to it.
#[derive(Debug, Clone, Default)]
pub struct AxisConfig {
    pub start_pos: f64,
    pub target: f64,
    pub axis: AxisParams,
    pub encoder: EncoderParams,
    pub controller: ControllerParams,
}

/// How far outside the physical travel the controller still accepts a reading.
/// The original single axis had travel 0..10 mm and a window of -0.5..10.5 mm.
pub const TRAVEL_MARGIN: f64 = 0.0005;

impl AxisConfig {
    /// Set this axis's travel range in both places that need it: the physical
    /// hard stops, and the window of readings the controller accepts. Setting
    /// them together stops the two from disagreeing.
    pub fn with_travel(mut self, min: f64, max: f64) -> Self {
        assert!(min < max, "travel range must be increasing");
        self.axis.min_pos = min;
        self.axis.max_pos = max;
        // Two physical hard stops
        self.controller.min_pos = min - TRAVEL_MARGIN;
        self.controller.max_pos = max + TRAVEL_MARGIN;

        //Hand the changed config back
        self
    }
}

/// One run of the simulator: targets, a duration, a seed, and any faults.
#[derive(Debug, Clone)]
pub struct Scenario {
    pub name: String,
    pub seed: u64,
    pub duration_ms: u64,
    pub dt_us: u64,
    pub faults: Vec<Fault>,
    /// Per-axis settings, in the order x, y, depth.
    pub axes: [AxisConfig; AXES],
}

impl Scenario {
    /// A move to x = 3 mm, y = 2 mm, depth = 5 mm at 1 kHz with no faults.
    pub fn nominal(name: &str, seed: u64) -> Self {
        let to = |target| AxisConfig {
            target,
            ..AxisConfig::default()
        };
        Self {
            name: name.to_string(),
            seed,
            duration_ms: 1500,
            dt_us: 1000,
            faults: Vec::new(),
            axes: [to(0.003), to(0.002), to(0.005)],
        }
    }

    pub fn with_fault(mut self, fault: Fault) -> Self {
        self.faults.push(fault);
        self
    }
}

/// What happened in a run. Two runs with the same scenario produce equal
/// reports, which is what the determinism test checks.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub name: String,
    pub seed: u64,
    pub ticks: u64,
    /// Largest true position error of any axis at the end of the run, m.
    pub final_error: f64,
    /// True position error of each axis at the end of the run, m.
    pub axis_errors: [f64; AXES],
    /// True if every axis ended within 10 µm of its target and none was in a
    /// safe state.
    pub reached_target: bool,
    /// Why the first controller to go safe did so, if any did.
    pub safe_reason: Option<SafeReason>,
    /// Which axis that was.
    pub safe_axis: Option<usize>,
    /// When it went safe, ms of simulated time.
    pub safe_at_ms: Option<u64>,
    /// Time from the first fault to the safe state, ms.
    pub detection_latency_ms: Option<u64>,
    /// Largest overshoot past a target by any axis, m. Assumes every target
    /// is above its start position.
    pub max_overshoot: f64,
}

pub const ARRIVAL_TOLERANCE: f64 = 10e-6;

/// Each axis gets its own noise stream, so adding or reordering axes cannot
/// change the noise another axis sees. The depth axis uses the seed itself.
// We need different noise since real sensors dont make identical errors, the simulator should behave like the real thing
fn axis_seed(seed: u64, i: usize) -> u64 {
    if i == DEPTH {
        seed
    } else {
        seed ^ (i as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)
    }
}

pub fn run(s: &Scenario) -> Report {
    let mut clock = SimClock::new(s.dt_us);
    let mut rngs: [Rng; AXES] = std::array::from_fn(|i| Rng::new(axis_seed(s.seed, i)));
    let mut axes: [Axis; AXES] =
        std::array::from_fn(|i| Axis::new(s.axes[i].axis.clone(), s.axes[i].start_pos));
    let mut encoders: [Encoder; AXES] =
        std::array::from_fn(|i| Encoder::new(s.axes[i].encoder.clone(), s.axes[i].start_pos));
    let mut ctrls: [Controller; AXES] =
        std::array::from_fn(|i| Controller::new(s.axes[i].controller.clone(), s.axes[i].target));

    let total = clock.ms_to_ticks(s.duration_ms);
    let mut first_safe: Option<(usize, SafeReason)> = None;
    let mut safe_at_ms = None;
    let mut max_overshoot: f64 = 0.0;
    let mut u = [0.0; AXES];

    while clock.ticks() < total {
        let t_ms = clock.now_us() / 1000;

        // Apply faults active at this moment.
        let mut dropped = false;
        let mut offset = 0.0;
        for f in &s.faults {
            match *f {
                Fault::EncoderDropout {
                    start_ms,
                    duration_ms,
                } => {
                    if t_ms >= start_ms && t_ms < start_ms + duration_ms {
                        dropped = true;
                    }
                }
                Fault::MotorStall { start_ms } => {
                    if t_ms >= start_ms {
                        axes[DEPTH].stalled = true;
                    }
                }
                Fault::EncoderJump { start_ms, offset_m } => {
                    if t_ms >= start_ms {
                        offset += offset_m;
                    }
                }
            }
        }

        // Once any axis has gone safe, the whole robot is stopped.
        let stopped = first_safe.is_some();

        for i in 0..AXES {
            let faulty = i == DEPTH;
            let axis_offset = if faulty { offset } else { 0.0 };

            axes[i].step(u[i], clock.dt());
            let reading =
                encoders[i].read(axes[i].pos + axis_offset, &mut rngs[i], faulty && dropped);
            u[i] = if stopped {
                0.0
            } else {
                ctrls[i].update(reading, clock.dt())
            };

            if first_safe.is_none() {
                if let Some(reason) = ctrls[i].safe_reason() {
                    first_safe = Some((i, reason));
                    safe_at_ms = Some(t_ms);
                }
            }
            max_overshoot = max_overshoot.max(axes[i].pos - s.axes[i].target);
        }

        // An axis that was updated earlier in this loop than the one that just
        // tripped has already computed a command. Cancel those too.
        if first_safe.is_some() {
            u = [0.0; AXES];
        }
        clock.tick();
    }

    let axis_errors: [f64; AXES] = std::array::from_fn(|i| (axes[i].pos - s.axes[i].target).abs());
    let final_error = axis_errors.iter().copied().fold(0.0, f64::max);
    let first_fault = s.faults.iter().map(Fault::start_ms).min();
    let detection_latency_ms = match (first_fault, safe_at_ms) {
        (Some(f), Some(t)) if t >= f => Some(t - f),
        _ => None,
    };

    Report {
        name: s.name.clone(),
        seed: s.seed,
        ticks: clock.ticks(),
        final_error,
        axis_errors,
        reached_target: first_safe.is_none() && final_error <= ARRIVAL_TOLERANCE,
        safe_reason: first_safe.map(|(_, reason)| reason),
        safe_axis: first_safe.map(|(i, _)| i),
        safe_at_ms,
        detection_latency_ms,
        max_overshoot,
    }
}
