use crate::axis::{Axis, AxisParams, Encoder, EncoderParams};
use crate::clock::SimClock;
use crate::controller::{Controller, ControllerParams, SafeReason};
use crate::faults::Fault;
use crate::rng::Rng;

/// One run of the simulator: a target, a duration, a seed, and any faults.
#[derive(Debug, Clone)]
pub struct Scenario {
    pub name: String,
    pub seed: u64,
    pub start_pos: f64,
    pub target: f64,
    pub duration_ms: u64,
    pub dt_us: u64,
    pub faults: Vec<Fault>,
    pub axis: AxisParams,
    pub encoder: EncoderParams,
    pub controller: ControllerParams,
}

impl Scenario {
    /// A 5 mm insertion at 1 kHz with no faults.
    pub fn nominal(name: &str, seed: u64) -> Self {
        Self {
            name: name.to_string(),
            seed,
            start_pos: 0.0,
            target: 0.005,
            duration_ms: 1500,
            dt_us: 1000,
            faults: Vec::new(),
            axis: AxisParams::default(),
            encoder: EncoderParams::default(),
            controller: ControllerParams::default(),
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
    /// True position error at the end of the run, m.
    pub final_error: f64,
    /// True if the axis ended within 10 µm of the target and was not in a
    /// safe state.
    pub reached_target: bool,
    /// Why the controller went safe, if it did.
    pub safe_reason: Option<SafeReason>,
    /// When it went safe, ms of simulated time.
    pub safe_at_ms: Option<u64>,
    /// Time from the first fault to the safe state, ms.
    pub detection_latency_ms: Option<u64>,
    /// Largest overshoot past the target, m.
    pub max_overshoot: f64,
}

pub const ARRIVAL_TOLERANCE: f64 = 10e-6;

pub fn run(s: &Scenario) -> Report {
    let mut clock = SimClock::new(s.dt_us);
    let mut rng = Rng::new(s.seed);
    let mut axis = Axis::new(s.axis.clone(), s.start_pos);
    let mut encoder = Encoder::new(s.encoder.clone(), s.start_pos);
    let mut ctrl = Controller::new(s.controller.clone(), s.target);

    let total = clock.ms_to_ticks(s.duration_ms);
    let mut safe_at_ms = None;
    let mut max_overshoot: f64 = 0.0;
    let mut u = 0.0;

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
                        axis.stalled = true;
                    }
                }
                Fault::EncoderJump { start_ms, offset_m } => {
                    if t_ms >= start_ms {
                        offset += offset_m;
                    }
                }
            }
        }

        axis.step(u, clock.dt());
        let reading = encoder.read(axis.pos + offset, &mut rng, dropped);
        u = ctrl.update(reading, clock.dt());

        if safe_at_ms.is_none() && ctrl.safe_reason().is_some() {
            safe_at_ms = Some(t_ms);
        }
        max_overshoot = max_overshoot.max(axis.pos - s.target);
        clock.tick();
    }

    let final_error = (axis.pos - s.target).abs();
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
        reached_target: ctrl.safe_reason().is_none() && final_error <= ARRIVAL_TOLERANCE,
        safe_reason: ctrl.safe_reason(),
        safe_at_ms,
        detection_latency_ms,
        max_overshoot,
    }
}
