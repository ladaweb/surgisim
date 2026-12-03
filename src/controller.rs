use std::collections::VecDeque;

/// Why the controller entered its safe state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafeReason {
    /// Too many consecutive encoder samples were lost.
    EncoderLost,
    /// The motor was commanded hard but the axis did not move.
    Stall,
    /// The measured position left the allowed window.
    OutOfBounds,
}

#[derive(Debug, Clone)]
pub struct ControllerParams {
    pub kp: f64,
    pub kd: f64,
    pub max_command: f64,
    /// The setpoint moves toward the target no faster than this, m/s.
    /// Real insertions are slow and controlled, not a step.
    pub max_speed: f64,
    /// Consecutive lost encoder samples before going safe.
    pub max_missed_samples: u32,
    /// Window (ticks) over which a stall is judged.
    pub stall_window: usize,
    /// If the axis moves less than this over the window while the motor is
    /// pushing, it is treated as stalled. Meters.
    pub stall_min_motion: f64,
    /// Only judge a stall while the error is larger than this. Meters.
    pub stall_min_error: f64,
    /// Allowed measured position range, m.
    pub min_pos: f64,
    pub max_pos: f64,
}

impl Default for ControllerParams {
    fn default() -> Self {
        Self {
            kp: 400.0,
            kd: 8.0,
            max_command: 1.0,
            max_speed: 0.010, // 10 mm/s
            max_missed_samples: 5,
            stall_window: 50,
            stall_min_motion: 2e-6,
            stall_min_error: 50e-6,
            min_pos: -0.0005,
            max_pos: 0.0105,
        }
    }
}

/// PD position controller with a safety supervisor.
///
/// The supervisor latches: once the controller is in its safe state it only
/// ever outputs zero, until a human resets it. That mirrors how a real
/// surgical robot should behave after a fault.
#[derive(Debug, Clone)]
pub struct Controller {
    pub params: ControllerParams,
    target: f64,
    setpoint: Option<f64>,
    last_pos: Option<f64>,
    missed: u32,
    history: VecDeque<(f64, bool)>, // (measured position, motor pushing)
    safe: Option<SafeReason>,
}

impl Controller {
    pub fn new(params: ControllerParams, target: f64) -> Self {
        Self {
            params,
            target,
            setpoint: None,
            last_pos: None,
            missed: 0,
            history: VecDeque::new(),
            safe: None,
        }
    }

    pub fn safe_reason(&self) -> Option<SafeReason> {
        self.safe
    }

    fn enter_safe(&mut self, reason: SafeReason) {
        if self.safe.is_none() {
            self.safe = Some(reason);
        }
    }

    /// Compute the next motor command from an encoder reading.
    pub fn update(&mut self, reading: Option<f64>, dt: f64) -> f64 {
        if self.safe.is_some() {
            return 0.0;
        }

        let pos = match reading {
            Some(p) => {
                self.missed = 0;
                p
            }
            None => {
                self.missed += 1;
                if self.missed > self.params.max_missed_samples {
                    self.enter_safe(SafeReason::EncoderLost);
                    return 0.0;
                }
                // Hold the last command direction gently: coast with zero.
                return 0.0;
            }
        };

        if pos < self.params.min_pos || pos > self.params.max_pos {
            self.enter_safe(SafeReason::OutOfBounds);
            return 0.0;
        }

        let vel = match self.last_pos {
            Some(prev) => (pos - prev) / dt,
            None => 0.0,
        };
        self.last_pos = Some(pos);

        // Ramp the setpoint toward the target at the speed limit.
        let sp = self.setpoint.get_or_insert(pos);
        let step = self.params.max_speed * dt;
        *sp += (self.target - *sp).clamp(-step, step);
        let err = *sp - pos;
        let raw = self.params.kp * err - self.params.kd * vel;
        let u = raw.clamp(-self.params.max_command, self.params.max_command);
        // "Pushing": commanding real effort while still far from the target.
        let pushing =
            u.abs() >= 0.2 * self.params.max_command && err.abs() > self.params.stall_min_error;

        self.history.push_back((pos, pushing));
        if self.history.len() > self.params.stall_window {
            self.history.pop_front();
        }
        if self.history.len() == self.params.stall_window
            && self.history.iter().all(|&(_, push)| push)
        {
            let first = self.history.front().unwrap().0;
            let last = self.history.back().unwrap().0;
            if (last - first).abs() < self.params.stall_min_motion {
                self.enter_safe(SafeReason::Stall);
                return 0.0;
            }
        }

        u
    }
}
