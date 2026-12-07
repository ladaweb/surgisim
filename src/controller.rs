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
    /// The reading moved farther than the axis physically could.
    ImplausibleJump,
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
    /// Fastest motion between readings that is still believable, m/s.
    pub max_plausible_speed: f64,
    /// Extra allowance for encoder noise and quantization, m.
    pub jump_margin: f64,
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
            max_plausible_speed: 0.050, // 50 mm/s
            jump_margin: 10e-6,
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
    target: f64,           //where we want to end up
    setpoint: Option<f64>, //where we want to be right now
    last_pos: Option<f64>,
    missed: u32,                    //how many readings in a row never arrived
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

    /// Change where the controller is heading while it runs.
    ///
    /// Only the target changes. The setpoint keeps its current value and ramps
    /// toward the new target at the speed limit, so the command never jumps.
    pub fn set_target(&mut self, target: f64) {
        self.target = target;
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

        let (pos, ticks_since_last) = match reading {
            //look at the reading and call it pos
            Some(p) => {
                //if there is number inside, call it p
                let ticks = self.missed + 1; //ticks since the last good reading, saved before the reset
                self.missed = 0; //reset the count of lost readings, we only care about losses in a row
                (p, ticks) // so  pos = p
            }
            None => {
                //reading lost
                self.missed += 1;
                if self.missed > self.params.max_missed_samples {
                    //have we lost too many in a row? (if more than 5)
                    self.enter_safe(SafeReason::EncoderLost); //giving up and why
                    return 0.0;
                }
                return 0.0; //dont push this tick
            }
        };

        if pos < self.params.min_pos || pos > self.params.max_pos {
            self.enter_safe(SafeReason::OutOfBounds);
            return 0.0;
        }
        //Feature: before trusting a new reading, the robot now asks: could I really have moved that far since last time? if not it stops
        // Plausibility: could the axis really have moved this far?
        if let Some(prev) = self.last_pos {
            //only if we have prev position call it prev
            let elapsed = f64::from(ticks_since_last) * dt; //time since the last good reading
            let allowed = self.params.max_plausible_speed * elapsed + self.params.jump_margin; //the farthest we believe the axis could have moved
            if (pos - prev).abs() > allowed {
                //if moved further - stop
                self.enter_safe(SafeReason::ImplausibleJump);
                return 0.0;
            }
        }

        let vel = match self.last_pos {
            //velocity.
            Some(prev) => (pos - prev) / (f64::from(ticks_since_last) * dt), //if remember previous pos, call it prev
            None => 0.0, // if not, assume we are not moving
        };
        self.last_pos = Some(pos); //remember this pos for next time

        // Ramp the setpoint toward the target at the speed limit.
        let sp = self.setpoint.get_or_insert(pos);
        let step = self.params.max_speed * dt;
        *sp += (self.target - *sp).clamp(-step, step); //how far is left; limit that to at most one step; move the setpoint by that amount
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velocity_is_correct_after_lost_samples() {
        // With kp = 0 the command is just -kd * velocity.
        let params = ControllerParams {
            kp: 0.0,
            ..ControllerParams::default()
        };
        let kd = params.kd;
        let mut ctrl = Controller::new(params, 0.005);
        let dt = 0.001;

        // Moving at 10 mm/s, then three samples are lost.
        ctrl.update(Some(0.001_000), dt);
        for _ in 0..3 {
            ctrl.update(None, dt);
        }
        let u = ctrl.update(Some(0.001_040), dt);

        assert!((u - (-kd * 0.010)).abs() < 1e-9, "command {u}");
    }

    #[test]
    fn changing_the_target_does_not_make_the_command_jump() {
        let mut ctrl = Controller::new(ControllerParams::default(), 0.005);
        let dt = 0.001;

        // Hold the measured position at zero while the setpoint ramps up.
        let mut before = 0.0;
        for _ in 0..20 {
            before = ctrl.update(Some(0.0), dt);
        }
        assert!(before > 0.0, "should be pushing forward, got {before}");

        // Turn around. One tick later the command is nearly the same...
        ctrl.set_target(-0.005);
        let after = ctrl.update(Some(0.0), dt);
        assert!(
            (after - before).abs() < 0.01,
            "jumped from {before} to {after}"
        );

        // ...and the setpoint then ramps back down until the command reverses.
        let mut last = after;
        for _ in 0..60 {
            last = ctrl.update(Some(0.0), dt);
        }
        assert!(last < 0.0, "should be pushing backward, got {last}");
    }
}
