/// Faults that can be injected into a run. Times are in milliseconds of
/// simulated time from the start of the run.
#[derive(Debug, Clone, PartialEq)]
pub enum Fault {
    /// The encoder returns no samples for `duration_ms`.
    EncoderDropout { start_ms: u64, duration_ms: u64 },
    /// The motor stops producing force from `start_ms` on.
    MotorStall { start_ms: u64 },
    /// The encoder suddenly reads `offset_m` away from the truth (for
    /// example, a slipped coupling) from `start_ms` on.
    EncoderJump { start_ms: u64, offset_m: f64 },
}

impl Fault {
    pub fn start_ms(&self) -> u64 {
        match *self {
            Fault::EncoderDropout { start_ms, .. }
            | Fault::MotorStall { start_ms }
            | Fault::EncoderJump { start_ms, .. } => start_ms,
        }
    }
}
