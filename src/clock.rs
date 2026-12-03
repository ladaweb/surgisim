/// Simulated clock. Time only moves when `tick` is called, never from the
/// wall clock, so runs are deterministic and can go faster than real time.
#[derive(Debug, Clone)]
pub struct SimClock {
    tick: u64,
    dt_us: u64,
}

impl SimClock {
    pub fn new(dt_us: u64) -> Self {
        assert!(dt_us > 0, "time step must be positive");
        Self { tick: 0, dt_us }
    }

    pub fn tick(&mut self) {
        self.tick += 1;
    }

    pub fn ticks(&self) -> u64 {
        self.tick
    }

    pub fn now_us(&self) -> u64 {
        self.tick * self.dt_us
    }

    /// Time step in seconds.
    pub fn dt(&self) -> f64 {
        self.dt_us as f64 * 1e-6
    }

    /// Convert a duration in milliseconds to a whole number of ticks.
    pub fn ms_to_ticks(&self, ms: u64) -> u64 {
        (ms * 1000) / self.dt_us
    }
}
