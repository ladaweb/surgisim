//! surgisim: a deterministic simulator and fault-injection harness for one
//! axis of a surgical insertion robot.
//!
//! Everything runs on a simulated clock with seeded randomness, so the same
//! scenario and seed always produce the same result. That makes every failure
//! replayable, and lets the tests run in CI.

pub mod axis;
pub mod clock;
pub mod controller;
pub mod faults;
pub mod rng;
pub mod sim;

pub use faults::Fault;
pub use sim::{run, Report, Scenario};
