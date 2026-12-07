use surgisim::controller::SafeReason;
use surgisim::sim::AxisConfig;
use surgisim::{run, Fault, Scenario};

const SEEDS: u64 = 50;

#[test]
fn same_seed_gives_identical_results() {
    let s = Scenario::nominal("det", 42).with_fault(Fault::EncoderDropout {
        start_ms: 200,
        duration_ms: 100,
    });
    assert_eq!(run(&s), run(&s));
}

#[test]
fn different_seeds_give_different_noise() {
    let a = run(&Scenario::nominal("a", 1));
    let b = run(&Scenario::nominal("b", 2));
    assert_ne!(a.final_error, b.final_error);
}

#[test]
fn nominal_insertion_reaches_target_on_every_seed() {
    for seed in 0..SEEDS {
        let r = run(&Scenario::nominal("nominal", seed));
        assert!(
            r.reached_target,
            "seed {seed}: final error {:.2} µm, safe {:?}",
            r.final_error * 1e6,
            r.safe_reason
        );
        assert!(
            r.max_overshoot < 50e-6,
            "seed {seed}: overshoot {:.1} µm",
            r.max_overshoot * 1e6
        );
    }
}

#[test]
fn brief_encoder_dropout_is_tolerated() {
    for seed in 0..SEEDS {
        let s = Scenario::nominal("brief", seed).with_fault(Fault::EncoderDropout {
            start_ms: 200,
            duration_ms: 3,
        });
        let r = run(&s);
        assert!(r.reached_target, "seed {seed}: {:?}", r);
    }
}

#[test]
fn long_encoder_dropout_goes_safe_within_10ms() {
    for seed in 0..SEEDS {
        let s = Scenario::nominal("long", seed).with_fault(Fault::EncoderDropout {
            start_ms: 200,
            duration_ms: 100,
        });
        let r = run(&s);
        assert_eq!(r.safe_reason, Some(SafeReason::EncoderLost), "seed {seed}");
        assert!(
            r.detection_latency_ms.unwrap() <= 10,
            "seed {seed}: {:?}",
            r
        );
    }
}

#[test]
fn motor_stall_goes_safe_within_100ms() {
    for seed in 0..SEEDS {
        let s = Scenario::nominal("stall", seed).with_fault(Fault::MotorStall { start_ms: 100 });
        let r = run(&s);
        assert_eq!(r.safe_reason, Some(SafeReason::Stall), "seed {seed}");
        assert!(
            r.detection_latency_ms.unwrap() <= 100,
            "seed {seed}: {:?}",
            r
        );
        assert!(!r.reached_target);
    }
}

#[test]
fn encoder_jump_out_of_range_goes_safe() {
    for seed in 0..SEEDS {
        let s = Scenario::nominal("jump", seed).with_fault(Fault::EncoderJump {
            start_ms: 300,
            offset_m: 0.008,
        });
        let r = run(&s);
        assert_eq!(r.safe_reason, Some(SafeReason::OutOfBounds), "seed {seed}");
        assert!(
            r.detection_latency_ms.unwrap() <= 10,
            "seed {seed}: {:?}",
            r
        );
    }
}

#[test]
fn encoder_jump_inside_range_goes_safe() {
    for offset_m in [-0.002, -0.0005, 0.0005, 0.002] {
        for seed in 0..SEEDS {
            let s = Scenario::nominal("small_jump", seed).with_fault(Fault::EncoderJump {
                start_ms: 300,
                offset_m,
            });
            let r = run(&s);
            assert_eq!(
                r.safe_reason,
                Some(SafeReason::ImplausibleJump),
                "seed {seed}, offset {offset_m}"
            );
            assert!(
                r.detection_latency_ms.unwrap() <= 10,
                "seed {seed}: {:?}",
                r
            );
        }
    }
}

/// Documents the limit of the check: a jump this small looks like real motion.
#[test]
fn tiny_encoder_jump_is_not_detected() {
    for seed in 0..SEEDS {
        let s = Scenario::nominal("tiny_jump", seed).with_fault(Fault::EncoderJump {
            start_ms: 300,
            offset_m: 20e-6,
        });
        assert_eq!(run(&s).safe_reason, None, "seed {seed}");
    }
}

#[test]
fn every_axis_reaches_its_own_target() {
    for seed in 0..SEEDS {
        let r = run(&Scenario::nominal("axes", seed));
        for (i, err) in r.axis_errors.iter().enumerate() {
            assert!(*err <= 10e-6, "seed {seed}, axis {i}: {:.2} µm", err * 1e6);
        }
    }
}

/// A fault on the depth axis must stop x and y too, before they arrive.
#[test]
fn depth_fault_stops_every_axis() {
    for seed in 0..SEEDS {
        let s = Scenario::nominal("stall", seed).with_fault(Fault::MotorStall { start_ms: 100 });
        let r = run(&s);
        assert_eq!(r.safe_axis, Some(2), "seed {seed}");
        assert!(r.axis_errors[0] > 100e-6, "seed {seed}: x kept moving");
        assert!(r.axis_errors[1] > 100e-6, "seed {seed}: y kept moving");
    }
}

/// Once stopped, the axes stay put: running longer changes nothing.
#[test]
fn stopped_axes_stay_stopped() {
    let mut short = Scenario::nominal("stall", 3).with_fault(Fault::MotorStall { start_ms: 100 });
    let mut long = short.clone();
    short.duration_ms = 1500;
    long.duration_ms = 3000;
    let (a, b) = (run(&short), run(&long));
    for i in 0..3 {
        assert!(
            (a.axis_errors[i] - b.axis_errors[i]).abs() < 1e-9,
            "axis {i} moved after the stop"
        );
    }
}

/// The stop works no matter which axis trips: here x does, and depth must stop.
#[test]
fn x_axis_trip_stops_depth() {
    let mut s = Scenario::nominal("x_trip", 0);
    // The x controller will not accept readings above 1 mm, but the physical
    // axis can travel further, so x trips as soon as it passes 1 mm.
    s.axes[0].controller.max_pos = 0.001;
    let r = run(&s);
    assert_eq!(r.safe_axis, Some(0));
    assert_eq!(r.safe_reason, Some(SafeReason::OutOfBounds));
    assert!(r.axis_errors[2] > 100e-6, "depth kept moving");
}

#[test]
fn with_travel_sets_both_limits() {
    let c = AxisConfig::default().with_travel(-0.02, 0.03);
    assert_eq!(c.axis.min_pos, -0.02);
    assert_eq!(c.axis.max_pos, 0.03);
    assert!((c.controller.min_pos - (-0.0205)).abs() < 1e-12);
    assert!((c.controller.max_pos - 0.0305).abs() < 1e-12);
}

/// The model's far targets need more than the old 10 mm of travel, in both
/// directions.
#[test]
fn wide_travel_reaches_far_targets() {
    for seed in 0..SEEDS {
        let mut s = Scenario::nominal("wide", seed);
        s.duration_ms = 2500;
        for (i, target) in [(0, 0.01387), (1, -0.01134)] {
            s.axes[i] = AxisConfig {
                target,
                ..AxisConfig::default()
            }
            .with_travel(-0.02, 0.02);
        }
        let r = run(&s);
        assert!(r.reached_target, "seed {seed}: {:?}", r);
    }
}
