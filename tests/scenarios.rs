use surgisim::controller::SafeReason;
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

/// Faults go to the depth axis; x and y must be unaffected.
#[test]
fn depth_fault_is_reported_on_the_depth_axis() {
    let s = Scenario::nominal("stall", 0).with_fault(Fault::MotorStall { start_ms: 100 });
    let r = run(&s);
    assert_eq!(r.safe_axis, Some(2));
    assert!(r.axis_errors[0] <= 10e-6 && r.axis_errors[1] <= 10e-6);
}
