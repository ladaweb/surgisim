use std::time::Instant;
use surgisim::{run, Fault, Scenario};

fn scenarios(seed: u64) -> Vec<Scenario> {
    vec![
        Scenario::nominal("nominal", seed),
        Scenario::nominal("encoder_dropout_brief", seed).with_fault(Fault::EncoderDropout {
            start_ms: 200,
            duration_ms: 3,
        }),
        Scenario::nominal("encoder_dropout_long", seed).with_fault(Fault::EncoderDropout {
            start_ms: 200,
            duration_ms: 100,
        }),
        Scenario::nominal("motor_stall", seed).with_fault(Fault::MotorStall { start_ms: 100 }),
        Scenario::nominal("encoder_jump", seed).with_fault(Fault::EncoderJump {
            start_ms: 300,
            offset_m: 0.008,
        }),
    ]
}

fn main() {
    // Usage: surgisim [seeds]   (default 100 seeds per scenario)
    let seeds: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(100);

    println!("scenario,seed,reached_target,final_error_um,safe_reason,safe_at_ms,detection_latency_ms,max_overshoot_um");
    let start = Instant::now();
    let mut runs = 0u64;
    for seed in 0..seeds {
        for s in scenarios(seed) {
            let r = run(&s);
            runs += 1;
            println!(
                "{},{},{},{:.2},{},{},{},{:.2}",
                r.name,
                r.seed,
                r.reached_target,
                r.final_error * 1e6,
                r.safe_reason.map(|x| format!("{x:?}")).unwrap_or_default(),
                r.safe_at_ms.map(|x| x.to_string()).unwrap_or_default(),
                r.detection_latency_ms
                    .map(|x| x.to_string())
                    .unwrap_or_default(),
                r.max_overshoot * 1e6,
            );
        }
    }
    let secs = start.elapsed().as_secs_f64();
    eprintln!(
        "{runs} runs in {secs:.3} s ({:.0} runs/s)",
        runs as f64 / secs
    );
}
