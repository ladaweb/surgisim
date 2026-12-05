
# surgisim

A deterministic simulator and fault-injection test harness for a three-axis surgical insertion robot, written in Rust.
<img width="581" height="675" alt="Screenshot 2026-12-05 155259" src="https://github.com/user-attachments/assets/9af27e47-8362-479a-a40b-72510e9f54e4" />

The robot software runs against simulated hardware on a simulated clock with seeded noise, so the same scenario and seed always give the same result. Any failure can be replayed exactly, and the whole fault suite is fast enough to run on every commit.

## What it models

- **Three axes** (x, y, insertion depth), each with its own encoder and controller. Faults are currently injected on the depth axis only, and a fault does not yet stop the other axes.
- **Axis physics:** moving mass, viscous damping, motor force limit, hard travel stops (10 mm of travel).
- **Encoder:** 1 µm resolution, 0.5 µm Gaussian noise, 2-tick latency, and lost samples.
- **Controller:** PD position control on a speed-limited setpoint (10 mm/s insertion), running at 1 kHz.
- **Safety supervisor:** latches into a safe state (zero command) on encoder loss, motor stall, an out-of-range reading, or a physically implausible jump between readings.

## Faults it injects

| Fault | Expected behavior |
|---|---|
| Brief encoder dropout (3 ms) | Ride through it and still reach the target |
| Long encoder dropout (100 ms) | Go safe within 10 ms |
| Motor stall | Go safe within 100 ms |
| Encoder jump (slipped coupling), 0.5 mm or more | Go safe within 10 ms |

## Current results (1,000 runs, 200 seeds × 5 scenarios)

| Scenario | Reached target | Safe state | Worst detection time |
|---|---|---|---|
| Nominal move (x 3 mm, y 2 mm, depth 5 mm) | 200 / 200 | — | — |
| Brief dropout | 200 / 200 | — | — |
| Long dropout | 0 / 200 | 200 / 200 encoder lost | 5 ms |
| Motor stall | 0 / 200 | 200 / 200 stall | 82 ms |
| Encoder jump | 0 / 200 | 200 / 200 out of bounds | 3 ms |

Nominal runs finish within 0.85 µm of the target on every axis with at most 1.04 µm of overshoot. The sweep ran at 3,000 to 4,100 simulated three-axis runs per second in five timings on a Windows machine.

## Run it

```bash
cargo test                        # 12 tests, including determinism
cargo run --release -- 200 > runs.csv   # 200 seeds per scenario, CSV out
```

## Roadmap

- [x] Week 1: one axis, deterministic clock, seeded noise, 4 faults, CI
- [ ] Week 2: three axes and a tissue-insertion force model
- [ ] Week 3: gRPC boundary between controller and simulator (tonic), so the controller runs as its own process like real robot software
- [ ] Week 4: async telemetry stream and a replay tool that re-runs any failed seed
- [ ] Week 5: Python analysis notebook and plots; Bazel build alongside Cargo
- [ ] Week 6: optional MuJoCo model for visualization; demo video
