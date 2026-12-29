//! Multi-threaded batch simulation runner (`std::thread::scope`, zero external crates).
//! Drives local `hyperion-bench` arena, procedural, and real-world evaluation batches.

use hyperion_core::config::HyperionConfig;

use crate::arenas::{ArenaId, build_arena, build_procedural_world};
use crate::physics::{SimMetrics, run_simulation};
use crate::presets::MovementPreset;

#[derive(Clone, Debug, Default)]
pub struct BatchSummary {
    pub total_runs: usize,
    pub arrived_runs: usize,
    pub clean_runs: usize,
    pub avg_solve_ms: f64,
    pub avg_tick_us: f64,
    pub avg_frame_us: f64,
    pub avg_speed_bps: f64,
    pub total_damage: f64,
    pub total_bonk_ticks: u32,
    pub total_ground_sneak_ticks: u32,
    pub total_replans: u32,
    pub total_elastic_rejoins: u32,
    pub vanilla_sprint_jumps: u32,
    pub vanilla_runs: u32,
    pub avg_vanilla_sprint_pct: f64,
    pub results: Vec<SimMetrics>,
}

pub fn run_all_arenas(
    cfg: &HyperionConfig,
    neural_weights: Option<&[u8]>,
    record_telemetry: bool,
) -> BatchSummary {
    let ids = ArenaId::ALL;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(ids.len());
    let chunk_size = ids.len().div_ceil(threads);
    let mut results = Vec::with_capacity(ids.len());

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in ids.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for &id in chunk {
                    let (w, mut sim_cfg) = build_arena(id);
                    sim_cfg.record_telemetry = record_telemetry;
                    local.push(run_simulation(&w, &sim_cfg, cfg, neural_weights));
                }
                local
            }));
        }
        for h in handles {
            results.extend(h.join().unwrap());
        }
    });

    summarize(results)
}

pub fn run_procedural_batch(
    seed_start: u64,
    count: usize,
    presets: &[MovementPreset],
    cfg: &HyperionConfig,
    neural_weights: Option<&[u8]>,
    record_telemetry: bool,
) -> BatchSummary {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(count.max(1));
    let chunk_size = count.div_ceil(threads);
    let mut results = Vec::with_capacity(count);

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t_idx in 0..threads {
            let start_i = t_idx * chunk_size;
            let end_i = (start_i + chunk_size).min(count);
            if start_i >= end_i {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(end_i - start_i);
                for i in start_i..end_i {
                    let seed = seed_start + i as u64;
                    let preset = presets[i % presets.len()];
                    let (w, mut sim_cfg) = build_procedural_world(seed, preset);
                    sim_cfg.record_telemetry = record_telemetry;
                    local.push(run_simulation(&w, &sim_cfg, cfg, neural_weights));
                }
                local
            }));
        }
        for h in handles {
            results.extend(h.join().unwrap());
        }
    });

    summarize(results)
}

pub fn summarize(results: Vec<SimMetrics>) -> BatchSummary {
    let n = results.len();
    if n == 0 {
        return BatchSummary::default();
    }
    let arrived_runs = results.iter().filter(|r| r.arrived).count();
    let clean_runs = results.iter().filter(|r| r.arrived && r.anomalies.is_empty()).count();
    let avg_solve_ms = results.iter().map(|r| r.solve_ms).sum::<f64>() / n as f64;
    let avg_tick_us = results.iter().map(|r| r.avg_tick_us).sum::<f64>() / n as f64;
    let avg_frame_us = results.iter().map(|r| r.avg_frame_us).sum::<f64>() / n as f64;
    let avg_speed_bps = results.iter().map(|r| r.avg_speed_bps).sum::<f64>() / n as f64;
    let total_damage = results.iter().map(|r| r.damage_taken).sum();
    let total_bonk_ticks = results.iter().map(|r| r.wall_bonk_ticks).sum();
    let total_ground_sneak_ticks = results.iter().map(|r| r.ground_sneak_ticks).sum();
    let total_replans = results.iter().map(|r| r.replans).sum();
    let total_elastic_rejoins = results.iter().map(|r| r.elastic_rejoins).sum();

    let mut vanilla_sprint_jumps = 0u32;
    let mut vanilla_runs = 0u32;
    let mut vanilla_sprint_sum = 0.0_f64;
    for r in &results {
        if r.preset == "vanilla" || r.preset == "step_talisman_exact" {
            vanilla_runs += 1;
            vanilla_sprint_jumps += r.sprint_jump_count;
            vanilla_sprint_sum += r.sprint_pct;
        }
    }
    let avg_vanilla_sprint_pct = if vanilla_runs > 0 {
        vanilla_sprint_sum / vanilla_runs as f64
    } else {
        0.0
    };

    BatchSummary {
        total_runs: n,
        arrived_runs,
        clean_runs,
        avg_solve_ms,
        avg_tick_us,
        avg_frame_us,
        avg_speed_bps,
        total_damage,
        total_bonk_ticks,
        total_ground_sneak_ticks,
        total_replans,
        total_elastic_rejoins,
        vanilla_sprint_jumps,
        vanilla_runs,
        avg_vanilla_sprint_pct,
        results,
    }
}
