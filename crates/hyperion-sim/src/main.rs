//! Hyperion headless physics benchmark & telemetry exporter CLI.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use hyperion_core::config::{CalibratedParams, HyperionConfig};
use hyperion_core::voxel::SlabWorld;
use hyperion_sim::adversarial::{
    print_adversarial_report, run_adversarial_suite, run_real_world_chaos_batch,
};
use hyperion_sim::physics::SimMetrics;
use hyperion_sim::presets::MovementPreset;
use hyperion_sim::real_world::run_real_world_wander_batch;
use hyperion_sim::runner::{run_all_arenas, run_procedural_batch};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut run_arenas = true;
    let mut run_adversarial = false;
    let mut procedural_count: usize = 0;
    let mut real_world_path: Option<PathBuf> = None;
    let mut wander_legs: usize = 200;
    let mut has_wander_legs = false;
    let mut show_worst: usize = 0;
    let mut params_override: Option<[f32; CalibratedParams::NUM_PARAMS]> = None;
    let mut export_dir: Option<PathBuf> = None;
    let mut weights_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--all-arenas" => run_arenas = true,
            "--no-arenas" => run_arenas = false,
            "--adversarial" => run_adversarial = true,
            "--procedural" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    procedural_count = v.parse().unwrap_or(100);
                }
            }
            "--real-world" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    real_world_path = Some(PathBuf::from(v));
                }
            }
            "--wander-legs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    wander_legs = v.parse().unwrap_or(200);
                    has_wander_legs = true;
                }
            }
            "--show-worst" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    show_worst = v.parse().unwrap_or(10);
                }
            }
            "--params" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let vals: Vec<f32> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                    if vals.len() == CalibratedParams::NUM_PARAMS {
                        let mut arr = [0.0f32; CalibratedParams::NUM_PARAMS];
                        arr.copy_from_slice(&vals);
                        params_override = Some(arr);
                    }
                }
            }
            "--export" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    export_dir = Some(PathBuf::from(v));
                }
            }
            "--weights" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    weights_path = Some(PathBuf::from(v));
                }
            }
            _ => {}
        }
        i += 1;
    }

    let weights = weights_path.and_then(|p| fs::read(p).ok());
    let mut cfg = HyperionConfig::default();
    if let Some(arr) = params_override {
        cfg.calibrated = CalibratedParams::from_array(&arr);
    }

    if let Some(ref dir) = export_dir {
        let _ = fs::create_dir_all(dir);
    }

    if run_arenas {
        let summary = run_all_arenas(&cfg, weights.as_deref(), export_dir.is_some());
        println!(
            "\n=== HYPERION 36-ARENA GAUNTLET: {}/{} ARRIVED ({}/{} CLEAN) ===",
            summary.arrived_runs, summary.total_runs, summary.clean_runs, summary.total_runs
        );
        println!(
            "Avg Solve: {:.3} ms | Avg Tick: {:.1} us | Avg Frame: {:.1} us | Avg Speed: {:.2} b/s | Bonks: {} | GroundSneak: {} | Replans: {} | ElasticRejoins: {}",
            summary.avg_solve_ms,
            summary.avg_tick_us,
            summary.avg_frame_us,
            summary.avg_speed_bps,
            summary.total_bonk_ticks,
            summary.total_ground_sneak_ticks,
            summary.total_replans,
            summary.total_elastic_rejoins
        );
        println!("{:-<112}", "");
        for r in &summary.results {
            let anom = if r.anomalies.is_empty() {
                "CLEAN".to_string()
            } else {
                r.anomalies.join(", ")
            };
            println!(
                "{:<28} {:<16} {:<13} {:<8} {:>4}t {:>5.2}ms {:>5.2}b/s dmg={:>4.1} bonk={:>2} snk={} | {} {}",
                r.name,
                r.preset,
                r.solver_id,
                r.outcome,
                r.ticks,
                r.solve_ms,
                r.avg_speed_bps,
                r.damage_taken,
                r.wall_bonk_ticks,
                r.ground_sneak_ticks,
                anom,
                r.reason
            );
        }

        if let Some(ref dir) = export_dir {
            let out_file = dir.join("hyperion-arenas.jsonl");
            if let Ok(f) = File::create(&out_file) {
                let mut bw = BufWriter::new(f);
                for r in &summary.results {
                    if let Some(ref tel) = r.telemetry {
                        let _ = writeln!(bw, "{}", tel.to_jsonl_line());
                    }
                }
                println!("Exported 36-arena telemetry -> {}", out_file.display());
            }
        }
    }

    if procedural_count > 0 {
        let summary = run_procedural_batch(
            10_000,
            procedural_count,
            &MovementPreset::ALL,
            &cfg,
            weights.as_deref(),
            export_dir.is_some(),
        );
        let vanilla_sj_per = summary.vanilla_sprint_jumps as f64 / summary.vanilla_runs.max(1) as f64;
        println!(
            "\n=== HYPERION PROCEDURAL STRESS ({} worlds, 10 biomes): {}/{} ARRIVED ({:.1}%) | {}/{} CLEAN ({:.1}%) ===",
            summary.total_runs,
            summary.arrived_runs,
            summary.total_runs,
            (summary.arrived_runs as f64 / summary.total_runs.max(1) as f64) * 100.0,
            summary.clean_runs,
            summary.total_runs,
            (summary.clean_runs as f64 / summary.total_runs.max(1) as f64) * 100.0
        );
        println!(
            "Avg Solve: {:.3} ms | Avg Tick: {:.1} us | Avg Frame: {:.1} us | Avg Speed: {:.2} b/s | Bonks/run: {:.2} | Vanilla SJ/run: {:.1} (Sprint {:.1}%) | GroundSneak: {} | Replans: {}",
            summary.avg_solve_ms,
            summary.avg_tick_us,
            summary.avg_frame_us,
            summary.avg_speed_bps,
            summary.total_bonk_ticks as f64 / summary.total_runs.max(1) as f64,
            vanilla_sj_per,
            summary.avg_vanilla_sprint_pct,
            summary.total_ground_sneak_ticks,
            summary.total_replans
        );
        if show_worst > 0 {
            print_worst("PROCEDURAL", &summary.results, show_worst);
        }

        if let Some(ref dir) = export_dir {
            let out_file = dir.join("hyperion-procedural.jsonl");
            if let Ok(f) = File::create(&out_file) {
                let mut bw = BufWriter::new(f);
                for r in &summary.results {
                    if let Some(ref tel) = r.telemetry {
                        let _ = writeln!(bw, "{}", tel.to_jsonl_line());
                    }
                }
                println!("Exported procedural telemetry -> {}", out_file.display());
            }
        }
    }

    if run_adversarial {
        let adv = run_adversarial_suite(&cfg, weights.as_deref());
        print_adversarial_report("ADVERSARIAL NODE-SKIPPING GAUNTLET", &adv.results);
        if let Some(ref hsw_path) = real_world_path {
            let world = SlabWorld::load_hsw(hsw_path).expect("Failed to load real-world .hsw");
            let chaos = run_real_world_chaos_batch(&world, 88_000, 40, &cfg, weights.as_deref());
            print_adversarial_report("REAL MC 26.3 CHAOS WANDER (40 legs)", &chaos.results);
        }
    }

    if let Some(ref hsw_path) = real_world_path {
        if !run_adversarial || has_wander_legs {
            let legs = if has_wander_legs { wander_legs } else { 200 };
        let world = SlabWorld::load_hsw(hsw_path).expect("Failed to load real-world .hsw");
        let summary = run_real_world_wander_batch(
            &world,
            70_000,
            legs,
            &MovementPreset::REAL_WORLD_MIX,
            &cfg,
            weights.as_deref(),
            export_dir.is_some(),
        );
        let vanilla_sj_per = summary.vanilla_sprint_jumps as f64 / summary.vanilla_runs.max(1) as f64;
        println!(
            "\n=== HYPERION REAL MC 26.3 OVERWORLD ({} wander legs): {}/{} ARRIVED ({:.1}%) | {}/{} CLEAN ({:.1}%) ===",
            summary.total_runs,
            summary.arrived_runs,
            summary.total_runs,
            (summary.arrived_runs as f64 / summary.total_runs.max(1) as f64) * 100.0,
            summary.clean_runs,
            summary.total_runs,
            (summary.clean_runs as f64 / summary.total_runs.max(1) as f64) * 100.0
        );
        println!(
            "Avg Solve: {:.3} ms | Avg Tick: {:.1} us | Avg Frame: {:.1} us | Avg Speed: {:.2} b/s | Bonks/leg: {:.2} | Vanilla SJ/leg: {:.1} (Sprint {:.1}%) | GroundSneak: {} | Replans: {} | Elastic: {}",
            summary.avg_solve_ms,
            summary.avg_tick_us,
            summary.avg_frame_us,
            summary.avg_speed_bps,
            summary.total_bonk_ticks as f64 / summary.total_runs.max(1) as f64,
            vanilla_sj_per,
            summary.avg_vanilla_sprint_pct,
            summary.total_ground_sneak_ticks,
            summary.total_replans,
            summary.total_elastic_rejoins
        );
        if show_worst > 0 {
            print_worst("REAL_OVERWORLD", &summary.results, show_worst);
        }

        if let Some(ref dir) = export_dir {
            let out_file = dir.join("hyperion-real.jsonl");
            if let Ok(f) = File::create(&out_file) {
                let mut bw = BufWriter::new(f);
                for r in &summary.results {
                    if let Some(ref tel) = r.telemetry {
                        let _ = writeln!(bw, "{}", tel.to_jsonl_line());
                    }
                }
                println!("Exported real-world telemetry -> {}", out_file.display());
            }
        }
        }
    }
}

fn print_worst(tag: &str, results: &[SimMetrics], limit: usize) {
    let mut ranked: Vec<&SimMetrics> = results.iter().collect();
    ranked.sort_by(|a, b| {
        a.arrived
            .cmp(&b.arrived)
            .then_with(|| b.wall_bonk_ticks.cmp(&a.wall_bonk_ticks))
            .then_with(|| b.replans.cmp(&a.replans))
    });
    println!("--- Top {} worst {} legs ---", limit, tag);
    for r in ranked.iter().take(limit) {
        println!(
            "  {:<16} {:<18} {:<8} d={:>4.1}/{:<4.1} {:>4}t {:>5.2}b/s bonk={:>2} rep={:>2} | {} {}",
            r.name,
            r.preset,
            r.outcome,
            r.final_dist_xz,
            r.dist_start_to_goal,
            r.ticks,
            r.avg_speed_bps,
            r.wall_bonk_ticks,
            r.replans,
            r.anomalies.join(","),
            r.reason
        );
    }
}
