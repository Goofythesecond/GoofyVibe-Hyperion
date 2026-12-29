//! Pure-pursuit cursor & corridor target skipper (`NodeSkipper`):
//! - Step-height-aware lookahead so 1-block auto-step corridors never trigger unnecessary jumps.
//! - Multi-node early-jump lookahead (`early_climb_jump_ready`, `early_jump_wall_dist`) for in-stride `+1` hops.
//! - Head-hitter tunnel ceiling detection and submerged sprint-swim channel lookahead.
//! - Lily-pad chain detection, bamboo clearance checks, and cobweb corridor safety margins.

use crate::search::types::{MoveKind, RouteNode};
use crate::voxel::VoxelWorld;

const SHOULDER_HALF_W: f64 = 0.35;
const COBWEB_MARGIN: f64 = 0.72;

#[derive(Clone, Debug)]
pub struct SkipResult {
    pub cursor_index: usize,
    pub target_index: usize,
    pub target_x: f64,
    pub target_y: f64,
    pub target_z: f64,
    pub active_kind: MoveKind,
    pub straight_runway_nodes: usize,
    pub upcoming_turn_deg: f64,
    pub near_turn_deg: f64,
    pub sprint_jump_runway_dist: f64,
    pub low_ceiling_ahead: bool,
    pub head_hitter_runway: bool,
    pub gap_jump: bool,
    pub upcoming_gap_jump_soon: bool,
    pub step_wall_deadzone: bool,
    pub safe_downhill_jump_ok: bool,
    pub upcoming_cliff_drop_soon: bool,
    pub upcoming_talisman_step_soon: bool,
    pub takeoff_x: f64,
    pub takeoff_y: f64,
    pub takeoff_z: f64,
    pub jump_gap_dist: f64,
    pub tight_gap_landing: bool,
    pub upcoming_jump_soon: bool,
    pub landing_y: f64,
    pub swim_surface_target: bool,
    pub sprint_swim_depth_ok: bool,
    pub drop_before_gap_jump: bool,
    pub steep_climb_chain: bool,
    /// True when an upcoming +1 step-jump lies 0.8–2.4 blocks ahead along a clear flat approach.
    pub early_climb_jump_ready: bool,
    pub early_jump_wall_dist: f64,
    pub early_jump_landing_y: f64,
    pub on_lily_pad_chain: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_skip(
    px: f64,
    py: f64,
    pz: f64,
    vx: f64,
    vz: f64,
    on_ground: bool,
    nodes: &[RouteNode],
    cursor_in: usize,
    world: &dyn VoxelWorld,
    max_jump_height: f32,
    max_step_height: f32,
) -> SkipResult {
    let n = nodes.len();
    if n == 0 {
        return empty_skip(px, py, pz);
    }

    let mut cursor = cursor_in.min(n - 1);
    let speed_xz = (vx * vx + vz * vz).sqrt();
    let speed_tol_boost = (speed_xz - 0.30).max(0.0) * 1.35;
    let max_step = max_step_height as f64;
    let eff_jump_reach = (max_jump_height as f64).max(1.25);

    // 1. Advance cursor past reached / overshot nodes
    while cursor + 1 < n {
        let curr = &nodes[cursor];
        let next = &nodes[cursor + 1];
        let dx = curr.wx - px;
        let dz = curr.wz - pz;
        let dist_xz = (dx * dx + dz * dz).sqrt();
        let dy = (curr.surface_y - py).abs();

        let is_gap = is_gap_jump_pair(curr, next);
        let descending_climb = curr.move_kind == MoveKind::Climb
            && (next.move_kind == MoveKind::Drop || next.surface_y < curr.surface_y - 0.15);
        let curr_unclimbed = !matches!(curr.move_kind, MoveKind::Swim | MoveKind::Fly)
            && curr.surface_y > py + max_step + 0.05;
        let reach_xz = match curr.move_kind {
            MoveKind::Swim => 0.95 + speed_tol_boost * 0.4,
            MoveKind::Fly => 1.25 + speed_tol_boost * 0.5,
            MoveKind::Climb => 0.65,
            MoveKind::Jump => 0.72 + speed_tol_boost * 0.45,
            MoveKind::Drop => 0.72 + speed_tol_boost * 0.5,
            _ => {
                if is_gap {
                    0.52 // Don't advance past gap takeoff until actually jumping!
                } else {
                    0.78 + speed_tol_boost * 0.65
                }
            }
        };
        let reach_y = match curr.move_kind {
            MoveKind::Swim => 1.20,
            MoveKind::Fly => 1.15,
            MoveKind::Climb => {
                if next.move_kind == MoveKind::Drop { 0.25 } else { 0.65 }
            }
            MoveKind::Drop => {
                if next.surface_y <= curr.surface_y + 0.15 {
                    6.5 // Clean step-off from multi-block drop ledges!
                } else {
                    1.15
                }
            }
            MoveKind::Jump => 1.45,
            _ => 0.85 + max_step * 0.35,
        };

        // Check if we already passed curr along segment curr -> next (velocity overshoot skipping!)
        let block_passed_along = (curr.move_kind == MoveKind::Jump && py < curr.surface_y - 0.35)
            || (next.move_kind == MoveKind::Jump && next.surface_y > py + max_step + 0.05);
        let seg_x = next.wx - curr.wx;
        let seg_z = next.wz - curr.wz;
        let seg_len_sq = seg_x * seg_x + seg_z * seg_z;
        let passed_along = if !is_gap && !curr_unclimbed && !block_passed_along && seg_len_sq > 0.25 && curr.move_kind != MoveKind::Climb {
            let proj = ((px - curr.wx) * seg_x + (pz - curr.wz) * seg_z) / seg_len_sq;
            let next_d = ((next.wx - px).powi(2) + (next.wz - pz).powi(2)).sqrt();
            let curr_d = dist_xz;
            proj > 0.35
                && next_d < curr_d + 0.25
                && next.surface_y <= py + max_step + 0.05
                && py - next.surface_y <= max_step + 0.85
        } else {
            false
        };

        let reached_curr = if curr_unclimbed {
            false
        } else if is_gap {
            // For a gap jump takeoff node, advance once we've landed near OR past the landing node on the platform!
            let ndx = next.wx - px;
            let ndz = next.wz - pz;
            let nd_xz = (ndx * ndx + ndz * ndz).sqrt();
            let jx = next.wx - curr.wx;
            let jz = next.wz - curr.wz;
            let jlen = (jx * jx + jz * jz).sqrt().max(1e-4);
            let along = ((px - curr.wx) * jx + (pz - curr.wz) * jz) / jlen;
            let perp = (((px - curr.wx) * jz - (pz - curr.wz) * jx) / jlen).abs();
            (nd_xz <= 0.90 || (along >= jlen - 0.55 && perp <= 2.4))
                && (next.surface_y - py).abs() <= 0.85
        } else if descending_climb {
            dist_xz <= 0.95 && py <= curr.surface_y + 0.35
        } else if curr.move_kind == MoveKind::Jump {
            dist_xz <= reach_xz && py >= curr.surface_y - 0.35 && py <= curr.surface_y + 1.45
        } else {
            (dist_xz <= reach_xz && dy <= reach_y) || passed_along
        };

        if reached_curr {
            cursor += 1;
        } else {
            break;
        }
    }

    // 1b. Stage 1 — Predictive Forward Re-Anchoring Scanner (handles knockbacks, lag glides, S-curve shortcuts,
    //     hill/parkour overshoots, and river drifts across up to +20 nodes without unsafe cliff/climb skipping!)
    if cursor + 1 < n {
        let c = &nodes[cursor];
        let c_dx = c.wx - px;
        let c_dz = c.wz - pz;
        let c_dist = (c_dx * c_dx + c_dz * c_dz).sqrt();

        // Forward path tangent at cursor
        let fwd_idx = (cursor + 3).min(n - 1);
        let tfx = nodes[fwd_idx].wx - c.wx;
        let tfz = nodes[fwd_idx].wz - c.wz;
        let tflen = (tfx * tfx + tfz * tfz).sqrt();
        let curr_is_behind = if tflen > 1e-4 {
            (c_dx * (tfx / tflen) + c_dz * (tfz / tflen)) < -0.10
        } else {
            false
        };
        let curr_against_vel = if speed_xz > 0.08 && c_dist > 0.05 {
            (vx * c_dx + vz * c_dz) / (speed_xz * c_dist) < -0.15
        } else {
            false
        };
        let pred_x = px + vx * 2.5;
        let pred_z = pz + vz * 2.5;

        let pbx_s = px.floor() as i32;
        let pbz_s = pz.floor() as i32;
        let player_in_water = world.is_water(pbx_s, (py + 0.2).floor() as i32, pbz_s)
            || world.is_water(pbx_s, (py - 0.3).floor() as i32, pbz_s);

        let scan_hi = (cursor + 20).min(n - 1);
        let mut saw_climb = c.move_kind == MoveKind::Climb;
        let mut saw_gap = false;
        let mut saw_high_climb = false;
        let mut rem_saved = 0.0_f64;
        let mut best_catch_j = cursor;
        let mut best_anchor_j = cursor;
        let mut best_anchor_score = f64::NEG_INFINITY;

        for j in (cursor + 1)..=scan_hi {
            let prev_n = &nodes[j - 1];
            let cand = &nodes[j];
            rem_saved += ((cand.wx - prev_n.wx).powi(2) + (cand.wz - prev_n.wz).powi(2)).sqrt();

            if cand.move_kind == MoveKind::Climb {
                saw_climb = true;
            }
            if is_gap_jump_pair(prev_n, cand) {
                saw_gap = true;
            }
            if !matches!(cand.move_kind, MoveKind::Swim | MoveKind::Fly)
                && cand.surface_y > py + max_step + 0.05
            {
                saw_high_climb = true;
            }

            let d_j = ((cand.wx - px).powi(2) + (cand.wz - pz).powi(2)).sqrt();
            if d_j > 14.5 {
                continue;
            }

            let catch_r = if !on_ground { 1.45 } else { 1.05 };
            let catch_y_hi = if !on_ground { 2.6 } else { 1.15 };

            // Case A: Direct proximity / airborne landing catch / parkour pillar overshoot
            let direct_catch = !saw_climb
                && d_j <= catch_r
                && py >= cand.surface_y - 0.35
                && py <= cand.surface_y + catch_y_hi
                && (!on_ground
                    || d_j <= 0.70
                    || is_corridor_clear_adv(world, px, py, pz, cand.wx, cand.surface_y, cand.wz, max_step, true));

            // Case B: Ground / Step / Safe-Downhill clear corridor
            let ground_corridor = !saw_climb
                && !saw_gap
                && (!saw_high_climb || py >= cand.surface_y - 0.35)
                && cand.surface_y <= py + max_step + 0.05
                && (py - cand.surface_y) <= 2.4
                && is_corridor_clear_adv(world, px, py, pz, cand.wx, cand.surface_y, cand.wz, max_step, true);

            // Case C: Water swim channel forward skip
            let swim_corridor = !saw_climb
                && cand.move_kind == MoveKind::Swim
                && player_in_water
                && (cand.surface_y - py).abs() <= 1.25
                && is_water_chord_clear(world, px, py, pz, cand.wx, cand.surface_y, cand.wz);

            // Case D: Far-side landing platform after a gap jump when already safely across
            let far_gap_catch = saw_gap
                && !saw_climb
                && cand.move_kind != MoveKind::Climb
                && cand.surface_y <= py + max_step + 0.05
                && (py - cand.surface_y) <= 1.35
                && is_corridor_clear_adv(world, px, py, pz, cand.wx, cand.surface_y, cand.wz, max_step, true);

            if !(direct_catch || ground_corridor || swim_corridor || far_gap_catch) {
                continue;
            }

            if direct_catch
                || ((ground_corridor || swim_corridor || far_gap_catch)
                    && d_j <= 1.85
                    && (curr_is_behind || curr_against_vel || d_j < c_dist * 0.90))
            {
                best_catch_j = j;
                continue;
            }

            // Off-route / displaced re-anchor: scale with jump boost & speed + open water
            let max_anchor_d = if swim_corridor {
                10.5
            } else {
                (3.90 + (eff_jump_reach - 1.25).max(0.0) * 1.4 + (speed_xz - 0.30).max(0.0) * 4.0).min(8.5)
            };
            if (curr_is_behind || curr_against_vel || c_dist > 1.35)
                && d_j <= max_anchor_d
                && (d_j < c_dist * 0.90 || curr_is_behind || curr_against_vel)
            {
                let vel_align = if speed_xz > 0.08 && d_j > 0.05 {
                    (vx * (cand.wx - px) + vz * (cand.wz - pz)) / (speed_xz * d_j)
                } else {
                    0.0
                };
                let d_pred_j = ((cand.wx - pred_x).powi(2) + (cand.wz - pred_z).powi(2)).sqrt();
                let sc = -d_j + vel_align * 0.85 + rem_saved.min(6.0) * 0.12 - (d_pred_j - d_j).max(0.0) * 0.25;
                if sc > best_anchor_score {
                    best_anchor_score = sc;
                    best_anchor_j = j;
                }
            }
        }

        let best_j = if best_catch_j > cursor { best_catch_j } else { best_anchor_j };
        if best_j > cursor {
            cursor = best_j;
        }
    }

    // 2. Determine active move kind & gap-jump geometry
    let cursor_node = &nodes[cursor];
    let next_node = if cursor + 1 < n { Some(&nodes[cursor + 1]) } else { None };

    // Determine whether the next transition is a jump/climb/drop/swim
    let active_idx = if let Some(nxt) = next_node {
        if matches!(nxt.move_kind, MoveKind::Jump | MoveKind::Drop | MoveKind::Climb | MoveKind::Swim | MoveKind::Fly) {
            cursor + 1
        } else {
            cursor
        }
    } else {
        cursor
    };
    let active_node = &nodes[active_idx];
    let mut active_kind = active_node.move_kind;

    // Lookahead pure-pursuit target along safe walkable chords
    let mut target_idx = active_idx;
    let is_gap = active_idx > 0
        && active_kind == MoveKind::Jump
        && is_gap_jump_pair(&nodes[active_idx - 1], active_node);

    let mut takeoff_x = if active_idx > 0 { nodes[active_idx - 1].wx } else { cursor_node.wx };
    let mut takeoff_y = if active_idx > 0 { nodes[active_idx - 1].surface_y } else { cursor_node.surface_y };
    let mut takeoff_z = if active_idx > 0 { nodes[active_idx - 1].wz } else { cursor_node.wz };
    let mut landing_y = active_node.surface_y;
    let mut jump_gap_dist = if active_idx > 0 {
        ((active_node.wx - takeoff_x).powi(2) + (active_node.wz - takeoff_z).powi(2)).sqrt()
    } else {
        0.0
    };

    let mild_drop = active_kind == MoveKind::Drop
        && active_node.surface_y >= py - 1.25
        && !(active_idx + 1 < n && is_gap_jump_pair(active_node, &nodes[active_idx + 1]));
    if matches!(active_kind, MoveKind::Walk | MoveKind::Step) || mild_drop {
        let max_look = (cursor + 12 + (speed_xz * 8.0) as usize).min(n - 1);
        let max_chord_xz = if speed_xz > 0.36 { 16.0 } else { 10.5 };
        let ground_ref_y = py;
        let mut prev_y = active_node.surface_y;
        for j in (cursor + 1)..=max_look {
            let cand = &nodes[j];
            let cand_mild_drop = cand.move_kind == MoveKind::Drop && cand.surface_y >= prev_y - 1.15;
            if !matches!(cand.move_kind, MoveKind::Walk | MoveKind::Step) && !cand_mild_drop {
                // Stop pure-pursuit right at takeoff block before a gap jump, cliff drop, or climb!
                break;
            }
            if ((cand.wx - px).powi(2) + (cand.wz - pz).powi(2)).sqrt() > max_chord_xz {
                break;
            }
            if j + 1 < n && is_gap_jump_pair(cand, &nodes[j + 1]) {
                if is_corridor_clear_adv(world, px, ground_ref_y, pz, cand.wx, cand.surface_y, cand.wz, max_step, true) {
                    target_idx = j;
                }
                break;
            }
            let dy_up = cand.surface_y - ground_ref_y;
            let dy_down = ground_ref_y - cand.surface_y;
            if dy_up > max_step + 0.15 || dy_down > 1.25 {
                break;
            }
            if is_corridor_clear_adv(world, px, ground_ref_y, pz, cand.wx, cand.surface_y, cand.wz, max_step, true) {
                target_idx = j;
                prev_y = cand.surface_y;
            } else {
                break;
            }
        }
        if mild_drop && target_idx > active_idx && nodes[target_idx].move_kind == MoveKind::Walk {
            active_kind = MoveKind::Walk;
        }
        // Check if we're walking onto a non-gap jump very soon -> keep active_kind = Walk/Step until close
    } else if active_kind == MoveKind::Swim {
        // Pure-pursuit along straight water channel
        let max_look = (active_idx + 10).min(n - 1);
        for j in (active_idx + 1)..=max_look {
            if nodes[j].move_kind != MoveKind::Swim {
                break;
            }
            if (nodes[j].surface_y - active_node.surface_y).abs() <= 0.5
                && is_water_chord_clear(world, px, py, pz, nodes[j].wx, nodes[j].surface_y, nodes[j].wz)
            {
                target_idx = j;
            } else {
                break;
            }
        }
    } else if active_kind == MoveKind::Fly {
        let max_look = (active_idx + 8).min(n - 1);
        for j in (active_idx + 1)..=max_look {
            if nodes[j].move_kind != MoveKind::Fly {
                break;
            }
            if is_fly_chord_clear(world, px, py, pz, nodes[j].wx, nodes[j].surface_y, nodes[j].wz) {
                target_idx = j;
            } else {
                break;
            }
        }
    }

    // Check if an explicit +1..+4 upward jump is just ahead along a straight approach -> EARLY JUMP LOOKAHEAD!
    let mut early_climb_jump_ready = false;
    let mut early_jump_wall_dist = f64::INFINITY;
    let mut early_jump_landing_y = py;
    if matches!(active_kind, MoveKind::Walk | MoveKind::Step | MoveKind::Jump) && !is_gap {
        let scan_end = (cursor + 4 + (speed_xz * 2.0) as usize).min(n - 1);
        let rem_nodes = n - 1 - cursor;
        let max_early_scan = if rem_nodes <= 8 { 2.0 } else { (2.30 + speed_xz * 2.4).min(3.8) };
        let max_early_activate = if rem_nodes <= 8 { 1.45 } else { (1.55 + speed_xz * 2.2).min(3.2) };
        for j in (cursor + 1)..=scan_end {
            let prev_n = &nodes[j - 1];
            let cand = &nodes[j];
            if cand.move_kind == MoveKind::Jump
                && !is_gap_jump_pair(prev_n, cand)
                && cand.surface_y > py + max_step
                && cand.surface_y <= py + eff_jump_reach + 0.15
            {
                let d_to_center = ((cand.wx - px).powi(2) + (cand.wz - pz).powi(2)).sqrt();
                let dist_to_wall = (d_to_center - 0.80).max(0.0);
                // Verify player has clear headroom and straight approach toward the upward block
                if dist_to_wall <= max_early_scan
                    && world.is_air_clear_for_jump(px.floor() as i32, (py + 2.1).floor() as i32, pz.floor() as i32)
                {
                    early_climb_jump_ready = true;
                    early_jump_wall_dist = dist_to_wall;
                    early_jump_landing_y = cand.surface_y;
                    if active_kind != MoveKind::Jump && dist_to_wall <= max_early_activate {
                        active_kind = MoveKind::Jump;
                        target_idx = j;
                        takeoff_x = prev_n.wx;
                        takeoff_y = prev_n.surface_y;
                        takeoff_z = prev_n.wz;
                        landing_y = cand.surface_y;
                        jump_gap_dist = ((cand.wx - takeoff_x).powi(2) + (cand.wz - takeoff_z).powi(2)).sqrt();
                    }
                    break;
                }
            }
            if !matches!(cand.move_kind, MoveKind::Walk | MoveKind::Step) {
                break;
            }
        }
    }

    let tgt = &nodes[target_idx];

    // 3. Runway straightness, macro turn angles, low ceiling, safe downhill & HEAD-HITTER detection
    let mut straight_runway_nodes = 0usize;
    let mut upcoming_turn_deg = 0.0_f64;
    let mut near_turn_deg = 0.0_f64;
    let mut sprint_jump_runway_dist = 0.0_f64;
    let mut step_wall_deadzone = false;
    let mut low_ceiling_ahead = false;
    let mut head_hitter_count = 0usize;
    let mut head_hitter_checked = 0usize;

    let pbx = px.floor() as i32;
    let pby = (py + 0.1).floor() as i32;
    let pbz = pz.floor() as i32;
    if !world.is_passable(pbx, pby + 2, pbz) {
        low_ceiling_ahead = true;
    }
    if world.has_head_hitter_ceiling(pbx, pby, pbz, py) {
        head_hitter_count += 1;
        head_hitter_checked += 1;
    }

    let max_run_scan = (cursor + 10).min(n - 1);
    let mut vec0: Option<(f64, f64)> = None;
    for j in (cursor + 1)..=max_run_scan {
        let b = &nodes[j];
        let dx0 = b.wx - px;
        let dz0 = b.wz - pz;
        let d0 = (dx0 * dx0 + dz0 * dz0).sqrt();
        if d0 >= 2.6 {
            vec0 = Some((dx0 / d0, dz0 / d0));
            break;
        }
    }
    if vec0.is_none() {
        let dx0 = tgt.wx - px;
        let dz0 = tgt.wz - pz;
        let d0 = (dx0 * dx0 + dz0 * dz0).sqrt();
        if d0 > 0.15 {
            vec0 = Some((dx0 / d0, dz0 / d0));
        }
    }

    let mut anc_x = px;
    let mut anc_z = pz;
    let mut prev_run_y = py;
    let mut straight_open = true;
    let mut sj_runway_open = !has_nearby_bamboo_or_hazard(world, pbx, pby, pbz);
    let mut upcoming_cliff_drop_soon = false;
    let mut upcoming_talisman_step_soon = false;
    let mut downhill_all_safe_55 = true;

    for j in (cursor + 1)..=max_run_scan {
        let a = &nodes[j - 1];
        let b = &nodes[j];
        let along_d = ((b.wx - px).powi(2) + (b.wz - pz).powi(2)).sqrt();

        if let Some((v0x, v0z)) = vec0 {
            let mut chord_ang = 0.0_f64;
            let cdx = b.wx - anc_x;
            let cdz = b.wz - anc_z;
            let clen = (cdx * cdx + cdz * cdz).sqrt();
            if clen >= 2.8 {
                let ux = cdx / clen;
                let uz = cdz / clen;
                let dot = (v0x * ux + v0z * uz).clamp(-1.0, 1.0);
                chord_ang = dot.acos().to_degrees();
                anc_x = b.wx;
                anc_z = b.wz;
            }
            let ray_ang = if along_d >= 2.6 {
                let rux = (b.wx - px) / along_d;
                let ruz = (b.wz - pz) / along_d;
                let dot = (v0x * rux + v0z * ruz).clamp(-1.0, 1.0);
                dot.acos().to_degrees()
            } else {
                0.0
            };
            let ang_eff = chord_ang.max(ray_ang);
            if along_d <= 8.0 && ang_eff > upcoming_turn_deg {
                upcoming_turn_deg = ang_eff;
            }
            if along_d <= 5.0 && ang_eff > near_turn_deg {
                near_turn_deg = ang_eff;
            }
        }

        if along_d <= 3.2 && !world.is_passable(b.x, b.y + 2, b.z) {
            low_ceiling_ahead = true;
        }
        if along_d <= 5.5 {
            if (py - b.surface_y) > 1.35 {
                upcoming_cliff_drop_soon = true;
            }
            if (py - b.surface_y) > 1.25
                || world.is_hazard(b.x, b.y, b.z)
                || world.is_lily_pad(b.x, b.y, b.z)
                || world.traversal_penalty(b.x, b.y, b.z) >= 2.0
            {
                downhill_all_safe_55 = false;
            }
        }
        if max_step > 0.75
            && along_d <= 5.2
            && (b.surface_y - py) > 0.65
        {
            upcoming_talisman_step_soon = true;
        }
        if along_d <= 4.0 && matches!(b.move_kind, MoveKind::Walk | MoveKind::Step) {
            head_hitter_checked += 1;
            if world.has_head_hitter_ceiling(b.x, b.y, b.z, b.surface_y) {
                head_hitter_count += 1;
            }
        }

        if sj_runway_open {
            if matches!(b.move_kind, MoveKind::Climb | MoveKind::Swim | MoveKind::Fly)
                || is_gap_jump_pair(a, b)
                || world.is_lily_pad(b.x, b.y, b.z)
                || world.is_hazard(b.x, b.y, b.z)
                || world.traversal_penalty(b.x, b.y, b.z) >= 2.0
                || near_turn_deg >= 52.0
                || (along_d <= 4.5 && has_nearby_bamboo_or_hazard(world, b.x, b.y, b.z))
            {
                sj_runway_open = false;
            } else if b.move_kind == MoveKind::Jump {
                if b.surface_y > py + max_step {
                    let wall_dist = (along_d - 0.80).max(0.0);
                    if wall_dist > 2.15 && wall_dist < 4.25 {
                        step_wall_deadzone = true;
                    }
                }
                sj_runway_open = false;
            } else if b.move_kind == MoveKind::Step && (b.surface_y - py) > 0.55 {
                sj_runway_open = false;
            } else if b.move_kind == MoveKind::Drop && (py - b.surface_y) > 1.25 {
                sj_runway_open = false;
            } else {
                sprint_jump_runway_dist = along_d;
            }
        }

        if straight_open {
            if b.move_kind == MoveKind::Walk
                && (b.surface_y - prev_run_y).abs() <= 0.15
                && near_turn_deg < 42.0
                && !world.is_lily_pad(b.x, b.y, b.z)
            {
                straight_runway_nodes += 1;
                prev_run_y = b.surface_y;
            } else {
                straight_open = false;
            }
        }
    }

    // Active head-hitter runway: player MUST already be under a 2-high ceiling (never jump into a tunnel lintel!)
    let overhead_is_hh = world.has_head_hitter_ceiling(pbx, pby, pbz, py);
    let head_hitter_runway = overhead_is_hh
        && head_hitter_count >= 2
        && head_hitter_checked >= 2
        && straight_runway_nodes >= 1
        && near_turn_deg < 35.0
        && !is_gap;

    // 4. Tight 1x1 pillar landing, upcoming jump, steep climb chain, drop-before-gap, lily pads & sprint-swim depth
    let tight_gap_landing = is_gap && is_tight_landing(world, active_node);
    let mut upcoming_jump_soon = false;
    let mut upcoming_gap_jump_soon = false;
    let mut drop_before_gap_jump = false;
    for j in (cursor + 1)..=(cursor + 3).min(n - 1) {
        if nodes[j].move_kind == MoveKind::Jump {
            upcoming_jump_soon = true;
            if active_kind == MoveKind::Drop && is_gap_jump_pair(&nodes[j - 1], &nodes[j]) {
                drop_before_gap_jump = true;
            }
            break;
        }
    }
    for j in (cursor + 1)..=(cursor + 4).min(n - 1) {
        if is_gap_jump_pair(&nodes[j - 1], &nodes[j]) {
            let take_d = ((nodes[j - 1].wx - px).powi(2) + (nodes[j - 1].wz - pz).powi(2)).sqrt();
            if take_d <= 4.8 {
                upcoming_gap_jump_soon = true;
                break;
            }
        }
    }
    let safe_downhill_jump_ok = active_kind == MoveKind::Drop
        && !drop_before_gap_jump
        && !upcoming_gap_jump_soon
        && !upcoming_jump_soon
        && !upcoming_cliff_drop_soon
        && sprint_jump_runway_dist >= 2.6
        && downhill_all_safe_55;

    let mut climb_jumps = 0;
    for j in cursor..=(cursor + 4).min(n - 1) {
        if nodes[j].move_kind == MoveKind::Jump && j > 0 && nodes[j].surface_y > nodes[j - 1].surface_y + 0.55 {
            climb_jumps += 1;
        }
    }
    let steep_climb_chain = climb_jumps >= 2;

    // Check water swim mode: surface target vs 1-block-submerged sprint-swim depth!
    let swim_surface_target = active_kind == MoveKind::Swim
        && !world.is_water(tgt.x, tgt.y + 1, tgt.z);
    let mut swim_nodes_ahead = 0usize;
    let mut deep_water_ahead = true;
    if active_kind == MoveKind::Swim {
        for j in active_idx..=(active_idx + 4).min(n - 1) {
            if nodes[j].move_kind != MoveKind::Swim {
                break;
            }
            swim_nodes_ahead += 1;
            let nj = &nodes[j];
            let has_2_deep = (world.is_water(nj.x, nj.y, nj.z) && world.is_water(nj.x, nj.y + 1, nj.z))
                || (world.is_water(nj.x, nj.y, nj.z) && world.is_water(nj.x, nj.y - 1, nj.z));
            if !has_2_deep {
                deep_water_ahead = false;
            }
        }
    }
    // Only engage horizontal sprint-swim pose when NOT climbing a vertical waterfall!
    let vertical_waterfall_climb = active_kind == MoveKind::Swim && tgt.surface_y > py + 1.05;
    let sprint_swim_depth_ok = active_kind == MoveKind::Swim
        && !vertical_waterfall_climb
        && deep_water_ahead
        && swim_nodes_ahead >= 2;

    let on_lily_pad_chain = world.is_lily_pad(pbx, pby, pbz)
        || world.is_lily_pad(tgt.x, tgt.y, tgt.z);

    SkipResult {
        cursor_index: cursor,
        target_index: target_idx,
        target_x: tgt.wx,
        target_y: tgt.surface_y,
        target_z: tgt.wz,
        active_kind,
        straight_runway_nodes,
        upcoming_turn_deg,
        near_turn_deg,
        sprint_jump_runway_dist,
        low_ceiling_ahead,
        head_hitter_runway,
        gap_jump: is_gap,
        upcoming_gap_jump_soon,
        step_wall_deadzone,
        safe_downhill_jump_ok,
        upcoming_cliff_drop_soon,
        upcoming_talisman_step_soon,
        takeoff_x,
        takeoff_y,
        takeoff_z,
        jump_gap_dist,
        tight_gap_landing,
        upcoming_jump_soon,
        landing_y,
        swim_surface_target,
        sprint_swim_depth_ok,
        drop_before_gap_jump,
        steep_climb_chain,
        early_climb_jump_ready,
        early_jump_wall_dist,
        early_jump_landing_y,
        on_lily_pad_chain,
    }
}

#[inline]
pub fn is_gap_jump_pair(a: &RouteNode, b: &RouteNode) -> bool {
    b.move_kind == MoveKind::Jump && ((b.x - a.x).abs() > 1 || (b.z - a.z).abs() > 1)
}

fn is_tight_landing(world: &dyn VoxelWorld, land: &RouteNode) -> bool {
    let mut adj_stand = 0;
    for (ox, oz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        if world.is_standable(land.x + ox, land.y, land.z + oz) {
            adj_stand += 1;
        }
    }
    adj_stand <= 1
}

#[inline]
fn has_nearby_bamboo_or_hazard(world: &dyn VoxelWorld, bx: i32, by: i32, bz: i32) -> bool {
    for ox in -1..=1 {
        for oz in -1..=1 {
            if world.is_bamboo(bx + ox, by, bz + oz)
                || world.is_bamboo(bx + ox, by + 1, bz + oz)
                || world.is_hazard(bx + ox, by, bz + oz)
                || world.is_hazard(bx + ox, by + 1, bz + oz)
            {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn is_corridor_clear_adv(
    world: &dyn VoxelWorld,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
    max_step: f64,
    allow_safe_drop: bool,
) -> bool {
    let dx = x1 - x0;
    let dz = z1 - z0;
    let dist = (dx * dx + dz * dz).sqrt();
    if dist < 0.15 {
        return true;
    }
    let ux = dx / dist;
    let uz = dz / dist;
    let rx = -uz;
    let rz = ux;

    let sx0 = x0.floor() as i32;
    let sy0 = (y0 + 0.1).floor() as i32;
    let sz0 = z0.floor() as i32;
    let sx1 = x1.floor() as i32;
    let sy1 = (y1 + 0.1).floor() as i32;
    let sz1 = z1.floor() as i32;
    let max_pen = world
        .traversal_penalty(sx0, sy0, sz0)
        .max(world.traversal_penalty(sx1, sy1, sz1));
    let guard_cobweb = max_pen < 4.0;

    let steps = ((dist / 0.30).ceil() as usize).max(2);
    let mut prev_surf = y0;
    let mut prev_bx = sx0;
    let mut prev_bz = sz0;

    for k in 1..=steps {
        let t = k as f64 / steps as f64;
        let sx = x0 + dx * t;
        let sz = z0 + dz * t;
        let bx = sx.floor() as i32;
        let bz = sz.floor() as i32;
        let ref_y = prev_surf.floor() as i32;

        let mut found = None;
        for oy in [0, 1, -1] {
            let cy = ref_y + oy;
            let s = world.standing_surface_y(bx, cy, bz);
            let step_ok = if allow_safe_drop {
                !s.is_nan() && (s - prev_surf) <= max_step + 0.02 && (prev_surf - s) <= 1.15
            } else {
                !s.is_nan() && (s - prev_surf).abs() <= max_step + 0.02
            };
            if step_ok {
                found = Some((cy, s));
                break;
            }
        }
        let Some((by, surf)) = found else {
            return false;
        };
        let feet_y = (surf + 0.05).floor() as i32;
        if world.is_hazard(bx, feet_y, bz)
            || world.is_hazard(bx, feet_y + 1, bz)
            || world.traversal_penalty(bx, by, bz) > max_pen + 0.01
            || world.traversal_penalty(bx, by + 1, bz) > max_pen + 0.01
            || world.is_vine(bx, by, bz)
            || world.is_vine(bx, by + 1, bz)
            || !world.bamboo_corridor_width_ok(bx, by, bz)
        {
            return false;
        }
        // Check shifted bamboo stalk AABBs in the 3x3 neighborhood of (sx, sz)
        for ox in -1..=1 {
            for oz in -1..=1 {
                let bbx = bx + ox;
                let bbz = bz + oz;
                if world.is_bamboo(bbx, by, bbz) || world.is_bamboo(bbx, by + 1, bbz) {
                    let (bo_x, bo_z) = world.bamboo_offset_xz(bbx, by, bbz);
                    let stalk_x = bbx as f64 + 0.5 + bo_x as f64;
                    let stalk_z = bbz as f64 + 0.5 + bo_z as f64;
                    if (sx - stalk_x).abs() < 0.44 && (sz - stalk_z).abs() < 0.44 {
                        return false;
                    }
                }
            }
        }
        if (bx != prev_bx || bz != prev_bz)
            && !world.has_vertical_clearance(prev_bx, prev_bz, prev_surf, bx, bz, surf)
        {
            return false;
        }

        for sign in [-1.0_f64, 1.0_f64] {
            let shx = (sx + rx * SHOULDER_HALF_W * sign).floor() as i32;
            let shz = (sz + rz * SHOULDER_HALF_W * sign).floor() as i32;
            if shx != bx || shz != bz {
                if world.is_hazard(shx, by, shz)
                    || world.is_hazard(shx, by + 1, shz)
                    || world.is_hazard(shx, feet_y, shz)
                    || world.is_hazard(shx, feet_y + 1, shz)
                    || world.is_fence_or_tall_barrier(shx, by - 1, shz)
                    || world.is_bamboo(shx, by, shz)
                    || world.is_bamboo(shx, by + 1, shz)
                    || !world.is_passable(shx, by + 1, shz)
                {
                    return false;
                }
                let sh_h = world.collision_height(shx, by, shz);
                if (by as f64 + sh_h) > prev_surf.min(surf) + 0.56 {
                    return false;
                }
                if surf > by as f64 + 0.25 && !world.is_passable(shx, by + 2, shz) {
                    return false;
                }
                if !world.is_solid_support(shx, by - 1, shz)
                    && !world.is_solid_support(shx, by, shz)
                    && !world.is_solid_support(shx, by - 2, shz)
                {
                    return false;
                }
            }
            if guard_cobweb {
                let cx = (sx + rx * COBWEB_MARGIN * sign).floor() as i32;
                let cz = (sz + rz * COBWEB_MARGIN * sign).floor() as i32;
                if world.traversal_penalty(cx, by, cz) >= 4.0
                    || world.traversal_penalty(cx, by + 1, cz) >= 4.0
                {
                    return false;
                }
            }
        }
        prev_surf = surf;
        prev_bx = bx;
        prev_bz = bz;
    }
    true
}

fn is_water_chord_clear(
    world: &dyn VoxelWorld,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
) -> bool {
    let dist = ((x1 - x0).powi(2) + (z1 - z0).powi(2)).sqrt();
    let steps = ((dist / 0.45).ceil() as usize).max(2);
    for k in 1..=steps {
        let t = k as f64 / steps as f64;
        let bx = (x0 + (x1 - x0) * t).floor() as i32;
        let by = (y0 + (y1 - y0) * t).floor() as i32;
        let bz = (z0 + (z1 - z0) * t).floor() as i32;
        if !world.is_sprint_swimmable(bx, by, bz) {
            return false;
        }
    }
    true
}

fn is_fly_chord_clear(
    world: &dyn VoxelWorld,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
) -> bool {
    let dist = ((x1 - x0).powi(2) + (y1 - y0).powi(2) + (z1 - z0).powi(2)).sqrt();
    let steps = ((dist / 0.50).ceil() as usize).max(2);
    for k in 1..=steps {
        let t = k as f64 / steps as f64;
        let bx = (x0 + (x1 - x0) * t).floor() as i32;
        let by = (y0 + (y1 - y0) * t).floor() as i32;
        let bz = (z0 + (z1 - z0) * t).floor() as i32;
        if !world.is_flyable(bx, by, bz) {
            return false;
        }
    }
    true
}

fn empty_skip(px: f64, py: f64, pz: f64) -> SkipResult {
    SkipResult {
        cursor_index: 0,
        target_index: 0,
        target_x: px,
        target_y: py,
        target_z: pz,
        active_kind: MoveKind::Walk,
        straight_runway_nodes: 0,
        upcoming_turn_deg: 0.0,
        near_turn_deg: 0.0,
        sprint_jump_runway_dist: 0.0,
        low_ceiling_ahead: false,
        head_hitter_runway: false,
        gap_jump: false,
        upcoming_gap_jump_soon: false,
        step_wall_deadzone: false,
        safe_downhill_jump_ok: false,
        upcoming_cliff_drop_soon: false,
        upcoming_talisman_step_soon: false,
        takeoff_x: px,
        takeoff_y: py,
        takeoff_z: pz,
        jump_gap_dist: 0.0,
        tight_gap_landing: false,
        upcoming_jump_soon: false,
        landing_y: py,
        swim_surface_target: false,
        sprint_swim_depth_ok: false,
        drop_before_gap_jump: false,
        steep_climb_chain: false,
        early_climb_jump_ready: false,
        early_jump_wall_dist: f64::INFINITY,
        early_jump_landing_y: py,
        on_lily_pad_chain: false,
    }
}
