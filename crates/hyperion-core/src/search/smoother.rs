//! Voxel-verified Any-Angle String-Pulling / Corridor Smoother (Theta*-style post-processor).
//!
//! Eliminates robotic 45°/90° grid kinks by pulling walkable `WALK`/`STEP` segments into smooth
//! straight any-angle chords verified for:
//! - exact `standing_surface_y` continuity within `max_step_height`
//! - `0.32m` left/right shoulder clearance + headroom (respecting `FLAG_TOP_HALF_ONLY`)
//! - `0.72m` cobweb / sweet-berry avoidance buffer
//! - exact shifted bamboo corridor clearance
//! - preserving all pinned `JUMP`, `DROP`, `CLIMB`, `SWIM`, `FLY`, and sharp-turn vertices!

use crate::search::types::{MoveKind, RouteNode};
use crate::voxel::VoxelWorld;

const SHOULDER_HALF_W: f64 = 0.35;
const COBWEB_BUFFER: f64 = 0.72;
const SAMPLE_STEP: f64 = 0.30;

/// Relaxes continuous `WALK`/`STEP` runs into clean any-angle chords while keeping intermediate
/// nodes spaced at most `max_seg_len` (~5.0 blocks) so `NodeSkipper` & `HumanLookSteerer` retain
/// dense surface elevation awareness along smooth curves.
pub fn smooth_any_angle(
    nodes: &[RouteNode],
    world: &dyn VoxelWorld,
    max_step_height: f32,
) -> Vec<RouteNode> {
    if nodes.len() <= 3 {
        return nodes.to_vec();
    }

    let n = nodes.len();
    let mut out = Vec::with_capacity(n);
    out.push(nodes[0]);

    let mut i = 0usize;
    while i < n - 1 {
        // Pin non-walk/step transitions so jumps, drops, climbs, swims, and flight stay bit-exact!
        if !is_smoothable(&nodes[i]) || !is_smoothable(&nodes[i + 1]) {
            i += 1;
            out.push(nodes[i]);
            continue;
        }

        // Try pulling the chord as far ahead as possible within this smoothable run (up to 10 nodes)
        let mut furthest = i + 1;
        let scan_max = (i + 10).min(n - 1);
        for j in (i + 2)..=scan_max {
            if !is_smoothable(&nodes[j]) {
                break;
            }
            // Don't pull a single chord across large elevation rises/drops (keeps ramps densely sampled!)
            if (nodes[j].surface_y - nodes[i].surface_y).abs() > max_step_height as f64 + 0.05 {
                break;
            }
            // Cap max chord span to 6.0 blocks so segment spacing stays tight & human
            let cd_sq = (nodes[j].wx - nodes[i].wx).powi(2) + (nodes[j].wz - nodes[i].wz).powi(2);
            if cd_sq > 36.0 {
                break;
            }
            // Don't skip past a node right before a gap jump or climb (preserve takeoff alignment!)
            if j + 1 < n && is_takeoff_pin(&nodes[j], &nodes[j + 1]) {
                if chord_walkable(world, &nodes[i], &nodes[j], max_step_height as f64) {
                    furthest = j;
                }
                break;
            }
            if chord_walkable(world, &nodes[i], &nodes[j], max_step_height as f64) {
                furthest = j;
            } else {
                break;
            }
        }

        if furthest > i + 1 {
            // Emit smooth interpolated sub-block nodes along the verified chord (~1.5 block spacing)
            // so spline gaze & cursor advancement stay silky without grid staircases.
            let a = nodes[i];
            let b = nodes[furthest];
            let dx = b.wx - a.wx;
            let dz = b.wz - a.wz;
            let dist = (dx * dx + dz * dz).sqrt();
            let sub_segs = ((dist / 1.8).ceil() as usize).max(1);
            for s in 1..sub_segs {
                let t = s as f64 / sub_segs as f64;
                let wx = a.wx + dx * t;
                let wz = a.wz + dz * t;
                let bx = wx.floor() as i32;
                let bz = wz.floor() as i32;
                let est_y = (a.surface_y + (b.surface_y - a.surface_y) * t).floor() as i32;
                if let Some((ry, rsurf)) = resolve_local_surface(world, bx, est_y, bz) {
                    let kind = if (rsurf - out.last().unwrap().surface_y).abs() > 0.05 {
                        MoveKind::Step
                    } else {
                        MoveKind::Walk
                    };
                    out.push(RouteNode {
                        x: bx,
                        y: ry,
                        z: bz,
                        surface_y: rsurf,
                        move_kind: kind,
                        wx,
                        wz,
                    });
                }
            }
            out.push(b);
            i = furthest;
        } else {
            i += 1;
            out.push(nodes[i]);
        }
    }

    nudge_waypoints_for_clearance(&mut out, world, max_step_height);
    out
}

/// Pushes interior ground waypoints up to `0.26m` away from one-sided trees, walls, fences,
/// bamboo, and hazards so high-speed paths glide through comfortable open clearance.
pub fn nudge_waypoints_for_clearance(
    nodes: &mut [RouteNode],
    world: &dyn VoxelWorld,
    max_step_height: f32,
) {
    let n = nodes.len();
    if n < 3 {
        return;
    }
    let max_step = max_step_height as f64;
    let orig: Vec<RouteNode> = nodes.to_vec();

    for i in 1..(n - 1) {
        let prev = orig[i - 1];
        let curr = orig[i];
        let next = orig[i + 1];

        if !is_smoothable(&prev) || !is_smoothable(&curr) || !is_smoothable(&next) {
            continue;
        }
        if world.is_lily_pad(curr.x, curr.y, curr.z)
            || world.traversal_penalty(curr.x, curr.y, curr.z) >= 2.0
        {
            continue;
        }

        let tx_raw = next.wx - prev.wx;
        let tz_raw = next.wz - prev.wz;
        let t_len = (tx_raw * tx_raw + tz_raw * tz_raw).sqrt();
        if t_len < 0.2 {
            continue;
        }
        let tx = tx_raw / t_len;
        let tz = tz_raw / t_len;
        let rx = -tz;
        let rz = tx;

        let base_by = curr.surface_y.floor() as i32;
        let probe_blocked = |lat_dist: f64| -> bool {
            let px = (curr.wx + rx * lat_dist).floor() as i32;
            let pz = (curr.wz + rz * lat_dist).floor() as i32;
            if px == curr.x && pz == curr.z {
                return false;
            }
            !world.is_passable(px, base_by + 1, pz)
                || world.collision_height(px, base_by, pz) > 0.56
                || world.is_hazard(px, base_by, pz)
                || world.is_hazard(px, base_by + 1, pz)
                || world.is_bamboo(px, base_by, pz)
                || world.is_bamboo(px, base_by + 1, pz)
                || world.is_fence_or_tall_barrier(px, base_by - 1, pz)
                || world.traversal_penalty(px, base_by, pz) >= 4.0
        };

        let left_blocked = probe_blocked(-0.68);
        let right_blocked = probe_blocked(0.68);
        if left_blocked == right_blocked {
            continue;
        }

        let sign = if left_blocked { 1.0 } else { -1.0 };
        let mut nx = curr.wx + sign * rx * 0.26;
        let mut nz = curr.wz + sign * rz * 0.26;
        nx = nx.clamp(curr.x as f64 + 0.22, curr.x as f64 + 0.78);
        nz = nz.clamp(curr.z as f64 + 0.22, curr.z as f64 + 0.78);

        let nbx = nx.floor() as i32;
        let nbz = nz.floor() as i32;
        let Some((ry, rsurf)) = resolve_step_surface(world, nbx, base_by, nbz, curr.surface_y, max_step) else {
            continue;
        };
        if !world.has_vertical_clearance(curr.x, curr.z, curr.surface_y, nbx, nbz, rsurf) {
            continue;
        }

        // Verify 0.35m shoulders around nudged point & no cliff drop on the escape side
        let mut safe = true;
        for sh_sign in [-1.0_f64, 1.0_f64] {
            let sx = (nx + rx * SHOULDER_HALF_W * sh_sign).floor() as i32;
            let sz = (nz + rz * SHOULDER_HALF_W * sh_sign).floor() as i32;
            if world.is_hazard(sx, ry, sz)
                || world.is_hazard(sx, ry + 1, sz)
                || world.is_bamboo(sx, ry, sz)
                || world.is_bamboo(sx, ry + 1, sz)
                || world.is_fence_or_tall_barrier(sx, ry - 1, sz)
                || !world.is_passable(sx, ry + 1, sz)
                || world.collision_height(sx, ry, sz) > 0.56
                || world.traversal_penalty(sx, ry, sz) >= 4.0
            {
                safe = false;
                break;
            }
        }
        if safe {
            let drop_x = (nx + sign * rx * 0.80).floor() as i32;
            let drop_z = (nz + sign * rz * 0.80).floor() as i32;
            if !world.is_solid_support(drop_x, ry - 1, drop_z)
                && !world.is_solid_support(drop_x, ry, drop_z)
                && !world.is_solid_support(drop_x, ry - 2, drop_z)
            {
                safe = false;
            }
        }
        if safe {
            nodes[i].wx = nx;
            nodes[i].wz = nz;
            nodes[i].y = ry;
            nodes[i].surface_y = rsurf;
        }
    }
}

#[inline(always)]
fn is_smoothable(node: &RouteNode) -> bool {
    matches!(node.move_kind, MoveKind::Walk | MoveKind::Step)
}

#[inline(always)]
fn is_takeoff_pin(curr: &RouteNode, next: &RouteNode) -> bool {
    matches!(
        next.move_kind,
        MoveKind::Jump | MoveKind::Climb | MoveKind::Drop | MoveKind::Swim
    ) || (next.x - curr.x).abs() > 1
        || (next.z - curr.z).abs() > 1
}

/// Verifies that walking straight from `a` to `b` stays on safe standable footing with full
/// shoulder clearance, headroom, cobweb buffer, and `max_step_height` step continuity.
fn chord_walkable(
    world: &dyn VoxelWorld,
    a: &RouteNode,
    b: &RouteNode,
    max_step_height: f64,
) -> bool {
    let dx = b.wx - a.wx;
    let dz = b.wz - a.wz;
    let dist = (dx * dx + dz * dz).sqrt();
    if dist < 0.1 {
        return true;
    }
    let ux = dx / dist;
    let uz = dz / dist;
    let rx = -uz;
    let rz = ux;

    let max_endpoint_pen = world
        .traversal_penalty(a.x, a.y, a.z)
        .max(world.traversal_penalty(b.x, b.y, b.z));
    let enforce_cobweb_margin = max_endpoint_pen < 4.0;

    let steps = ((dist / SAMPLE_STEP).ceil() as usize).max(2);
    let mut prev_surf = a.surface_y;
    let mut prev_bx = a.x;
    let mut prev_bz = a.z;

    for k in 1..=steps {
        let t = k as f64 / steps as f64;
        let sx = a.wx + dx * t;
        let sz = a.wz + dz * t;
        let bx = sx.floor() as i32;
        let bz = sz.floor() as i32;
        let ref_y = prev_surf.floor() as i32;

        let Some((by, surf)) = resolve_step_surface(world, bx, ref_y, bz, prev_surf, max_step_height)
        else {
            return false;
        };

        // Don't smooth across lily pads (tiny edges over water) or ice corners
        if world.is_lily_pad(bx, by, bz) {
            return false;
        }
        if world.traversal_penalty(bx, by, bz) > max_endpoint_pen + 0.01
            || world.traversal_penalty(bx, by + 1, bz) > max_endpoint_pen + 0.01
        {
            return false;
        }
        if world.is_vine(bx, by, bz) || world.is_vine(bx, by + 1, bz) {
            return false;
        }
        if !world.bamboo_corridor_width_ok(bx, by, bz) {
            return false;
        }
        if (bx != prev_bx || bz != prev_bz)
            && !world.has_vertical_clearance(prev_bx, prev_bz, prev_surf, bx, bz, surf)
        {
            return false;
        }

        // Check left/right shoulders at 0.32m
        for sign in [-1.0_f64, 1.0_f64] {
            let shx = (sx + rx * SHOULDER_HALF_W * sign).floor() as i32;
            let shz = (sz + rz * SHOULDER_HALF_W * sign).floor() as i32;
            if shx != bx || shz != bz {
                if world.is_hazard(shx, by, shz)
                    || world.is_hazard(shx, by + 1, shz)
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
                    // Cliff edge within shoulder width: don't cut corner!
                    return false;
                }
            }
            if enforce_cobweb_margin {
                let cx = (sx + rx * COBWEB_BUFFER * sign).floor() as i32;
                let cz = (sz + rz * COBWEB_BUFFER * sign).floor() as i32;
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

    (prev_surf - b.surface_y).abs() <= max_step_height
}

#[inline]
fn resolve_local_surface(world: &dyn VoxelWorld, x: i32, ref_y: i32, z: i32) -> Option<(i32, f64)> {
    for oy in [0, 1, -1] {
        let cy = ref_y + oy;
        let s = world.standing_surface_y(x, cy, z);
        if !s.is_nan() {
            return Some((cy, s));
        }
    }
    None
}

#[inline]
fn resolve_step_surface(
    world: &dyn VoxelWorld,
    x: i32,
    ref_y: i32,
    z: i32,
    prev_surf: f64,
    max_step: f64,
) -> Option<(i32, f64)> {
    for oy in [0, 1, -1] {
        let cy = ref_y + oy;
        let s = world.standing_surface_y(x, cy, z);
        if !s.is_nan() && (s - prev_surf).abs() <= max_step + 0.01 {
            return Some((cy, s));
        }
    }
    None
}
