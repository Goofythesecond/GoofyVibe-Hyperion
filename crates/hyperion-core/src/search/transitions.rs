//! Shared ground, step-talisman, head-hitter, parkour (with collinear pillar skip),
//! controlled drop, ladder/vine climb, and sprint-swim edge expansion.

use std::cell::RefCell;

use crate::config::SpeedRegime;
use crate::math::{BlockPos3i, DX_8, DZ_8, clamp_f32, pack_pos, tie_jitter};
use crate::search::types::{MoveKind, RouteQuery};
use crate::voxel::VoxelWorld;

const META_SIZE: usize = 8192;

struct CellMetaCache {
    keys: Vec<u64>,
    stamps: Vec<u32>,
    move_pen: Vec<f32>,
    wall_cnt: Vec<i8>,
    epoch: u32,
}

impl CellMetaCache {
    fn new() -> Self {
        Self {
            keys: vec![0; META_SIZE],
            stamps: vec![0; META_SIZE],
            move_pen: vec![0.0; META_SIZE],
            wall_cnt: vec![-1; META_SIZE],
            epoch: 1,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamps.fill(0);
            self.epoch = 1;
        }
    }
}

thread_local! {
    static META_CACHE: RefCell<CellMetaCache> = RefCell::new(CellMetaCache::new());
}

#[inline]
pub fn reset_transition_cache() {
    META_CACHE.with(|c| c.borrow_mut().reset());
}

#[inline]
fn mix_meta_slot(x: i32, y: i32, z: i32) -> usize {
    (((x.wrapping_mul(73_856_093))
        ^ (y.wrapping_mul(19_349_663))
        ^ (z.wrapping_mul(83_492_791))) as usize)
        & (META_SIZE - 1)
}

#[allow(clippy::too_many_arguments)]
fn edge_extra_cost(
    world: &dyn VoxelWorld,
    query: &RouteQuery,
    cx: i32,
    cy: i32,
    cz: i32,
    nx: i32,
    ny: i32,
    nz: i32,
    to_surf: f64,
    include_wall_cost: bool,
    straight_dir: bool,
) -> f32 {
    let key = pack_pos(nx, ny, nz);
    let slot = mix_meta_slot(nx, ny, nz);

    let (wall, mut move_pen) = META_CACHE.with(|cell| {
        let mut meta = cell.borrow_mut();
        if meta.stamps[slot] != meta.epoch || meta.keys[slot] != key {
            meta.stamps[slot] = meta.epoch;
            meta.keys[slot] = key;
            meta.wall_cnt[slot] = -1;
            meta.move_pen[slot] = f32::NAN;
        }
        let wall = if include_wall_cost && query.wall_cost > 0.0 {
            let mut wc = meta.wall_cnt[slot];
            if wc < 0 {
                wc = world.tall_wall_count(nx, ny, nz).min(127) as i8;
                meta.wall_cnt[slot] = wc;
            }
            let speed_comfort_mult = 1.0 + ((query.move_speed_scale - 1.0).max(0.0) * 0.55).min(1.65);
            let squeeze_pen = if wc >= 2 { 0.45 * speed_comfort_mult } else { 0.0 };
            wc as f32 * query.wall_cost * 0.25 * speed_comfort_mult + squeeze_pen
        } else {
            0.0
        };
        let mut mp = meta.move_pen[slot];
        if mp.is_nan() {
            mp = world.cell_move_penalty(nx, ny, nz);
            let head_pen = world.traversal_penalty(nx, ny + 1, nz);
            if head_pen > 0.0 {
                mp += head_pen;
            }
            // Strict 1-block clearance buffer around cobwebs & sweet-berry bushes
            for (ox, oz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                if world.traversal_penalty(nx + ox, ny, nz + oz) >= 4.0
                    || world.traversal_penalty(nx + ox, ny + 1, nz + oz) >= 4.0
                {
                    mp += 2.6;
                }
            }
            if world.is_ice(nx, ny - 1, nz) {
                mp -= 0.18;
            }
            meta.move_pen[slot] = mp;
        }
        (wall, mp)
    });

    if move_pen < 0.0 && !straight_dir {
        move_pen = 0.28; // cornering penalty on slippery ice
    }

    // Head-hitter speed bonus in Vanilla / Speed II regimes on true multi-block ceiling spans!
    let mut hh_bonus = 0.0_f32;
    if query.enable_head_hitter_boost
        && straight_dir
        && query.speed_regime() != SpeedRegime::HighSpeed
        && !to_surf.is_nan()
        && world.is_head_hitter_corridor(cx, cy, cz, nx, ny, nz, to_surf)
    {
        hh_bonus = -query.calibrated.head_hitter_bonus;
    }

    let jitter = tie_jitter(query.variation_seed, nx, ny, nz, query.variation_strength);
    let avoid = query.avoid_penalty_for(nx, ny, nz);
    (wall + move_pen + hh_bonus + jitter + avoid).max(-0.32)
}

#[derive(Copy, Clone)]
pub struct ExpandBounds {
    pub min_x: i32,
    pub max_x: i32,
    pub min_z: i32,
    pub max_z: i32,
    pub min_y: i32,
    pub max_y: i32,
}

#[derive(Copy, Clone)]
pub struct ExpandOpts {
    pub max_drop: i32,
    pub step_cost: f32,
    pub allow_climb: bool,
    pub allow_water_wade: bool,
    pub dir_offset: usize,
    pub include_wall_cost: bool,
    pub max_parkour_dist: i32,
}

#[allow(clippy::too_many_arguments)]
pub fn expand_ground(
    world: &dyn VoxelWorld,
    query: &RouteQuery,
    x: i32,
    y: i32,
    z: i32,
    bounds: ExpandBounds,
    opts: ExpandOpts,
    incoming_kind: MoveKind,
    visit: &mut dyn FnMut(i32, i32, i32, f32, MoveKind),
) {
    let goal = query.goal;
    let on_climbable = opts.allow_climb && world.is_climbable(x, y, z);
    let ground_surf = world.standing_surface_y(x, y, z);
    let in_water = opts.allow_water_wade && world.is_swimmable(x, y, z);
    let from_surf = if !ground_surf.is_nan() {
        ground_surf
    } else if on_climbable || in_water {
        y as f64
    } else {
        return;
    };

    let curr_submerged = in_water && world.is_water(x, y + 1, z);
    let max_step = query.max_step_height as f64;

    // Vertical swim transitions when general solver enters water
    if in_water {
        let near_sub_goal = (goal.x - x).abs() + (goal.z - z).abs() <= 4
            && world.is_submerged_water(goal.x, goal.y, goal.z);
        if y + 1 <= bounds.max_y && world.is_swimmable(x, y + 1, z) {
            let up_cost = if world.is_upward_bubble_column(x, y, z) {
                0.35
            } else if !world.is_water(x, y + 2, z) || !world.is_water(x, y + 3, z) {
                if curr_submerged { 0.85 } else { 1.15 }
            } else if !world.is_water(x, y + 5, z) {
                2.65
            } else {
                let ratio = (query.move_speed_scale / query.water_speed_scale.max(1.0) * 0.65)
                    .clamp(1.0, 2.2);
                4.20 * ratio
            };
            visit(x, y + 1, z, up_cost + query.avoid_penalty_for(x, y + 1, z), MoveKind::Swim);
        }
        if y - 1 >= bounds.min_y
            && world.is_swimmable(x, y - 1, z)
            && !world.is_hazard(x, y - 2, z)
        {
            // Cheap dive 1 block below surface to enter 5.61 b/s sprint-swim lane!
            let is_sprint_swim_dive = query.enable_sprint_swim
                && !curr_submerged
                && world.is_water(x, y, z)
                && !world.is_water(x, y + 1, z);
            let dive_cost = if near_sub_goal || is_sprint_swim_dive {
                1.05
            } else if query.can_breathe_underwater {
                1.85
            } else {
                5.5
            };
            visit(
                x,
                y - 1,
                z,
                dive_cost + query.avoid_penalty_for(x, y - 1, z),
                MoveKind::Swim,
            );
        }
    }

    // Vertical ladder / vine / scaffolding climbing
    if opts.allow_climb {
        if y + 1 <= bounds.max_y
            && world.is_climbable(x, y + 1, z)
            && world.is_passable_or_climbable(x, y + 2, z)
        {
            let climb_cost = if world.is_vine(x, y + 1, z) { 5.5 } else { 1.30 };
            let avoid = query.avoid_penalty_for(x, y + 1, z);
            if on_climbable {
                visit(x, y + 1, z, climb_cost + avoid, MoveKind::Climb);
            } else if !ground_surf.is_nan()
                && (ground_surf <= y as f64 + 0.20 || world.is_passable_or_climbable(x, y + 3, z))
            {
                visit(
                    x,
                    y + 1,
                    z,
                    climb_cost + avoid + (query.jump_cost * 0.18).max(0.35),
                    MoveKind::Jump,
                );
            }
        }
        if y - 1 >= bounds.min_y {
            let can_descend = (on_climbable
                && (world.is_climbable(x, y - 1, z) || world.is_standable(x, y - 1, z)))
                || (!on_climbable && world.is_passable(x, y, z) && world.is_climbable(x, y - 1, z))
                || (!on_climbable && world.is_scaffolding(x, y - 1, z));
            if can_descend {
                let climb_cost = if world.is_vine(x, y - 1, z) { 4.5 } else { 1.15 };
                visit(
                    x,
                    y - 1,
                    z,
                    climb_cost + query.avoid_penalty_for(x, y - 1, z),
                    MoveKind::Climb,
                );
            }
        }
    }

    let max_jump_h = query.max_jump_height as f64;
    let safe_fall = query.safe_fall_distance as f64;
    let safe_dry_drop = opts.max_drop.max(safe_fall.min(12.0) as i32);
    let controlled_dry_drop = if opts.max_drop > 0 {
        (safe_dry_drop + 4).max((safe_fall + 4.0).ceil() as i32).min(12)
    } else {
        0
    };
    let soft_max_drop = controlled_dry_drop.max(8);
    let drop_limit = if opts.allow_water_wade {
        soft_max_drop.max(24)
    } else {
        soft_max_drop
    };

    let boosted_cap = if opts.max_parkour_dist >= 4
        && query.max_jump_height >= 2.0
        && query.move_speed_scale >= 1.35
    {
        if query.max_jump_height >= 2.8 && query.move_speed_scale >= 1.6 {
            6
        } else {
            5
        }
    } else {
        opts.max_parkour_dist
    };
    let eff_max_parkour = if opts.max_parkour_dist >= 2 {
        let phys_cap = (4.0
            * query.move_speed_scale as f64
            * (max_jump_h / 1.25).max(1.0).sqrt())
        .floor() as i32;
        boosted_cap.min(phys_cap.clamp(1, 6))
    } else {
        0
    };
    let jump_overhead = clamp_f32((query.jump_cost * 0.16).max(0.55), 0.55, 1.8);
    let jump_up_cells = if query.max_jump_height > 1.50 {
        ((query.max_jump_height * 0.75).floor() as i32).min(3)
    } else {
        1
    };
    let origin_lily = world.is_lily_pad(x, y, z);

    for i in 0..8 {
        let dir_idx = (i + opts.dir_offset) & 7;
        let dx = DX_8[dir_idx];
        let dz = DZ_8[dir_idx];
        let nx = x + dx;
        let nz = z + dz;
        if nx < bounds.min_x || nx > bounds.max_x || nz < bounds.min_z || nz > bounds.max_z {
            continue;
        }
        let is_diag = dx != 0 && dz != 0;
        if is_diag && !world.can_move_diag(x, y, z, dx, dz, query.max_step_height) {
            continue;
        }

        let base_horiz = if is_diag { 1.414_213_5_f32 } else { 1.0 };

        // Enter adjacent climbables (cardinal only) including jump-onto-ladder y+1 speed entry!
        if opts.allow_climb && !is_diag {
            expand_adjacent_climbables(world, query, x, y, z, nx, nz, bounds, base_horiz, visit);
        }

        let mut found_surface = false;
        let mut has_surf_down1 = false;
        let mut surf_down1 = f64::NAN;

        for ny in [y, y + 1, y - 1] {
            if ny < bounds.min_y || ny > bounds.max_y {
                continue;
            }
            let to_surf = world.standing_surface_y(nx, ny, nz);
            if ny == y - 1 {
                has_surf_down1 = true;
                surf_down1 = to_surf;
            }
            if to_surf.is_nan() {
                continue;
            }
            let dy = to_surf - from_surf;

            if in_water {
                if dy.abs() <= max_step {
                    let diag_ok = !is_diag
                        || (world.can_swim_diag_corner(x + dx, z, y.min(ny), y.max(ny))
                            && world.can_swim_diag_corner(x, z + dz, y.min(ny), y.max(ny)));
                    if diag_ok && world.has_vertical_clearance(x, z, from_surf, nx, nz, to_surf) {
                        let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, to_surf, opts.include_wall_cost, !is_diag);
                        visit(nx, ny, nz, base_horiz + 0.35 + extra, MoveKind::Step);
                        found_surface = true;
                        break;
                    }
                } else if dy > max_step
                    && dy <= 1.20
                    && !is_diag
                    && !world.is_fence_or_tall_barrier(nx, ny - 1, nz)
                    && world.is_passable(x, y + 2, z)
                    && world.has_vertical_clearance(x, z, from_surf, nx, nz, to_surf)
                {
                    let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, to_surf, opts.include_wall_cost, true);
                    visit(nx, ny, nz, base_horiz + 0.90 + extra, MoveKind::Jump);
                    found_surface = true;
                    break;
                }
                if ny == y {
                    has_surf_down1 = true;
                    surf_down1 = f64::NAN;
                    break;
                }
                continue;
            }

            if dy.abs() <= 0.05 {
                if !is_diag
                    || (can_move_diag_step(world, x, y, z, dx, dz, ny, query.max_step_height)
                        && has_safe_diag_lily_corner(world, origin_lily, x, y, z, dx, dz, ny))
                {
                    let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, to_surf, opts.include_wall_cost, !is_diag);
                    visit(nx, ny, nz, (base_horiz + extra).max(0.25), MoveKind::Walk);
                    found_surface = true;
                    break;
                }
            } else if dy > 0.05 && dy <= max_step {
                // Smooth STEP transition — includes full 1-block auto-step when 1-block step talisman is active!
                if (!is_diag
                    || (can_move_diag_step(world, x, y, z, dx, dz, ny, query.max_step_height)
                        && has_safe_diag_lily_corner(world, origin_lily, x, y, z, dx, dz, ny)))
                    && !world.is_fence_or_tall_barrier(nx, ny - 1, nz)
                    && world.has_vertical_clearance(x, z, from_surf, nx, nz, to_surf)
                {
                    let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, to_surf, opts.include_wall_cost, !is_diag);
                    let talisman_discount = if dy > 0.605 { opts.step_cost * 0.90 } else { opts.step_cost };
                    visit(nx, ny, nz, (base_horiz + talisman_discount + extra).max(0.30), MoveKind::Step);
                    found_surface = true;
                    break;
                }
            } else if dy < -0.05 && dy >= -max_step {
                if (!is_diag
                    || (can_move_diag_step(world, x, y, z, dx, dz, ny, query.max_step_height)
                        && has_safe_diag_lily_corner(world, origin_lily, x, y, z, dx, dz, ny)))
                    && world.has_vertical_clearance(x, z, from_surf, nx, nz, to_surf)
                {
                    let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, to_surf, opts.include_wall_cost, !is_diag);
                    visit(nx, ny, nz, (base_horiz + opts.step_cost * 0.5 + extra).max(0.30), MoveKind::Step);
                    found_surface = true;
                    break;
                }
            } else if dy > max_step && dy <= max_jump_h {
                if !is_diag && on_climbable && (ground_surf.is_nan() || world.is_ladder(x, y, z)) && dy <= 1.25 {
                    let climb_top = (to_surf + 1.7999).floor() as i32;
                    if world.is_passable(x, y + 2, z)
                        && world.is_passable_or_climbable(x, y + 1, z)
                        && (climb_top <= y + 2 || world.is_passable(x, climb_top, z))
                    {
                        let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, to_surf, opts.include_wall_cost, true);
                        visit(nx, ny, nz, base_horiz + 0.6 + extra, MoveKind::Climb);
                        found_surface = true;
                        break;
                    }
                } else if !is_diag
                    && ny == y + 1
                    && dy <= 1.05
                    && (world.can_step_up_stair(x, z, nx, y, nz)
                        || world.can_step_up_stair(x, z, nx, y + 1, nz))
                    && !world.is_fence_or_tall_barrier(nx, ny - 1, nz)
                    && world.is_passable(x, y + 1, z)
                    && world.is_passable(x, y + 2, z)
                {
                    let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, to_surf, opts.include_wall_cost, true);
                    visit(nx, ny, nz, base_horiz + opts.step_cost * 1.15 + extra, MoveKind::Step);
                    found_surface = true;
                    break;
                } else if !world.is_fence_or_tall_barrier(nx, ny - 1, nz)
                    && !world.is_water(x, y, z)
                    && world.can_jump_from(x, y, z)
                    && (dy <= 1.25 || !is_diag)
                    && world.has_vertical_clearance(x, z, from_surf, nx, nz, to_surf)
                {
                    let top_y = (from_surf.max(to_surf) + 1.7999).floor() as i32;
                    if has_jump_clear_range(world, x, z, y + 2, top_y)
                        && world.is_air_clear_for_jump(nx, top_y, nz)
                        && !world.is_water(nx, ny, nz)
                        && !world.is_vine(nx, ny, nz)
                        && (!is_diag || can_move_diag_vertical(world, x, y, z, dx, dz, ny, from_surf, to_surf))
                    {
                        let diag_pen = if is_diag {
                            if world.tall_wall_count(nx, ny, nz) > 0 { 0.85 } else { 0.55 }
                        } else {
                            0.0
                        };
                        let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, to_surf, opts.include_wall_cost, !is_diag);
                        visit(
                            nx,
                            ny,
                            nz,
                            base_horiz + diag_pen + (query.jump_cost * 0.2).max(0.5) + extra,
                            MoveKind::Jump,
                        );
                        found_surface = true;
                        break;
                    }
                }
            } else if dy < -max_step && dy >= -1.25 && opts.max_drop >= 1 {
                if (is_diag || ny == y)
                    && world.has_vertical_clearance(x, z, from_surf, nx, nz, to_surf)
                    && (!is_diag || can_move_diag_vertical(world, x, y, z, dx, dz, ny, from_surf, to_surf))
                {
                    let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, to_surf, opts.include_wall_cost, !is_diag);
                    let cost = base_horiz + (-dy) as f32 * (query.drop_cost * 0.25).max(0.3) + extra;
                    visit(nx, ny, nz, cost, MoveKind::Drop);
                    found_surface = true;
                    break;
                }
            }

            if ny == y {
                has_surf_down1 = true;
                surf_down1 = f64::NAN;
                break;
            }
        }

        // Jump Boost high jumps (+2..+6 blocks)
        if !in_water && !is_diag && max_jump_h > 1.25 && world.can_jump_from(x, y, z) {
            expand_high_jump(
                world,
                query,
                x,
                y,
                z,
                nx,
                nz,
                bounds.max_y,
                from_surf,
                base_horiz,
                opts.include_wall_cost,
                visit,
            );
        }

        if found_surface {
            continue;
        }

        let mut emitted_water_drop = false;
        let mut found_cardinal_drop1 = false;
        let mut cardinal_drop1_surf = f64::NAN;

        // Cardinal multi-block drops (safe + controlled small fall + water plunge)
        if !is_diag && opts.max_drop >= 1 && world.is_passable(nx, y, nz) && world.is_passable(nx, y + 1, nz) {
            let (ew, fd1, d1s) = expand_cardinal_drops(
                world,
                query,
                x,
                y,
                z,
                nx,
                nz,
                bounds.min_y,
                from_surf,
                drop_limit,
                soft_max_drop,
                controlled_dry_drop,
                base_horiz,
                opts.allow_water_wade,
                opts.include_wall_cost,
                has_surf_down1,
                surf_down1,
                visit,
            );
            emitted_water_drop = ew;
            found_cardinal_drop1 = fd1;
            cardinal_drop1_surf = d1s;
        }

        // Cardinal parkour gap jumps (dist = 2..=eff_max_parkour) INCLUDING collinear 1-block pillar skip!
        if eff_max_parkour >= 2
            && incoming_kind != MoveKind::Drop
            && !is_diag
            && !in_water
            && !on_climbable
            && !ground_surf.is_nan()
            && !world.is_water(x, y, z)
            && world.can_jump_from(x, y, z)
            && world.traversal_penalty(x, y, z) == 0.0
        {
            expand_parkour_gaps(
                world,
                query,
                x,
                y,
                z,
                dx,
                dz,
                nx,
                nz,
                bounds,
                from_surf,
                eff_max_parkour,
                jump_up_cells,
                jump_overhead,
                incoming_kind,
                opts.include_wall_cost,
                found_cardinal_drop1,
                cardinal_drop1_surf,
                visit,
            );
        }

        // Horizontal water transitions (sprint-swim aware!)
        if opts.allow_water_wade {
            expand_horizontal_water(
                world,
                query,
                x,
                y,
                z,
                dx,
                dz,
                nx,
                nz,
                bounds,
                from_surf,
                in_water,
                curr_submerged,
                is_diag,
                base_horiz,
                opts.include_wall_cost,
                emitted_water_drop,
                visit,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_adjacent_climbables(
    world: &dyn VoxelWorld,
    query: &RouteQuery,
    x: i32,
    y: i32,
    z: i32,
    nx: i32,
    nz: i32,
    bounds: ExpandBounds,
    base_horiz: f32,
    visit: &mut dyn FnMut(i32, i32, i32, f32, MoveKind),
) {
    let mask = world.climbable_col_mask(nx, y, nz);
    if (mask & 3) != 0
        && !world.is_hazard(nx, y, nz)
        && !world.is_fence_or_tall_barrier(nx, y - 1, nz)
        && !world.is_fence_or_tall_barrier(nx, y, nz)
    {
        if (mask & 1) != 0 && world.is_passable_or_climbable(nx, y + 1, nz) {
            let enter_pen = if world.is_vine(nx, y, nz) { 5.5 } else { 0.35 };
            let jitter = tie_jitter(query.variation_seed, nx, y, nz, query.variation_strength);
            visit(
                nx,
                y,
                nz,
                base_horiz + enter_pen + world.traversal_penalty(nx, y, nz) + query.avoid_penalty_for(nx, y, nz) + jitter,
                MoveKind::Climb,
            );
        }
        // Jump-onto-ladder y+1 gamer speed entry (saves 1 climb tick at ladder base!)
        if (mask & 2) != 0
            && y + 1 <= bounds.max_y
            && !world.is_hazard(nx, y + 1, nz)
            && world.is_passable_or_climbable(nx, y, nz)
            && world.is_passable_or_climbable(x, y + 1, z)
            && world.is_passable_or_climbable(x, y + 2, z)
            && world.is_passable_or_climbable(nx, y + 2, nz)
        {
            let vine = world.is_vine(nx, y + 1, nz);
            if !vine || world.is_climbable(nx, y + 2, nz) {
                let enter_pen = if vine { 6.5 } else { 0.50 };
                let jitter = tie_jitter(query.variation_seed, nx, y + 1, nz, query.variation_strength);
                visit(
                    nx,
                    y + 1,
                    nz,
                    base_horiz + enter_pen + world.traversal_penalty(nx, y + 1, nz) + query.avoid_penalty_for(nx, y + 1, nz) + jitter,
                    MoveKind::Climb,
                );
            }
        }
    }
    if (mask & 4) != 0
        && y - 1 >= bounds.min_y
        && !world.is_hazard(nx, y - 1, nz)
        && world.is_passable_or_climbable(nx, y, nz)
        && world.is_passable_or_climbable(nx, y + 1, nz)
    {
        let enter_pen = if world.is_vine(nx, y - 1, nz) { 5.5 } else { 0.40 };
        let jitter = tie_jitter(query.variation_seed, nx, y - 1, nz, query.variation_strength);
        visit(
            nx,
            y - 1,
            nz,
            base_horiz + enter_pen + world.traversal_penalty(nx, y - 1, nz) + query.avoid_penalty_for(nx, y - 1, nz) + jitter,
            MoveKind::Climb,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_high_jump(
    world: &dyn VoxelWorld,
    query: &RouteQuery,
    x: i32,
    y: i32,
    z: i32,
    nx: i32,
    nz: i32,
    max_y: i32,
    from_surf: f64,
    base_horiz: f32,
    include_wall_cost: bool,
    visit: &mut dyn FnMut(i32, i32, i32, f32, MoveKind),
) {
    let max_jump_h = query.max_jump_height as f64;
    let max_up = ((from_surf + max_jump_h - y as f64 + 0.05).floor() as i32).min(6);
    for up in 2..=max_up {
        let ny = y + up;
        if ny > max_y {
            break;
        }
        let to_surf = world.standing_surface_y(nx, ny, nz);
        if to_surf.is_nan() {
            continue;
        }
        let dy = to_surf - from_surf;
        if dy > 1.25 && dy <= max_jump_h && !world.is_fence_or_tall_barrier(nx, ny - 1, nz) {
            let top_y = (from_surf.max(to_surf) + 1.7999).floor() as i32;
            if world.has_vertical_clearance(x, z, from_surf, nx, nz, to_surf)
                && has_jump_clear_range(world, x, z, y + 2, top_y)
                && world.is_air_clear_for_jump(nx, top_y, nz)
                && !world.is_water(nx, ny, nz)
                && !world.is_vine(nx, ny, nz)
            {
                let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, to_surf, include_wall_cost, true);
                visit(
                    nx,
                    ny,
                    nz,
                    base_horiz + up as f32 * 0.35 + (query.jump_cost * 0.2).max(0.5) + extra,
                    MoveKind::Jump,
                );
                break;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_cardinal_drops(
    world: &dyn VoxelWorld,
    query: &RouteQuery,
    x: i32,
    y: i32,
    z: i32,
    nx: i32,
    nz: i32,
    min_y: i32,
    from_surf: f64,
    drop_limit: i32,
    soft_max_drop: i32,
    safe_dry_drop: i32,
    base_horiz: f32,
    allow_water_wade: bool,
    include_wall_cost: bool,
    has_surf_down1: bool,
    surf_down1: f64,
    visit: &mut dyn FnMut(i32, i32, i32, f32, MoveKind),
) -> (bool, bool, f64) {
    let mut emitted_water = false;
    let mut found_drop1 = false;
    let mut drop1_surf = f64::NAN;
    let safe_fall = query.safe_fall_distance as f64;

    for drop in 1..=drop_limit {
        let ny = y - drop;
        if ny < min_y {
            break;
        }
        if drop > 1
            && (!world.is_passable(nx, ny + 1, nz)
                || world.is_vine(nx, ny + 1, nz)
                || (!allow_water_wade && world.is_water(nx, ny + 1, nz)))
        {
            break;
        }
        let land_surf = if drop <= soft_max_drop {
            if drop == 1 && has_surf_down1 {
                surf_down1
            } else {
                world.standing_surface_y(nx, ny, nz)
            }
        } else {
            f64::NAN
        };

        if !land_surf.is_nan() {
            let fall_dist = from_surf - land_surf;
            let soft_land = world.is_soft_landing(nx, ny - 1, nz) || world.is_soft_landing(nx, ny, nz);
            if fall_dist >= 0.0
                && (drop <= safe_dry_drop || soft_land)
                && (!world.is_climbable(x, y, z) || fall_dist <= (safe_fall - 0.8).max(1.5) || soft_land)
                && world.has_vertical_clearance(x, z, from_surf, nx, nz, land_surf)
            {
                if drop == 1 {
                    found_drop1 = true;
                    drop1_surf = land_surf;
                }
                let fall_pen = if soft_land {
                    if fall_dist > 3.0 { 0.8 } else { 0.0 }
                } else if fall_dist <= safe_fall {
                    0.0
                } else if fall_dist <= safe_fall + 2.1 {
                    (fall_dist - safe_fall) as f32 * 1.45
                } else {
                    3.05 + (fall_dist - safe_fall - 2.1) as f32 * 7.5
                };
                let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, land_surf, include_wall_cost, true);
                let cost = base_horiz
                    + fall_dist as f32 * (query.drop_cost * 0.25).max(0.3)
                    + fall_pen
                    + extra;
                visit(nx, ny, nz, cost, MoveKind::Drop);
            }
            break;
        }

        let swimmable = allow_water_wade && world.is_swimmable(nx, ny, nz);
        let ch = world.collision_height(nx, ny, nz);
        if swimmable && ch == 0.0 {
            if !world.is_hazard(nx, ny - 1, nz)
                && world.has_vertical_clearance(x, z, from_surf, nx, nz, ny as f64)
            {
                let submerged_pen = if world.is_water(nx, ny + 1, nz) && !query.enable_sprint_swim {
                    4.0
                } else {
                    0.0
                };
                let deep_plunge = drop > 4 && query.goal.y > ny + 4;
                let plunge_pen = if deep_plunge {
                    (drop - 4) as f32 * 1.80
                } else {
                    0.0
                };
                let extra = edge_extra_cost(world, query, x, y, z, nx, ny, nz, f64::NAN, include_wall_cost, true);
                visit(
                    nx,
                    ny,
                    nz,
                    base_horiz + drop as f32 * 0.25 + 3.2 + submerged_pen + plunge_pen + extra,
                    MoveKind::Swim,
                );
                emitted_water = true;
            }
            break;
        }
        if ch > 0.0 || (!swimmable && (world.is_hazard(nx, ny, nz) || world.is_water(nx, ny, nz))) {
            break;
        }
    }

    (emitted_water, found_drop1, drop1_surf)
}

#[allow(clippy::too_many_arguments)]
fn expand_parkour_gaps(
    world: &dyn VoxelWorld,
    query: &RouteQuery,
    x: i32,
    y: i32,
    z: i32,
    dx: i32,
    dz: i32,
    nx: i32,
    nz: i32,
    bounds: ExpandBounds,
    from_surf: f64,
    eff_max_parkour: i32,
    jump_up_cells: i32,
    jump_overhead: f32,
    incoming_kind: MoveKind,
    include_wall_cost: bool,
    found_drop1: bool,
    drop1_surf: f64,
    visit: &mut dyn FnMut(i32, i32, i32, f32, MoveKind),
) {
    if !world.is_air_clear_for_jump(nx, y + 1, nz)
        || !world.is_air_clear_for_jump(nx, y + 2, nz)
        || !world.is_air_clear_for_jump(x, y + 2, z)
    {
        return;
    }
    if !world.is_air_clear_for_jump(nx, y, nz) && !world.is_low_obstacle_jump_clear(nx, y, nz) {
        return;
    }

    let max_jump_h = query.max_jump_height as f64;
    let mut runway_cache: Option<bool> = None;

    for dist in 2..=eff_max_parkour {
        let tx = x + dx * dist;
        let tz = z + dz * dist;
        if tx < bounds.min_x || tx > bounds.max_x || tz < bounds.min_z || tz > bounds.max_z {
            continue;
        }
        let max_up = if dist <= 3 {
            (max_jump_h * 0.75).max(1.05)
        } else if query.max_jump_height > 1.65 {
            (max_jump_h * 0.65).max(1.05)
        } else {
            0.05
        };
        let ny_hi = (y + if dist <= 3 || query.max_jump_height > 1.65 { jump_up_cells } else { 1 })
            .min(bounds.max_y);
        let ny_lo = if found_drop1 { y } else { (y - 2).max(bounds.min_y) };

        for ny in (ny_lo..=ny_hi).rev() {
            let to_surf = world.standing_surface_y(tx, ny, tz);
            if to_surf.is_nan() {
                continue;
            }
            if found_drop1 && to_surf <= drop1_surf + 0.15 {
                continue;
            }
            let dy = to_surf - from_surf;
            if dy < -1.25 || dy > max_up || world.is_fence_or_tall_barrier(tx, ny - 1, tz) {
                continue;
            }
            if dist >= 3
                && world.is_ice(tx, ny - 1, tz)
                && world.standing_surface_y(tx + dx, ny, tz + dz).is_nan()
            {
                continue;
            }
            let has_runway = if dist >= 3 && dy >= -0.25 {
                let r = *runway_cache
                    .get_or_insert_with(|| has_takeoff_runway(world, x, y, z, dx, dz, from_surf));
                if !r {
                    continue;
                }
                true
            } else if dist == 2 && dy > 0.35 {
                *runway_cache
                    .get_or_insert_with(|| has_takeoff_runway(world, x, y, z, dx, dz, from_surf))
            } else {
                true
            };

            let gap_min_y = ((from_surf + 0.25).floor() as i32).min((to_surf + 0.25).floor() as i32);
            let arc_top_y = (from_surf
                + if dy > 0.25 || dist >= 3 {
                    (max_jump_h + 1.80).max(3.05)
                } else {
                    (max_jump_h + 1.55).max(2.85)
                })
            .max(to_surf + 2.15)
            .floor() as i32;

            if !has_jump_clear_range(world, x, z, y + 2, arc_top_y)
                || !has_headroom_range(world, tx, tz, (to_surf + 1.7999).floor() as i32 + 1, arc_top_y)
            {
                continue;
            }

            // Allow jumping cleanly OVER an intermediate pillar at step == 2 when dist == 4 (X _ X _ X -> X _ _ _ X)!
            let mut gap_clear = true;
            let mut gap_has_hazard = false;
            let mut skipped_mid_pillar = false;
            for step in 1..dist {
                let mx = x + dx * step;
                let mz = z + dz * step;
                if world.is_fence_or_tall_barrier(mx, gap_min_y - 1, mz) {
                    gap_clear = false;
                    break;
                }
                let mid_is_flat_pillar = dist == 4
                    && step == 2
                    && dy.abs() <= 0.15
                    && !world.standing_surface_y(mx, y, mz).is_nan();
                if mid_is_flat_pillar {
                    skipped_mid_pillar = true;
                }
                let cy_start = if mid_is_flat_pillar { y + 1 } else { gap_min_y };
                for cy in cy_start..=arc_top_y {
                    if !(world.is_air_clear_for_jump(mx, cy, mz)
                        || (cy == gap_min_y && world.is_low_obstacle_jump_clear(mx, cy, mz)))
                    {
                        gap_clear = false;
                        break;
                    }
                }
                if !gap_clear || world.traversal_penalty(mx, gap_min_y, mz) > 0.0 {
                    gap_clear = false;
                    break;
                }
                if world.is_hazard(mx, gap_min_y - 1, mz) || world.is_hazard(mx, gap_min_y - 2, mz) {
                    gap_has_hazard = true;
                }
            }

            if gap_clear && (!gap_has_hazard || dist < 4) {
                let gap_extra = match dist {
                    2 => 0.25,
                    3 => 0.55,
                    4 if skipped_mid_pillar => 0.30, // Reward clean sprint skip over 1-block pillar chains!
                    _ => 1.05 + (dist - 4) as f32 * 0.45,
                };
                let up_extra = if dy > 0.05 { 0.55 } else { 0.0 };
                let no_runway_extra = if dist == 2 && dy > 0.35 && !has_runway { 0.85 } else { 0.0 };
                let chain_extra = if incoming_kind == MoveKind::Jump { 0.45 } else { 0.0 };
                let hazard_extra = if gap_has_hazard { 1.5 } else { 0.0 };
                let extra = edge_extra_cost(world, query, x, y, z, tx, ny, tz, to_surf, include_wall_cost, true);
                let cost = dist as f32
                    + jump_overhead
                    + gap_extra
                    + up_extra
                    + no_runway_extra
                    + chain_extra
                    + hazard_extra
                    + extra;
                visit(tx, ny, tz, cost, MoveKind::Jump);
                break;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_horizontal_water(
    world: &dyn VoxelWorld,
    query: &RouteQuery,
    x: i32,
    y: i32,
    z: i32,
    dx: i32,
    dz: i32,
    nx: i32,
    nz: i32,
    bounds: ExpandBounds,
    from_surf: f64,
    in_water: bool,
    curr_submerged: bool,
    is_diag: bool,
    base_horiz: f32,
    include_wall_cost: bool,
    emitted_water_drop: bool,
    visit: &mut dyn FnMut(i32, i32, i32, f32, MoveKind),
) {
    let speed_adv = (query.move_speed_scale / query.water_speed_scale.max(1.0)).clamp(1.0, 3.0);
    let speed_mult = 1.0 + 0.35 * (speed_adv - 1.0);
    // Sprint-swimming in 1-block-submerged water moves at 5.61 b/s (same as vanilla sprint!),
    // whereas surface bobbing is ~2.2 b/s (~2.5x slower). Price them honestly!
    let surface_swim_mult = (if in_water { 2.40 } else { 2.80 }) * speed_mult;
    let sprint_swim_mult = query.calibrated.sprint_swim_cost_mult * speed_mult;
    let entry_pen = if in_water { 0.0 } else { 3.5 };
    let target_near_goal = (query.goal.x - nx).abs() + (query.goal.z - nz).abs() <= 4
        && world.is_submerged_water(query.goal.x, query.goal.y, query.goal.z);

    if y + 1 <= bounds.max_y
        && world.is_swimmable(nx, y + 1, nz)
        && !world.is_hazard(nx, y, nz)
        && !world.is_fence_or_tall_barrier(nx, y, nz)
        && (in_water || (!is_diag && world.is_passable(x, y + 2, z)))
        && (!is_diag
            || (world.can_swim_diag_corner(x + dx, z, y, y + 1)
                && world.can_swim_diag_corner(x, z + dz, y, y + 1)))
    {
        let target_sub = world.is_water(nx, y + 2, nz);
        let tall_wf = target_sub
            && world.is_water(nx, y + 3, nz)
            && world.is_water(nx, y + 4, nz)
            && !world.is_upward_bubble_column(nx, y + 1, nz);
        let drown_pen = if !target_sub {
            0.0
        } else if target_near_goal {
            0.35
        } else if curr_submerged {
            if tall_wf { 2.80 * speed_mult } else { 0.65 }
        } else {
            3.5
        };
        let extra = edge_extra_cost(world, query, x, y, z, nx, y + 1, nz, f64::NAN, include_wall_cost, !is_diag);
        visit(
            nx,
            y + 1,
            nz,
            base_horiz * (if curr_submerged && !tall_wf { 1.65 } else { surface_swim_mult })
                + entry_pen
                + if in_water { 0.15 } else { 0.90 }
                + drown_pen
                + extra,
            MoveKind::Swim,
        );
    } else if world.is_swimmable(nx, y, nz)
        && !world.is_hazard(nx, y - 1, nz)
        && (from_surf <= y as f64 + 0.20 || world.is_passable(nx, y + 2, nz))
        && (!is_diag
            || (world.can_swim_diag_corner(x + dx, z, y, y)
                && world.can_swim_diag_corner(x, z + dz, y, y)))
    {
        let target_sub = world.is_water(nx, y + 1, nz);
        let shallow_sprint_lane =
            query.enable_sprint_swim && target_sub && !world.is_water(nx, y + 2, nz);
        let mult = if shallow_sprint_lane {
            sprint_swim_mult
        } else {
            surface_swim_mult
        };
        let drown_pen = if !target_sub || shallow_sprint_lane || query.can_breathe_underwater {
            0.0
        } else if target_near_goal {
            0.35
        } else if world.is_water(nx, y + 2, nz) {
            5.0
        } else {
            2.5
        };
        let extra = edge_extra_cost(world, query, x, y, z, nx, y, nz, f64::NAN, include_wall_cost, !is_diag);
        visit(nx, y, nz, base_horiz * mult + entry_pen + drown_pen + extra, MoveKind::Swim);
    }

    if !emitted_water_drop
        && y - 1 >= bounds.min_y
        && world.is_passable(nx, y, nz)
        && (in_water || world.is_passable(nx, y + 1, nz))
        && world.is_swimmable(nx, y - 1, nz)
        && !world.is_hazard(nx, y - 2, nz)
        && (!is_diag
            || (world.can_swim_diag_corner(x + dx, z, y - 1, y)
                && world.can_swim_diag_corner(x, z + dz, y - 1, y)))
    {
        let target_sub = world.is_water(nx, y, nz);
        let shallow_sprint_lane =
            query.enable_sprint_swim && target_sub && !world.is_water(nx, y + 1, nz);
        let mult = if shallow_sprint_lane {
            sprint_swim_mult
        } else {
            surface_swim_mult
        };
        let dive_pen = if shallow_sprint_lane || target_near_goal {
            0.20
        } else if in_water {
            3.5
        } else {
            0.65
        };
        let extra = edge_extra_cost(world, query, x, y, z, nx, y - 1, nz, f64::NAN, include_wall_cost, !is_diag);
        visit(nx, y - 1, nz, base_horiz * mult + entry_pen + dive_pen + extra, MoveKind::Swim);
    }
}

fn can_move_diag_step(
    world: &dyn VoxelWorld,
    x: i32,
    y: i32,
    z: i32,
    dx: i32,
    dz: i32,
    ny: i32,
    max_step_height: f32,
) -> bool {
    if ny != y && !world.can_move_diag(x, ny, z, dx, dz, max_step_height) {
        return false;
    }
    world.is_solid_support(x + dx, y - 1, z)
        || world.is_solid_support(x, y - 1, z + dz)
        || world.is_solid_support(x + dx, y, z)
        || world.is_solid_support(x, y, z + dz)
        || (ny < y
            && (world.is_solid_support(x + dx, ny - 1, z)
                || world.is_solid_support(x, ny - 1, z + dz)))
}

#[allow(clippy::too_many_arguments)]
fn can_move_diag_vertical(
    world: &dyn VoxelWorld,
    x: i32,
    y: i32,
    z: i32,
    dx: i32,
    dz: i32,
    ny: i32,
    from_surf: f64,
    to_surf: f64,
) -> bool {
    let col_min_y = y.min(ny);
    let col_max_y = (from_surf.max(to_surf) + 1.7999).floor() as i32;
    let fence_y = col_min_y - 1;
    if fence_y < y - 1
        && (world.is_fence_or_tall_barrier(x + dx, fence_y, z)
            || world.is_fence_or_tall_barrier(x, fence_y, z + dz))
    {
        return false;
    }
    if !world.is_solid_support(x + dx, y - 1, z)
        && !world.is_solid_support(x, y - 1, z + dz)
        && !world.is_solid_support(x + dx, y, z)
        && !world.is_solid_support(x, y, z + dz)
        && (ny >= y
            || (!world.is_solid_support(x + dx, ny - 1, z)
                && !world.is_solid_support(x, ny - 1, z + dz)))
    {
        return false;
    }
    for cy in col_min_y..=col_max_y {
        if cy == y + 1 && ny <= y {
            continue;
        }
        if ny > y && cy >= y + 1 {
            if !world.is_air_clear_for_jump(x + dx, cy, z)
                || !world.is_air_clear_for_jump(x, cy, z + dz)
            {
                return false;
            }
        } else if !world.is_passable(x + dx, cy, z) || !world.is_passable(x, cy, z + dz) {
            return false;
        }
    }
    true
}

#[inline]
fn has_headroom_range(world: &dyn VoxelWorld, x: i32, z: i32, start_y: i32, end_y: i32) -> bool {
    for cy in start_y..=end_y {
        if !world.is_passable(x, cy, z) {
            return false;
        }
    }
    true
}

#[inline]
fn has_jump_clear_range(world: &dyn VoxelWorld, x: i32, z: i32, start_y: i32, end_y: i32) -> bool {
    for cy in start_y..=end_y {
        if !world.is_air_clear_for_jump(x, cy, z) {
            return false;
        }
    }
    true
}

#[inline]
fn has_safe_diag_lily_corner(
    world: &dyn VoxelWorld,
    origin_lily: bool,
    x: i32,
    y: i32,
    z: i32,
    dx: i32,
    dz: i32,
    ny: i32,
) -> bool {
    if !origin_lily && !world.is_lily_pad(x + dx, ny, z + dz) {
        return true;
    }
    world.is_standable(x + dx, y, z)
        || world.is_standable(x + dx, y - 1, z)
        || world.is_standable(x, y, z + dz)
        || world.is_standable(x, y - 1, z + dz)
}

#[inline]
fn has_takeoff_runway(
    world: &dyn VoxelWorld,
    x: i32,
    _y: i32,
    z: i32,
    dx: i32,
    dz: i32,
    from_surf: f64,
) -> bool {
    let bx = x - dx;
    let bz = z - dz;
    let base_y = (from_surf + 0.25).floor() as i32;
    let mut back_surf = world.standing_surface_y(bx, base_y, bz);
    if back_surf.is_nan() {
        back_surf = world.standing_surface_y(bx, base_y - 1, bz);
    }
    !back_surf.is_nan()
        && (back_surf - from_surf).abs() <= 0.15
        && world.can_jump_from(bx, base_y, bz)
        && world.traversal_penalty(bx, base_y, bz) == 0.0
        && world.is_passable(bx, base_y + 1, bz)
}

pub fn ground_goal_pred(world: &dyn VoxelWorld, g: BlockPos3i) -> impl Fn(i32, i32, i32) -> bool {
    let exact = world.is_standable(g.x, g.y, g.z)
        || world.is_climbable(g.x, g.y, g.z)
        || world.is_swimmable(g.x, g.y, g.z);
    move |x, y, z| x == g.x && z == g.z && if exact { y == g.y } else { (y - g.y).abs() <= 1 }
}

pub fn resolve_surface_y(world: &dyn VoxelWorld, x: i32, y: i32, z: i32, kind: MoveKind) -> f64 {
    if matches!(kind, MoveKind::Climb | MoveKind::Swim | MoveKind::Fly) {
        return y as f64;
    }
    let s = world.standing_surface_y(x, y, z);
    if s.is_nan() { y as f64 } else { s }
}
