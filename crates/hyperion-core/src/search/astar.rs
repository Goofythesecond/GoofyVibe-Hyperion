//! Bare-metal A* search engine:
//! - Thread-local generation-stamped SoA arena (`O(1)` reset between searches — zero `memset`!)
//! - Power-of-2 open-addressed hash table (`<= 0.50` load, single cache line probes)
//! - Indexed 4-ary min-heap (`d = 4`) with branchless minimum-child selection
//! - Built-in direction-change turn-cost LUT so routes stay naturally smooth
//! - Stagnation early-abort + anytime partial-path recovery

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::math::{BlockPos3i, mix64, pack_pos, unpack_pos};
use crate::search::types::{FailureCode, MoveKind, RouteNode, RoutePlan, duration_nanos};

const EMPTY_SLOT: u32 = u32::MAX;
const HEAP_CLOSED: u32 = u32::MAX - 1;
const HEAP_NONE: u32 = u32::MAX;

/// Precomputed 9×9 turn cost lookup table (prev_dir_idx * 9 + cur_dir_idx).
const TURN_COST_LUT: [f32; 81] = build_turn_cost_lut();

const fn build_turn_cost_lut() -> [f32; 81] {
    let mut lut = [0.0_f32; 81];
    let mut p = 0usize;
    while p < 9 {
        let pdx = (p / 3) as i32 - 1;
        let pdz = (p % 3) as i32 - 1;
        if pdx != 0 || pdz != 0 {
            let mut c = 0usize;
            while c < 9 {
                let sdx = (c / 3) as i32 - 1;
                let sdz = (c % 3) as i32 - 1;
                if (sdx != 0 || sdz != 0) && (sdx != pdx || sdz != pdz) {
                    let dot = sdx * pdx + sdz * pdz;
                    lut[p * 9 + c] = if dot > 0 {
                        0.06
                    } else if dot == 0 {
                        0.15
                    } else {
                        0.26
                    };
                }
                c += 1;
            }
        }
        p += 1;
    }
    lut
}

/// Reusable thread-local SoA scratchpad for zero-allocation A* searches.
pub struct SearchScratch {
    // Open-addressed key -> node_id map with O(1) generation stamp reset
    table_keys: Vec<u64>,
    table_ids: Vec<u32>,
    table_stamps: Vec<u32>,
    table_mask: usize,
    stamp_gen: u32,

    // Dense node SoA arrays
    keys: Vec<u64>,
    g_score: Vec<f32>,
    h_score: Vec<f32>,
    parent: Vec<u32>,
    move_kind: Vec<u8>,
    heap_pos: Vec<u32>,
    node_count: usize,

    // Indexed 4-ary min-heap (stores node_id + cached f_score for cache-hot comparisons)
    heap_ids: Vec<u32>,
    heap_f: Vec<f32>,
    heap_h: Vec<f32>,
    heap_size: usize,
}

impl Default for SearchScratch {
    fn default() -> Self {
        Self::with_capacity(1024)
    }
}

impl SearchScratch {
    pub fn with_capacity(expected_nodes: usize) -> Self {
        let cap = expected_nodes.next_power_of_two().max(256);
        let t_cap = (cap * 2).next_power_of_two();
        Self {
            table_keys: vec![0; t_cap],
            table_ids: vec![EMPTY_SLOT; t_cap],
            table_stamps: vec![0; t_cap],
            table_mask: t_cap - 1,
            stamp_gen: 1,
            keys: Vec::with_capacity(cap),
            g_score: Vec::with_capacity(cap),
            h_score: Vec::with_capacity(cap),
            parent: Vec::with_capacity(cap),
            move_kind: Vec::with_capacity(cap),
            heap_pos: Vec::with_capacity(cap),
            node_count: 0,
            heap_ids: Vec::with_capacity(cap),
            heap_f: Vec::with_capacity(cap),
            heap_h: Vec::with_capacity(cap),
            heap_size: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self, expected_nodes: usize) {
        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.table_stamps.fill(0);
            self.stamp_gen = 1;
        }
        let min_table = (expected_nodes.saturating_mul(2)).next_power_of_two().max(256);
        if self.table_keys.len() < min_table {
            self.table_keys.resize(min_table, 0);
            self.table_ids.resize(min_table, EMPTY_SLOT);
            self.table_stamps.resize(min_table, 0);
            self.table_mask = min_table - 1;
            self.stamp_gen = self.stamp_gen.wrapping_add(1).max(1);
        }
        self.keys.clear();
        self.g_score.clear();
        self.h_score.clear();
        self.parent.clear();
        self.move_kind.clear();
        self.heap_pos.clear();
        self.node_count = 0;
        self.heap_ids.clear();
        self.heap_f.clear();
        self.heap_h.clear();
        self.heap_size = 0;
    }

    #[inline(always)]
    fn slot_for(&self, key: u64) -> usize {
        (mix64(key) as usize) & self.table_mask
    }

    fn grow_table(&mut self) {
        let new_cap = (self.table_keys.len() * 2).max(512);
        let new_mask = new_cap - 1;
        let new_gen = 1u32;
        let mut new_keys = vec![0u64; new_cap];
        let mut new_ids = vec![EMPTY_SLOT; new_cap];
        let mut new_stamps = vec![0u32; new_cap];

        for id in 0..self.node_count {
            let k = self.keys[id];
            let mut slot = (mix64(k) as usize) & new_mask;
            while new_stamps[slot] == new_gen {
                slot = (slot + 1) & new_mask;
            }
            new_keys[slot] = k;
            new_ids[slot] = id as u32;
            new_stamps[slot] = new_gen;
        }
        self.table_keys = new_keys;
        self.table_ids = new_ids;
        self.table_stamps = new_stamps;
        self.table_mask = new_mask;
        self.stamp_gen = new_gen;
    }

    #[inline]
    fn find_or_insert(
        &mut self,
        key: u64,
        g: f32,
        h: f32,
        parent: u32,
        kind: MoveKind,
    ) -> (u32, bool) {
        if (self.node_count + 1) * 2 >= self.table_keys.len() {
            self.grow_table();
        }
        let epoch = self.stamp_gen;
        let mask = self.table_mask;
        let mut slot = self.slot_for(key);
        loop {
            if self.table_stamps[slot] != epoch {
                let id = self.node_count as u32;
                self.node_count += 1;
                self.table_stamps[slot] = epoch;
                self.table_keys[slot] = key;
                self.table_ids[slot] = id;
                self.keys.push(key);
                self.g_score.push(g);
                self.h_score.push(h);
                self.parent.push(parent);
                self.move_kind.push(kind as u8);
                self.heap_pos.push(HEAP_NONE);
                return (id, true);
            }
            if self.table_keys[slot] == key {
                return (self.table_ids[slot], false);
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline(always)]
    fn better(f_a: f32, h_a: f32, f_b: f32, h_b: f32) -> bool {
        f_a < f_b || (f_a == f_b && h_a < h_b)
    }

    #[inline]
    fn push_or_decrease(&mut self, id: u32, f: f32, h: f32) {
        let mut idx = self.heap_pos[id as usize];
        if idx == HEAP_NONE {
            idx = self.heap_size as u32;
            self.heap_size += 1;
            if self.heap_ids.len() < self.heap_size {
                self.heap_ids.push(id);
                self.heap_f.push(f);
                self.heap_h.push(h);
            } else {
                self.heap_ids[idx as usize] = id;
                self.heap_f[idx as usize] = f;
                self.heap_h[idx as usize] = h;
            }
        } else {
            self.heap_f[idx as usize] = f;
            self.heap_h[idx as usize] = h;
        }
        // Sift up in 4-ary heap
        let mut i = idx as usize;
        while i > 0 {
            let p = (i - 1) >> 2;
            let pf = self.heap_f[p];
            let ph = self.heap_h[p];
            if !Self::better(f, h, pf, ph) {
                break;
            }
            let pid = self.heap_ids[p];
            self.heap_ids[i] = pid;
            self.heap_f[i] = pf;
            self.heap_h[i] = ph;
            self.heap_pos[pid as usize] = i as u32;
            i = p;
        }
        self.heap_ids[i] = id;
        self.heap_f[i] = f;
        self.heap_h[i] = h;
        self.heap_pos[id as usize] = i as u32;
    }

    #[inline]
    fn pop_min(&mut self) -> u32 {
        let top = self.heap_ids[0];
        self.heap_pos[top as usize] = HEAP_CLOSED;
        self.heap_size -= 1;
        let sz = self.heap_size;
        if sz == 0 {
            return top;
        }
        let lid = self.heap_ids[sz];
        let lf = self.heap_f[sz];
        let lh = self.heap_h[sz];

        let mut i = 0usize;
        loop {
            let c0 = (i << 2) + 1;
            if c0 >= sz {
                break;
            }
            let mut best = c0;
            let mut bf = self.heap_f[c0];
            let mut bh = self.heap_h[c0];
            let end = (c0 + 4).min(sz);
            for c in (c0 + 1)..end {
                let cf = self.heap_f[c];
                let ch = self.heap_h[c];
                if Self::better(cf, ch, bf, bh) {
                    best = c;
                    bf = cf;
                    bh = ch;
                }
            }
            if !Self::better(bf, bh, lf, lh) {
                break;
            }
            let bid = self.heap_ids[best];
            self.heap_ids[i] = bid;
            self.heap_f[i] = bf;
            self.heap_h[i] = bh;
            self.heap_pos[bid as usize] = i as u32;
            i = best;
        }
        self.heap_ids[i] = lid;
        self.heap_f[i] = lf;
        self.heap_h[i] = lh;
        self.heap_pos[lid as usize] = i as u32;
        top
    }
}

thread_local! {
    static SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::with_capacity(2048));
}

/// Runs weighted A* using thread-local zero-alloc `SearchScratch`.
#[allow(clippy::too_many_arguments)]
pub fn astar_search<G, H, E, S>(
    solver_id: &'static str,
    start: BlockPos3i,
    goal: BlockPos3i,
    max_iterations: usize,
    deadline: Instant,
    heuristic_weight: f32,
    cancelled: Option<&AtomicBool>,
    mut is_goal: G,
    mut heuristic: H,
    mut expand: E,
    mut resolve_surface: S,
    start_move_kind: MoveKind,
    stagnation_limit: usize,
    allow_partial: bool,
) -> RoutePlan
where
    G: FnMut(i32, i32, i32) -> bool,
    H: FnMut(i32, i32, i32) -> f32,
    E: FnMut(i32, i32, i32, MoveKind, &mut dyn FnMut(i32, i32, i32, f32, MoveKind)),
    S: FnMut(i32, i32, i32, MoveKind) -> f64,
{
    let start_instant = Instant::now();
    if cancelled.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return RoutePlan::cancelled(solver_id, 0, 0);
    }
    if start_instant > deadline {
        return RoutePlan::no_path(
            solver_id,
            0,
            0,
            FailureCode::Timeout,
            "Timed out before search started",
            Some(start),
        );
    }

    SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        let manhattan = ((goal.x - start.x).abs()
            + (goal.y - start.y).abs()
            + (goal.z - start.z).abs()) as usize;
        let expected = (manhattan * 16).clamp(256, 16_384);
        let h_scale = heuristic_weight + 1e-4;
        s.reset(expected);

        let start_key = pack_pos(start.x, start.y, start.z);
        let start_h = heuristic(start.x, start.y, start.z);
        let (start_id, _) = s.find_or_insert(start_key, 0.0, start_h, u32::MAX, start_move_kind);
        s.push_or_decrease(start_id, start_h * h_scale, start_h);

        let mut best_id = start_id;
        let mut best_h = start_h;
        let mut expanded: usize = 0;
        let mut stale_since_best: usize = 0;

        // Small stack-reusable neighbor buffer to avoid borrowing `s` across callback
        let mut nbr_buf: Vec<(i32, i32, i32, f32, MoveKind)> = Vec::with_capacity(40);

        while s.heap_size > 0 {
            if (expanded & 511) == 511 && cancelled.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return RoutePlan::cancelled(
                    solver_id,
                    expanded,
                    duration_nanos(start_instant.elapsed()),
                );
            }
            if (expanded & 127) == 127 && Instant::now() > deadline {
                return finish_incomplete(
                    solver_id,
                    best_id,
                    start_id,
                    &s,
                    &mut resolve_surface,
                    expanded,
                    start_instant.elapsed(),
                    FailureCode::Timeout,
                    "Timed out before reaching goal",
                    allow_partial,
                );
            }

            let curr_id = s.pop_min();
            let curr_key = s.keys[curr_id as usize];
            let (cx, cy, cz) = unpack_pos(curr_key);

            if is_goal(cx, cy, cz) {
                let nodes = reconstruct(curr_id, start_id, &s, &mut resolve_surface);
                let total_cost = s.g_score[curr_id as usize] as f64;
                return RoutePlan::success(
                    solver_id,
                    nodes,
                    total_cost,
                    expanded,
                    duration_nanos(start_instant.elapsed()),
                    "OK",
                );
            }

            let ch = s.h_score[curr_id as usize];
            if ch + 0.05 < best_h {
                best_h = ch;
                best_id = curr_id;
                stale_since_best = 0;
            } else if stagnation_limit > 0 {
                stale_since_best += 1;
                if stale_since_best >= stagnation_limit {
                    return finish_incomplete(
                        solver_id,
                        best_id,
                        start_id,
                        &s,
                        &mut resolve_surface,
                        expanded,
                        start_instant.elapsed(),
                        FailureCode::BudgetExhausted,
                        "Stagnation early-abort",
                        allow_partial,
                    );
                }
            }

            expanded += 1;
            if expanded >= max_iterations {
                return finish_incomplete(
                    solver_id,
                    best_id,
                    start_id,
                    &s,
                    &mut resolve_surface,
                    expanded,
                    start_instant.elapsed(),
                    FailureCode::BudgetExhausted,
                    "Iteration budget exhausted",
                    allow_partial,
                );
            }

            let curr_g = s.g_score[curr_id as usize];
            let curr_kind = MoveKind::from_u8(s.move_kind[curr_id as usize]);
            let parent_id = s.parent[curr_id as usize];
            let prev_dir_row = if parent_id != u32::MAX {
                let (px, _, pz) = unpack_pos(s.keys[parent_id as usize]);
                let pdx = (cx - px).signum();
                let pdz = (cz - pz).signum();
                (((pdx + 1) * 3 + (pdz + 1)) as usize) * 9
            } else {
                4 * 9 // (0, 0) -> zero turn cost row
            };

            nbr_buf.clear();
            expand(cx, cy, cz, curr_kind, &mut |nx, ny, nz, step_cost, kind| {
                nbr_buf.push((nx, ny, nz, step_cost, kind));
            });

            for &(nx, ny, nz, step_cost, kind) in &nbr_buf {
                if !step_cost.is_finite() || step_cost < 0.0 {
                    continue;
                }
                let sdx = (nx - cx).signum();
                let sdz = (nz - cz).signum();
                let turn_cost = TURN_COST_LUT[prev_dir_row + ((sdx + 1) * 3 + (sdz + 1)) as usize];
                let tentative_g = curr_g + step_cost + turn_cost;
                let nkey = pack_pos(nx, ny, nz);

                let (nid, is_new) = {
                    let h = heuristic(nx, ny, nz);
                    s.find_or_insert(nkey, tentative_g, h, curr_id, kind)
                };
                if is_new {
                    let nh = s.h_score[nid as usize];
                    s.push_or_decrease(nid, tentative_g + nh * h_scale, nh);
                } else {
                    let hp = s.heap_pos[nid as usize];
                    if hp != HEAP_CLOSED && tentative_g + 1e-4 < s.g_score[nid as usize] {
                        s.g_score[nid as usize] = tentative_g;
                        s.parent[nid as usize] = curr_id;
                        s.move_kind[nid as usize] = kind as u8;
                        let nh = s.h_score[nid as usize];
                        s.push_or_decrease(nid, tentative_g + nh * h_scale, nh);
                    }
                }
            }
        }

        finish_incomplete(
            solver_id,
            best_id,
            start_id,
            &s,
            &mut resolve_surface,
            expanded,
            start_instant.elapsed(),
            FailureCode::GoalUnreachable,
            "Open set exhausted before reaching goal",
            allow_partial,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn finish_incomplete<S>(
    solver_id: &'static str,
    best_id: u32,
    start_id: u32,
    s: &SearchScratch,
    resolve_surface: &mut S,
    expanded: usize,
    elapsed: Duration,
    code: FailureCode,
    note: &str,
    allow_partial: bool,
) -> RoutePlan
where
    S: FnMut(i32, i32, i32, MoveKind) -> f64,
{
    let nanos = duration_nanos(elapsed);
    if allow_partial && best_id != start_id {
        let nodes = reconstruct(best_id, start_id, s, resolve_surface);
        if nodes.len() >= 2 {
            return RoutePlan::partial(
                solver_id,
                nodes,
                s.g_score[best_id as usize] as f64,
                expanded,
                nanos,
                code,
                note,
            );
        }
    }
    let (fx, fy, fz) = unpack_pos(s.keys[best_id as usize]);
    RoutePlan::no_path(
        solver_id,
        expanded,
        nanos,
        code,
        note,
        Some(BlockPos3i::new(fx, fy, fz)),
    )
}

fn reconstruct<S>(
    end_id: u32,
    start_id: u32,
    s: &SearchScratch,
    resolve_surface: &mut S,
) -> Vec<RouteNode>
where
    S: FnMut(i32, i32, i32, MoveKind) -> f64,
{
    let mut nodes = Vec::with_capacity(64);
    let mut cur = end_id;
    let mut guard = 0usize;
    while cur != u32::MAX && guard < 100_000 {
        let (x, y, z) = unpack_pos(s.keys[cur as usize]);
        let kind = MoveKind::from_u8(s.move_kind[cur as usize]);
        let surf = resolve_surface(x, y, z, kind);
        nodes.push(RouteNode::grid(x, y, z, surf, kind));
        if cur == start_id {
            break;
        }
        cur = s.parent[cur as usize];
        guard += 1;
    }
    nodes.reverse();
    nodes
}
