/*
 * Hyperion Pathfinder Portable C99 ABI Header (ABI v1)
 * Drop-in header for C/C++/Zig and Java 25 Panama FFM.
 */

#ifndef HYPERION_H
#define HYPERION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HyperionWorld HyperionWorld;
typedef struct HyperionExecutor HyperionExecutor;

typedef struct HyperionCalibratedParams {
    float canopy_penalty;
    float head_hitter_bonus;
    float wall_comfort_mult;
    float sprint_swim_cost_mult;
    float early_jump_lead_scale;
    float parkour_back_edge_offset;
    float corner_brake_horizon_scale;
    float goal_coast_mult;
    float neural_gaze_blend;
    float gaze_look_dist_scale;
    float pitch_slope_gain;
    float sj_zero_dwell_prob;
} HyperionCalibratedParams;

typedef struct HyperionConfig {
    float heatness;
    float variation_strength;
    float wall_cost;
    float jump_cost;
    float drop_cost;
    float goal_weight;
    float step_talisman_override; /* <= 0.0: auto-read native_step_height; > 0.0: explicit talisman override */
    uint8_t enable_sprint;
    uint8_t enable_sprint_jump;
    uint8_t enable_head_hitter_boost;
    uint8_t enable_sprint_swim;
    uint8_t enable_early_jumps;
    uint8_t enable_no_sneak_parkour;
    uint8_t enable_human_look;
    uint8_t enable_neural_gaze;
    uint8_t enable_auto_repath;
    uint8_t enable_fallback_solvers;
    uint8_t _pad[2];
    float surprise_reaction_median_ms;
    float surprise_reaction_min_ms;
    float surprise_reaction_max_ms;
    HyperionCalibratedParams calibrated;
} HyperionConfig;

typedef struct HyperionPlayerSnapshot {
    double x;
    double y;
    double z;
    double vx;
    double vy;
    double vz;
    float yaw;
    float pitch;
    bool on_ground;
    bool horizontal_collision;
    bool in_water;
    bool under_water;
    bool is_swimming_pose;
    bool flying;
    bool may_fly;
    bool sprinting;
    bool using_item;
    bool on_climbable;
    int32_t food_level;
    int32_t air_supply;
    float max_jump_height;
    float move_speed_scale;
    float native_step_height;
    bool can_breathe_underwater;
    float water_speed_scale;
    float safe_fall_distance;
} HyperionPlayerSnapshot;

typedef struct HyperionMovementInput {
    bool forward;
    bool backward;
    bool left;
    bool right;
    bool jump;
    bool sneak;
    bool sprint;
} HyperionMovementInput;

typedef struct HyperionQuantizedTurn {
    int32_t yaw_steps;
    int32_t pitch_steps;
    double sens_factor;
    double applied_dyaw_deg;
    double applied_dpitch_deg;
} HyperionQuantizedTurn;

typedef struct HyperionAimStep {
    float yaw;
    float pitch;
    float target_yaw;
    float target_pitch;
    HyperionQuantizedTurn turn;
    float yaw_vel_deg_per_sec;
} HyperionAimStep;

typedef struct HyperionExecDebugSnapshot {
    uint32_t state;
    uint32_t cursor_index;
    uint32_t target_index;
    uint32_t route_len;
    uint32_t active_kind;
    uint32_t speed_regime;
    uint32_t ticks_executing;
    uint32_t replans;
    uint32_t elastic_rejoins;
    uint32_t key_mask;
    uint32_t sj_block_mask;
    uint32_t flags;
    float target_x;
    float target_y;
    float target_z;
    float dist_goal_xz;
    float runway_dist;
    float min_sj_runway;
    float near_turn_deg;
    float upcoming_turn_deg;
    float rel_yaw_deg;
    float lateral_avoid_bias;
    float move_speed_scale;
    float max_step_height;
    uint64_t last_solve_nanos;
    uint64_t last_tick_nanos;
} HyperionExecDebugSnapshot;

uint32_t hyperion_version_abi(void);
HyperionConfig hyperion_default_config(void);

HyperionWorld* hyperion_world_new(void);
void hyperion_world_free(HyperionWorld* world);
void hyperion_world_clear(HyperionWorld* world);
void hyperion_world_push_slab(HyperionWorld* world, int32_t sx, int32_t sy, int32_t sz, const uint32_t* cells_4096);
void hyperion_world_set_cell(HyperionWorld* world, int32_t x, int32_t y, int32_t z, uint32_t packed_cell);
void hyperion_world_set_bamboo_offset(HyperionWorld* world, int32_t x, int32_t y, int32_t z, float ox, float oz);

HyperionExecutor* hyperion_exec_new(const HyperionConfig* cfg, uint64_t seed);
void hyperion_exec_free(HyperionExecutor* exec);
int32_t hyperion_exec_load_gaze_weights(HyperionExecutor* exec, const uint8_t* ptr, size_t len);
void hyperion_exec_set_step_talisman(HyperionExecutor* exec, float override_step_height);
void hyperion_exec_set_heatness(HyperionExecutor* exec, float heatness);
void hyperion_exec_set_goal_radius(HyperionExecutor* exec, float radius);
uint32_t hyperion_exec_get_route_info(const HyperionExecutor* exec, uint32_t* out_cursor, uint32_t* out_total, float* out_nodes_xyzk, uint32_t max_nodes);
uint64_t hyperion_exec_last_solve_nanos(const HyperionExecutor* exec);
int32_t hyperion_exec_get_debug(const HyperionExecutor* exec, HyperionExecDebugSnapshot* out_dbg);
int32_t hyperion_exec_start(HyperionExecutor* exec, const HyperionPlayerSnapshot* player, int32_t gx, int32_t gy, int32_t gz, const HyperionWorld* world);
void hyperion_exec_notify_block(HyperionExecutor* exec, int32_t x, int32_t y, int32_t z, uint8_t became_solid);
HyperionMovementInput hyperion_exec_tick(HyperionExecutor* exec, const HyperionPlayerSnapshot* player, const HyperionWorld* world, uint8_t* out_state);
HyperionAimStep hyperion_exec_step_camera(HyperionExecutor* exec, const HyperionPlayerSnapshot* player, double rx, double ry, double rz, double dt_sec, double sensitivity, uint8_t scoping, const HyperionWorld* world);

#ifdef __cplusplus
}
#endif

#endif /* HYPERION_H */
