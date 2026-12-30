use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::thread;
use std::time::Instant;

const PHYSICS_HZ: usize = 60;
const AI_HZ: usize = 10;
const FRAMES_PER_DECISION: usize = PHYSICS_HZ / AI_HZ;
const MACRO_TICKS: usize = 4; // 0.40s semi-MDP macro-tactical decision window (~26s effective horizon)
const FIXED_DT: f64 = 1.0 / (PHYSICS_HZ as f64);

const OBS_DIM: usize = 64;
const ACTOR_H: usize = 128;
const VALUE_H: usize = 128;
const TACTIC_DIM: usize = 6;
const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;

const ACTOR_WEIGHT_COUNT: usize =
    ACTOR_H * (OBS_DIM + 1) + ACTOR_H * (ACTOR_H + 1) + TACTIC_DIM * (ACTOR_H + 1);
const VALUE_WEIGHT_COUNT: usize =
    VALUE_H * (OBS_DIM + 1) + VALUE_H * (VALUE_H + 1) + (VALUE_H + 1);

// 6 Macro-Tactical Intents (matching src/ai/policyNetwork.ts)
const TACTIC_DIRECT_STRIKE: usize = 0;
const TACTIC_FLANK_LEFT: usize = 1;
const TACTIC_FLANK_RIGHT: usize = 2;
const TACTIC_PRY_LEFT: usize = 3;
const TACTIC_PRY_RIGHT: usize = 4;
const TACTIC_GOALSIDE_INTERCEPT: usize = 5;

// 5 Low-Level Hardware Track Actions (matching src/ai/policyActions.ts)
const ACT_STOP: usize = 0;
const ACT_FORWARD: usize = 1;
const ACT_REVERSE: usize = 2;
const ACT_LEFT: usize = 3;
const ACT_RIGHT: usize = 4;

const DEFAULT_PLUSH_FRICTION: f64 = 115.0;
const DEFAULT_PLUSH_DAMPING: f64 = 1.45;

const EPSILON: f64 = 0.0001;
const COLLISION_ITERATIONS: usize = 14;
const POSITION_SLOP: f64 = 0.005;
const TANK_TANK_RESTITUTION: f64 = 0.02;
const TANK_CONTACT_FRICTION: f64 = 0.28;
const TRACK_KINETIC_TRACTION_MU: f64 = 0.56;
const TRACK_STATIC_HOLD_MU: f64 = 0.82;
const IMPACT_JOLT_SPEED_THRESHOLD: f64 = 52.0;
const TANK_BALL_RESTITUTION: f64 = 0.32;
const TANK_WALL_RESTITUTION: f64 = 0.05;
const BOUNDS_REJECT_GUARD: f64 = 1e-6;

const REF_BODY_REAR_X: f64 = -43.719;
const REF_CHASSIS_LENGTH: f64 = 86.203;
const REF_CHASSIS_WIDTH: f64 = 83.154;
const REF_FORK_TIP_FRONT_X: f64 = 73.6;
const REF_FORK_TIP_CREST_Y: f64 = 39.225;
const REF_TRACK_GAUGE: f64 = 75.992;

const PART_COUNT: usize = 10;
const TOTAL_VERTS: usize = 42;
const PART_START: [usize; PART_COUNT] = [0, 4, 8, 12, 16, 20, 24, 28, 32, 37];
const PART_SIZE: [usize; PART_COUNT] = [4, 4, 4, 4, 4, 4, 4, 4, 5, 5];

const REF_PART_VERTS: [(f64, f64); TOTAL_VERTS] = [
    (-43.719, -41.577),
    (42.484, -41.577),
    (42.484, 41.577),
    (-43.719, 41.577),
    (42.484, -28.73),
    (46.8, -28.73),
    (46.8, 28.73),
    (42.484, 28.73),
    (42.484, -13.0),
    (54.128, -13.0),
    (51.6, 0.0),
    (42.484, 0.0),
    (42.484, 0.0),
    (51.6, 0.0),
    (54.128, 13.0),
    (42.484, 13.0),
    (42.484, -25.0),
    (60.95, -25.0),
    (54.128, -13.0),
    (42.484, -13.0),
    (42.484, 13.0),
    (54.128, 13.0),
    (60.95, 25.0),
    (42.484, 25.0),
    (56.2, -25.0),
    (62.95, -33.0),
    (67.9, -33.0),
    (60.95, -25.0),
    (56.2, 25.0),
    (60.95, 25.0),
    (67.9, 33.0),
    (62.95, 33.0),
    (62.95, -33.0),
    (68.95, -39.04),
    (71.8, -41.0),
    (73.6, -39.225),
    (67.9, -33.0),
    (62.95, 33.0),
    (67.9, 33.0),
    (73.6, 39.225),
    (71.8, 41.0),
    (68.95, 39.04),
];

const HULL_COUNT: usize = 8;
const REF_OUTER_HULL: [(f64, f64); HULL_COUNT] = [
    (-43.719, -41.577),
    (42.484, -41.577),
    (71.8, -41.0),
    (73.6, -39.225),
    (73.6, 39.225),
    (71.8, 41.0),
    (42.484, 41.577),
    (-43.719, 41.577),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Team {
    Red,
    Blue,
}

impl Team {
    fn opposite(self) -> Team {
        match self {
            Team::Red => Team::Blue,
            Team::Blue => Team::Red,
        }
    }
    fn attack_sign(self) -> f64 {
        match self {
            Team::Red => 1.0,
            Team::Blue => -1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Vec2 {
    x: f64,
    y: f64,
}

#[derive(Clone, Copy, Debug)]
struct TrackCommand {
    left: i8,
    right: i8,
}

const CMD_STOP: TrackCommand = TrackCommand { left: 0, right: 0 };
const CMD_FORWARD: TrackCommand = TrackCommand { left: 1, right: 1 };
const CMD_REVERSE: TrackCommand = TrackCommand { left: -1, right: -1 };
const CMD_LEFT: TrackCommand = TrackCommand { left: -1, right: 1 };
const CMD_RIGHT: TrackCommand = TrackCommand { left: 1, right: -1 };

fn action_to_cmd(action: usize) -> TrackCommand {
    match action {
        ACT_FORWARD => CMD_FORWARD,
        ACT_REVERSE => CMD_REVERSE,
        ACT_LEFT => CMD_LEFT,
        ACT_RIGHT => CMD_RIGHT,
        _ => CMD_STOP,
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct GoalSpec {
    center_y: f64,
    width: f64,
    depth: f64,
}

#[derive(Clone, Copy, Debug)]
struct VehicleConfig {
    geometry_scale: f64,
    mass_kg: f64,
    forward_speed: f64,
    reverse_speed: f64,
    turn_rate: f64,
    linear_accel: f64,
    linear_decel: f64,
    lateral_grip_accel: f64,
    angular_accel: f64,
    angular_decel: f64,
    pivot_forward_offset: f64,
    command_latency_frames: usize,
}

impl Default for VehicleConfig {
    fn default() -> Self {
        Self {
            geometry_scale: 1.0,
            mass_kg: 0.185,
            forward_speed: 180.0,
            reverse_speed: 155.0,
            turn_rate: 2.6,
            linear_accel: 2200.0,
            linear_decel: 2800.0,
            lateral_grip_accel: 3800.0,
            angular_accel: 36.0,
            angular_decel: 44.0,
            pivot_forward_offset: 13.8,
            command_latency_frames: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ArenaConfig {
    field_length: f64,
    field_width: f64,
    left_goal: GoalSpec,
    right_goal: GoalSpec,
    ball_radius: f64,
    ball_mass_kg: f64,
    ball_damping_per_sec: f64,
    ball_rolling_friction: f64,
    wall_restitution: f64,
    red_present: bool,
    blue_present: bool,
    red_vehicle: VehicleConfig,
    blue_vehicle: VehicleConfig,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        Self {
            field_length: 900.0,
            field_width: 600.0,
            left_goal: GoalSpec {
                center_y: 300.0,
                width: 200.0,
                depth: 48.0,
            },
            right_goal: GoalSpec {
                center_y: 300.0,
                width: 200.0,
                depth: 48.0,
            },
            ball_radius: 20.0,
            ball_mass_kg: 0.0027,
            ball_damping_per_sec: DEFAULT_PLUSH_DAMPING,
            ball_rolling_friction: DEFAULT_PLUSH_FRICTION,
            wall_restitution: 0.68,
            red_present: true,
            blue_present: true,
            red_vehicle: VehicleConfig::default(),
            blue_vehicle: VehicleConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct TankTelemetry {
    active_motor_seconds: f64,
    track_effort_seconds: f64,
    command_switches: u32,
    wall_stall_seconds: f64,
    track_slip_seconds: f64,
    opponent_collisions: u32,
    opponent_collision_impulse: f64,
    fault_collision_impulse: f64,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
struct Tank {
    team: Team,
    position: Vec2,
    velocity: Vec2,
    angle: f64,
    angular_velocity: f64,
    chassis_length: f64,
    chassis_width: f64,
    fork_reach: f64,
    rear_reach: f64,
    radius: f64,
    track_width: f64,
    spec: VehicleConfig,
    last_applied_cmd: TrackCommand,
    cmd_queue: Vec<TrackCommand>,
    telemetry: TankTelemetry,
}

impl Tank {
    fn new(team: Team, x: f64, y: f64, angle: f64, spec: VehicleConfig) -> Self {
        let s = spec.geometry_scale;
        let bounding_r = REF_FORK_TIP_FRONT_X.hypot(REF_FORK_TIP_CREST_Y);
        Self {
            team,
            position: Vec2 { x, y },
            velocity: Vec2 { x: 0.0, y: 0.0 },
            angle,
            angular_velocity: 0.0,
            chassis_length: REF_CHASSIS_LENGTH * s,
            chassis_width: REF_CHASSIS_WIDTH * s,
            fork_reach: REF_FORK_TIP_FRONT_X * s,
            rear_reach: REF_BODY_REAR_X.abs() * s,
            radius: bounding_r * s,
            track_width: REF_TRACK_GAUGE * s,
            spec,
            last_applied_cmd: CMD_STOP,
            cmd_queue: Vec::new(),
            telemetry: TankTelemetry::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Ball {
    position: Vec2,
    velocity: Vec2,
    radius: f64,
    mass: f64,
}

#[derive(Clone, Debug)]
struct GameState {
    config: ArenaConfig,
    frame: usize,
    time: f64,
    tanks: Vec<Tank>,
    ball: Ball,
    score_red: i32,
    score_blue: i32,
    last_goal: Option<Team>,
}

impl GameState {
    fn new(config: ArenaConfig) -> Self {
        let bounding_r = REF_FORK_TIP_FRONT_X.hypot(REF_FORK_TIP_CREST_Y);
        let kickoff_margin = (config.field_length * 0.22).min((bounding_r * 1.65).max(135.0));
        let mut tanks = Vec::with_capacity(2);
        if config.red_present {
            tanks.push(Tank::new(
                Team::Red,
                kickoff_margin,
                config.left_goal.center_y,
                0.0,
                config.red_vehicle,
            ));
        }
        if config.blue_present {
            tanks.push(Tank::new(
                Team::Blue,
                config.field_length - kickoff_margin,
                config.right_goal.center_y,
                std::f64::consts::PI,
                config.blue_vehicle,
            ));
        }
        Self {
            config,
            frame: 0,
            time: 0.0,
            tanks,
            ball: Ball {
                position: Vec2 {
                    x: config.field_length * 0.5,
                    y: config.field_width * 0.5,
                },
                velocity: Vec2 { x: 0.0, y: 0.0 },
                radius: config.ball_radius,
                mass: config.ball_mass_kg,
            },
            score_red: 0,
            score_blue: 0,
            last_goal: None,
        }
    }

    fn reset_for_kickoff(&mut self) {
        let fresh = GameState::new(self.config);
        let mut next_tanks = fresh.tanks;
        for nt in &mut next_tanks {
            if let Some(prev) = self.tanks.iter().find(|t| t.team == nt.team) {
                nt.telemetry = prev.telemetry;
            }
        }
        self.tanks = next_tanks;
        self.ball = fresh.ball;
    }

    fn tank_index(&self, team: Team) -> Option<usize> {
        self.tanks.iter().position(|t| t.team == team)
    }
}

#[derive(Clone, Copy, Debug)]
struct TankHistory {
    prev_cmd: TrackCommand,
    prev2_cmd: TrackCommand,
    prev_pos: Option<Vec2>,
    prev_angle: Option<f64>,
    turn_streak: i32,
    prev_time: Option<f64>,
    prev_ball_pos: Option<Vec2>,
    prev_ball_speed: Option<f64>,
    rolling_friction_est: f64,
    friction_samples: usize,
    clinch_seconds: f64,
}

impl Default for TankHistory {
    fn default() -> Self {
        Self {
            prev_cmd: CMD_STOP,
            prev2_cmd: CMD_STOP,
            prev_pos: None,
            prev_angle: None,
            turn_streak: 0,
            prev_time: None,
            prev_ball_pos: None,
            prev_ball_speed: None,
            rolling_friction_est: DEFAULT_PLUSH_FRICTION,
            friction_samples: 0,
            clinch_seconds: 0.0,
        }
    }
}

impl TankHistory {
    fn update_sensors(&mut self, state: &GameState, team: Team, tank_idx: usize) {
        let (est_f, cnt_f) = update_rolling_friction_estimate(state, self);
        let clinch_s = update_clinch_timer(state, team, tank_idx, self);
        self.rolling_friction_est = est_f;
        self.friction_samples = cnt_f;
        self.clinch_seconds = clinch_s;
    }

    fn effective_friction(&self, state: &GameState) -> f64 {
        if self.friction_samples > 0 {
            self.rolling_friction_est
        } else {
            state.config.ball_rolling_friction
        }
    }

    fn advance(&mut self, state: &GameState, tank_pos: Vec2, tank_ang: f64, motor_act: usize) {
        let cmd = action_to_cmd(motor_act);
        let next_streak = if motor_act == ACT_RIGHT {
            (self.turn_streak + 1).max(1)
        } else if motor_act == ACT_LEFT {
            (self.turn_streak - 1).min(-1)
        } else {
            0
        };
        self.prev2_cmd = self.prev_cmd;
        self.prev_cmd = cmd;
        self.prev_pos = Some(tank_pos);
        self.prev_angle = Some(tank_ang);
        self.turn_streak = next_streak;
        self.prev_time = Some(state.time);
        self.prev_ball_pos = Some(state.ball.position);
        self.prev_ball_speed = Some(state.ball.velocity.x.hypot(state.ball.velocity.y));
    }

    fn reset_after_kickoff(&mut self) {
        let kept_friction = self.rolling_friction_est;
        let kept_samples = self.friction_samples;
        *self = Self::default();
        self.rolling_friction_est = kept_friction;
        self.friction_samples = kept_samples;
    }
}

const MPC_HORIZON: usize = 9;

#[derive(Clone, Copy, Debug)]
struct MpcMemory {
    prev_plan: Option<[usize; MPC_HORIZON]>,
    last_action: usize,
    active_tactic: usize,
    tactic_hold_ticks: i32,
}

impl Default for MpcMemory {
    fn default() -> Self {
        Self {
            prev_plan: None,
            last_action: ACT_STOP,
            active_tactic: TACTIC_DIRECT_STRIKE,
            tactic_hold_ticks: 0,
        }
    }
}

fn ball_damping_for_friction(rolling_friction: f64) -> f64 {
    clamp(0.2 + rolling_friction * 0.0108, 0.12, 4.8)
}

fn estimate_ball_stop_distance(speed: f64, rolling_friction: f64, damping_per_sec: f64) -> f64 {
    if !speed.is_finite() || speed <= 0.5 {
        return 0.0;
    }
    let c = rolling_friction.max(4.0);
    let k = damping_per_sec.max(0.05);
    (speed / k - (c / (k * k)) * (1.0 + (k * speed) / c).ln()).max(0.0)
}

fn update_rolling_friction_estimate(state: &GameState, history: &TankHistory) -> (f64, usize) {
    let (Some(prev_time), Some(prev_bpos), Some(prev_bspd)) = (
        history.prev_time,
        history.prev_ball_pos,
        history.prev_ball_speed,
    ) else {
        return (history.rolling_friction_est, history.friction_samples);
    };
    let dt = state.time - prev_time;
    if !(0.025..=0.45).contains(&dt) {
        return (history.rolling_friction_est, history.friction_samples);
    }
    let cur_spd = state.ball.velocity.x.hypot(state.ball.velocity.y);
    if prev_bspd <= 28.0 || cur_spd <= 3.0 || cur_spd >= prev_bspd - 1.0 {
        return (history.rolling_friction_est, history.friction_samples);
    }
    let margin = state.ball.radius + 10.0;
    let fl = state.config.field_length;
    let fw = state.config.field_width;
    let bp = state.ball.position;
    let away_now = bp.x > margin && bp.x < fl - margin && bp.y > margin && bp.y < fw - margin;
    let away_prev = prev_bpos.x > margin
        && prev_bpos.x < fl - margin
        && prev_bpos.y > margin
        && prev_bpos.y < fw - margin;
    if !away_now || !away_prev {
        return (history.rolling_friction_est, history.friction_samples);
    }
    for tank in &state.tanks {
        let dist = (bp.x - tank.position.x).hypot(bp.y - tank.position.y);
        if dist <= tank.radius + state.ball.radius + 14.0 {
            return (history.rolling_friction_est, history.friction_samples);
        }
    }
    let mean_v = 0.5 * (prev_bspd + cur_spd);
    let decel = (prev_bspd - cur_spd) / dt;
    let sample_c = clamp((decel - 0.2 * mean_v) / (1.0 + 0.0108 * mean_v), 12.0, 360.0);
    let alpha = if history.friction_samples == 0 { 0.75 } else { 0.45 };
    (
        (1.0 - alpha) * history.rolling_friction_est + alpha * sample_c,
        history.friction_samples + 1,
    )
}

fn update_clinch_timer(
    state: &GameState,
    team: Team,
    tank_idx: usize,
    history: &TankHistory,
) -> f64 {
    let Some(prev_t) = history.prev_time else {
        return history.clinch_seconds;
    };
    let dt = clamp(state.time - prev_t, 0.0, 0.35);
    let ball_spd = state.ball.velocity.x.hypot(state.ball.velocity.y);
    let tank = &state.tanks[tank_idx];
    let (ms, mc) = tank.angle.sin_cos();
    let mp_off = 51.6 * tank.spec.geometry_scale;
    let d_me_pocket = (state.ball.position.x - (tank.position.x + mc * mp_off))
        .hypot(state.ball.position.y - (tank.position.y + ms * mp_off));
    let opp = state.tanks.iter().find(|c| c.team != team);
    let d_opp_pocket = opp
        .map(|o| {
            let (os, oc) = o.angle.sin_cos();
            let op_off = 51.6 * o.spec.geometry_scale;
            (state.ball.position.x - (o.position.x + oc * op_off))
                .hypot(state.ball.position.y - (o.position.y + os * op_off))
        })
        .unwrap_or(999.0);
    let in_clinch = ball_spd < 28.0
        && d_me_pocket < state.ball.radius + 44.0
        && d_opp_pocket < state.ball.radius + 48.0;
    if in_clinch {
        (history.clinch_seconds + dt).min(2.0)
    } else {
        (history.clinch_seconds - dt * 1.8).max(0.0)
    }
}

#[derive(Clone, Copy)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
    fn usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.f64().max(1e-12);
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}

fn move_toward(current: f64, target: f64, max_delta: f64) -> f64 {
    if (target - current).abs() <= max_delta {
        target
    } else {
        current + (target - current).signum() * max_delta
    }
}

fn normalize_angle(mut a: f64) -> f64 {
    let pi = std::f64::consts::PI;
    while a <= -pi {
        a += 2.0 * pi;
    }
    while a > pi {
        a -= 2.0 * pi;
    }
    a
}

// ======================= PHYSICS ENGINE =======================

fn step_game_iters(
    state: &mut GameState,
    red_cmd: TrackCommand,
    blue_cmd: TrackCommand,
    dt: f64,
    col_iters: usize,
) {
    state.last_goal = None;

    for tank in &mut state.tanks {
        let req = match tank.team {
            Team::Red => red_cmd,
            Team::Blue => blue_cmd,
        };
        let eff = dequeue_effective_cmd(tank, req);
        record_cmd_telemetry(tank, eff, dt);
        integrate_tank(tank, eff, dt);
    }

    integrate_ball(&mut state.ball, &state.config, dt);
    if enforce_ball_bounds(state, true) {
        state.time += dt;
        state.frame += 1;
        return;
    }

    let mut collided_pair = false;
    let mut pair_impulse = 0.0_f64;
    let mut tank0_toward = 0.0_f64;
    let mut tank1_toward = 0.0_f64;
    let mut clamped_any_wall = false;
    let pre_kin: [(f64, f64, f64); 2] = [
        state
            .tanks
            .first()
            .map(|t| (t.velocity.x, t.velocity.y, t.angular_velocity))
            .unwrap_or((0.0, 0.0, 0.0)),
        state
            .tanks
            .get(1)
            .map(|t| (t.velocity.x, t.velocity.y, t.angular_velocity))
            .unwrap_or((0.0, 0.0, 0.0)),
    ];

    for iter in 0..col_iters {
        let cfg = state.config;
        for tank in &mut state.tanks {
            let clamped = enforce_tank_bounds(tank, &cfg);
            if clamped {
                clamped_any_wall = true;
            }
            if iter == 0
                && clamped
                && (tank.last_applied_cmd.left != 0 || tank.last_applied_cmd.right != 0)
                && tank.velocity.x.hypot(tank.velocity.y) < tank.spec.forward_speed * 0.25
                && tank.angular_velocity.abs() < tank.spec.turn_rate * 0.25
            {
                tank.telemetry.wall_stall_seconds += dt;
            }
        }

        if state.tanks.len() == 2 {
            let (hit, max_norm_spd, t0_fault, t1_fault) =
                resolve_tank_pair(&mut state.tanks, pre_kin, iter);
            if hit {
                collided_pair = true;
                pair_impulse = pair_impulse.max(max_norm_spd);
                tank0_toward = tank0_toward.max(t0_fault);
                tank1_toward = tank1_toward.max(t1_fault);
            }
        }

        resolve_tank_ball_collisions(state);
        if enforce_ball_bounds(state, true) {
            break;
        }
    }

    if collided_pair && state.tanks.len() == 2 {
        state.tanks[0].telemetry.opponent_collisions += 1;
        state.tanks[0].telemetry.opponent_collision_impulse += pair_impulse;
        state.tanks[0].telemetry.fault_collision_impulse += tank0_toward;

        state.tanks[1].telemetry.opponent_collisions += 1;
        state.tanks[1].telemetry.opponent_collision_impulse += pair_impulse;
        state.tanks[1].telemetry.fault_collision_impulse += tank1_toward;

        for tank in &mut state.tanks {
            if (tank.last_applied_cmd.left != 0 || tank.last_applied_cmd.right != 0)
                && tank.velocity.x.hypot(tank.velocity.y) < tank.spec.forward_speed * 0.35
                && tank.angular_velocity.abs() < tank.spec.turn_rate * 0.35
            {
                tank.telemetry.track_slip_seconds += dt;
            }
        }
    } else if clamped_any_wall {
        for tank in &mut state.tanks {
            if (tank.last_applied_cmd.left != 0 || tank.last_applied_cmd.right != 0)
                && tank.velocity.x.hypot(tank.velocity.y) < tank.spec.forward_speed * 0.25
                && tank.angular_velocity.abs() < tank.spec.turn_rate * 0.25
            {
                tank.telemetry.track_slip_seconds += dt;
            }
        }
    }

    state.time += dt;
    state.frame += 1;
}

fn step_game(state: &mut GameState, red_cmd: TrackCommand, blue_cmd: TrackCommand, dt: f64) {
    step_game_iters(state, red_cmd, blue_cmd, dt, COLLISION_ITERATIONS);
}

fn dequeue_effective_cmd(tank: &mut Tank, requested: TrackCommand) -> TrackCommand {
    let latency = tank.spec.command_latency_frames;
    if latency == 0 {
        return requested;
    }
    while tank.cmd_queue.len() < latency {
        tank.cmd_queue.push(tank.last_applied_cmd);
    }
    tank.cmd_queue.push(requested);
    tank.cmd_queue.remove(0)
}

fn record_cmd_telemetry(tank: &mut Tank, cmd: TrackCommand, dt: f64) {
    let prev = tank.last_applied_cmd;
    let active_mag = (cmd.left.abs() + cmd.right.abs()) as f64;
    if active_mag > 0.0 {
        tank.telemetry.active_motor_seconds += dt;
        tank.telemetry.track_effort_seconds += 0.5 * active_mag * dt;
    }
    let changed = cmd.left != prev.left || cmd.right != prev.right;
    if changed && active_mag > 0.0 {
        let reversed =
            (prev.left as i32) * (cmd.left as i32) < 0 || (prev.right as i32) * (cmd.right as i32) < 0;
        tank.telemetry.command_switches += if reversed { 2 } else { 1 };
    }
    tank.last_applied_cmd = cmd;
}

fn integrate_tank(tank: &mut Tank, cmd: TrackCommand, dt: f64) {
    let spec = tank.spec;
    let active_tracks = cmd.left.abs() + cmd.right.abs();
    let (sin_a, cos_a) = tank.angle.sin_cos();
    let fwd_x = cos_a;
    let fwd_y = sin_a;
    let lat_x = -fwd_y;
    let lat_y = fwd_x;

    let cur_fwd = tank.velocity.x * fwd_x + tank.velocity.y * fwd_y;
    let cur_lat = tank.velocity.x * lat_x + tank.velocity.y * lat_y;

    if active_tracks > 0 {
        let long_in = ((cmd.left as f64) + (cmd.right as f64)) * 0.5;
        let turn_in = ((cmd.left as f64) - (cmd.right as f64)) * 0.5;

        let target_lin = if long_in >= 0.0 {
            long_in * spec.forward_speed
        } else {
            long_in * spec.reverse_speed
        };
        let target_ang = turn_in * spec.turn_rate;

        let lin_rate = if target_lin.abs() >= cur_fwd.abs() && target_lin * cur_fwd >= 0.0 {
            spec.linear_accel
        } else {
            spec.linear_decel
        };
        let ang_rate =
            if target_ang.abs() >= tank.angular_velocity.abs() && target_ang * tank.angular_velocity >= 0.0
            {
                spec.angular_accel
            } else {
                spec.angular_decel
            };

        let next_ang = move_toward(tank.angular_velocity, target_ang, ang_rate * dt);
        let next_fwd = move_toward(cur_fwd, target_lin, lin_rate * dt);
        let pivot_off = spec.pivot_forward_offset * spec.geometry_scale;
        let target_lat = -next_ang * pivot_off;
        let next_lat = move_toward(cur_lat, target_lat, spec.lateral_grip_accel * dt);

        tank.angular_velocity = next_ang;
        tank.velocity.x = fwd_x * next_fwd + lat_x * next_lat;
        tank.velocity.y = fwd_y * next_fwd + lat_y * next_lat;
    } else {
        tank.angular_velocity = move_toward(tank.angular_velocity, 0.0, spec.angular_decel * dt);
        let next_fwd = move_toward(cur_fwd, 0.0, spec.linear_decel * dt);
        let pivot_off = spec.pivot_forward_offset * spec.geometry_scale;
        let target_lat = -tank.angular_velocity * pivot_off;
        let next_lat = move_toward(cur_lat, target_lat, spec.lateral_grip_accel * dt);
        tank.velocity.x = fwd_x * next_fwd + lat_x * next_lat;
        tank.velocity.y = fwd_y * next_fwd + lat_y * next_lat;
    }

    let max_lin = spec.forward_speed.max(spec.reverse_speed)
        + (spec.pivot_forward_offset * spec.geometry_scale).abs() * spec.turn_rate;
    let spd = tank.velocity.x.hypot(tank.velocity.y);
    if spd > max_lin && max_lin > 0.0 {
        let s = max_lin / spd;
        tank.velocity.x *= s;
        tank.velocity.y *= s;
    }
    tank.angular_velocity = clamp(tank.angular_velocity, -spec.turn_rate, spec.turn_rate);

    let d_angle = tank.angular_velocity * dt;
    tank.angle = normalize_angle(tank.angle + d_angle);
    if tank.angular_velocity.abs() > 1e-5 {
        let (s, c) = (d_angle * 0.5).sin_cos();
        let vx = tank.velocity.x * c - tank.velocity.y * s;
        let vy = tank.velocity.x * s + tank.velocity.y * c;
        tank.position.x += vx * dt;
        tank.position.y += vy * dt;
    } else {
        tank.position.x += tank.velocity.x * dt;
        tank.position.y += tank.velocity.y * dt;
    }
}

fn integrate_ball(ball: &mut Ball, cfg: &ArenaConfig, dt: f64) {
    ball.position.x += ball.velocity.x * dt;
    ball.position.y += ball.velocity.y * dt;
    let exp_damp = (-cfg.ball_damping_per_sec * dt).exp();
    ball.velocity.x *= exp_damp;
    ball.velocity.y *= exp_damp;

    let spd = ball.velocity.x.hypot(ball.velocity.y);
    let drop = cfg.ball_rolling_friction * dt;
    if spd <= drop {
        ball.velocity.x = 0.0;
        ball.velocity.y = 0.0;
    } else if drop > 0.0 {
        let r = (spd - drop) / spd;
        ball.velocity.x *= r;
        ball.velocity.y *= r;
    }
}

fn enforce_tank_bounds(tank: &mut Tank, cfg: &ArenaConfig) -> bool {
    let r = tank.radius + BOUNDS_REJECT_GUARD;
    if tank.position.x >= r
        && tank.position.x <= cfg.field_length - r
        && tank.position.y >= r
        && tank.position.y <= cfg.field_width - r
    {
        return false;
    }
    let scale = tank.spec.geometry_scale;
    let (sin_a, cos_a) = tank.angle.sin_cos();
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for &(lx_raw, ly_raw) in &REF_OUTER_HULL {
        let lx = lx_raw * scale;
        let ly = ly_raw * scale;
        let wx = tank.position.x + cos_a * lx - sin_a * ly;
        let wy = tank.position.y + sin_a * lx + cos_a * ly;
        min_x = min_x.min(wx);
        max_x = max_x.max(wx);
        min_y = min_y.min(wy);
        max_y = max_y.max(wy);
    }

    let mut clamped = false;
    if min_x < 0.0 {
        tank.position.x -= min_x;
        tank.velocity.x = (0.0_f64).max(-tank.velocity.x * TANK_WALL_RESTITUTION);
        clamped = true;
    } else if max_x > cfg.field_length {
        tank.position.x -= max_x - cfg.field_length;
        tank.velocity.x = (0.0_f64).min(-tank.velocity.x * TANK_WALL_RESTITUTION);
        clamped = true;
    }

    if min_y < 0.0 {
        tank.position.y -= min_y;
        tank.velocity.y = (0.0_f64).max(-tank.velocity.y * TANK_WALL_RESTITUTION);
        clamped = true;
    } else if max_y > cfg.field_width {
        tank.position.y -= max_y - cfg.field_width;
        tank.velocity.y = (0.0_f64).min(-tank.velocity.y * TANK_WALL_RESTITUTION);
        clamped = true;
    }
    clamped
}

fn enforce_ball_bounds(state: &mut GameState, allow_score: bool) -> bool {
    let r = state.ball.radius;
    let rest = state.config.wall_restitution;
    let fw = state.config.field_width;
    let fl = state.config.field_length;

    if state.ball.position.y < r {
        state.ball.position.y = r;
        state.ball.velocity.y = state.ball.velocity.y.abs() * rest;
    } else if state.ball.position.y > fw - r {
        state.ball.position.y = fw - r;
        state.ball.velocity.y = -state.ball.velocity.y.abs() * rest;
    }

    if state.ball.position.x < r
        && resolve_end_wall_or_goal(state, true, state.config.left_goal, 0.0, 1.0, allow_score)
    {
        return true;
    }

    if state.ball.position.x > fl - r
        && resolve_end_wall_or_goal(state, false, state.config.right_goal, fl, -1.0, allow_score)
    {
        return true;
    }
    false
}

fn resolve_end_wall_or_goal(
    state: &mut GameState,
    is_left: bool,
    goal: GoalSpec,
    wall_x: f64,
    inward_nx: f64,
    allow_score: bool,
) -> bool {
    let half = goal.width * 0.5;
    let top_y = goal.center_y - half;
    let bot_y = goal.center_y + half;
    let rest = state.config.wall_restitution;

    if state.ball.position.y <= top_y || state.ball.position.y >= bot_y {
        state.ball.position.x = wall_x + inward_nx * state.ball.radius;
        state.ball.velocity.x = inward_nx * state.ball.velocity.x.abs() * rest;
        return false;
    }

    collide_ball_with_post(&mut state.ball, wall_x, top_y, rest);
    collide_ball_with_post(&mut state.ball, wall_x, bot_y, rest);

    if !allow_score {
        return false;
    }

    let crossed = if is_left {
        state.ball.position.x <= 0.0
    } else {
        state.ball.position.x >= wall_x
    };
    if crossed && state.ball.position.y >= top_y && state.ball.position.y <= bot_y {
        let scorer = if is_left { Team::Blue } else { Team::Red };
        match scorer {
            Team::Red => state.score_red += 1,
            Team::Blue => state.score_blue += 1,
        }
        state.last_goal = Some(scorer);
        state.reset_for_kickoff();
        return true;
    }
    false
}

fn collide_ball_with_post(ball: &mut Ball, post_x: f64, post_y: f64, rest: f64) {
    let dx = ball.position.x - post_x;
    let dy = ball.position.y - post_y;
    let dist = dx.hypot(dy);
    if dist >= ball.radius || dist <= EPSILON {
        return;
    }
    let nx = dx / dist;
    let ny = dy / dist;
    let overlap = ball.radius - dist;
    ball.position.x += nx * overlap;
    ball.position.y += ny * overlap;

    let vn = ball.velocity.x * nx + ball.velocity.y * ny;
    if vn < 0.0 {
        ball.velocity.x -= (1.0 + rest) * vn * nx;
        ball.velocity.y -= (1.0 + rest) * vn * ny;
    }
}

fn write_tank_geometry(
    tank: &Tank,
    verts: &mut [(f64, f64); TOTAL_VERTS],
    bounds: &mut [(f64, f64, f64, f64); PART_COUNT],
) {
    let scale = tank.spec.geometry_scale;
    let (sin_a, cos_a) = tank.angle.sin_cos();
    let ox = tank.position.x;
    let oy = tank.position.y;

    for i in 0..TOTAL_VERTS {
        let lx = REF_PART_VERTS[i].0 * scale;
        let ly = REF_PART_VERTS[i].1 * scale;
        verts[i] = (ox + cos_a * lx - sin_a * ly, oy + sin_a * lx + cos_a * ly);
    }

    for p in 0..PART_COUNT {
        let start = PART_START[p];
        let count = PART_SIZE[p];
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &(x, y) in &verts[start..start + count] {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        bounds[p] = (min_x, min_y, max_x, max_y);
    }
}

fn resolve_tank_pair(
    tanks: &mut [Tank],
    pre_kin: [(f64, f64, f64); 2],
    iter: usize,
) -> (bool, f64, f64, f64) {
    let cdx = tanks[1].position.x - tanks[0].position.x;
    let cdy = tanks[1].position.y - tanks[0].position.y;
    let max_reach = tanks[0].radius + tanks[1].radius + BOUNDS_REJECT_GUARD;
    if cdx * cdx + cdy * cdy > max_reach * max_reach {
        return (false, 0.0, 0.0, 0.0);
    }

    let mut verts_a = [(0.0, 0.0); TOTAL_VERTS];
    let mut verts_b = [(0.0, 0.0); TOTAL_VERTS];
    let mut bounds_a = [(0.0, 0.0, 0.0, 0.0); PART_COUNT];
    let mut bounds_b = [(0.0, 0.0, 0.0, 0.0); PART_COUNT];

    write_tank_geometry(&tanks[0], &mut verts_a, &mut bounds_a);
    write_tank_geometry(&tanks[1], &mut verts_b, &mut bounds_b);

    let inv_a = 1.0 / tanks[0].spec.mass_kg;
    let inv_b = 1.0 / tanks[1].spec.mass_kg;

    let (sin_a, cos_a) = tanks[0].angle.sin_cos();
    let (sin_b, cos_b) = tanks[1].angle.sin_cos();
    let cmd_a = tanks[0].last_applied_cmd;
    let long_a = ((cmd_a.left as f64) + (cmd_a.right as f64)) * 0.5;
    let turn_a = ((cmd_a.left as f64) - (cmd_a.right as f64)) * 0.5;
    let cmd_b = tanks[1].last_applied_cmd;
    let long_b = ((cmd_b.left as f64) + (cmd_b.right as f64)) * 0.5;
    let turn_b = ((cmd_b.left as f64) - (cmd_b.right as f64)) * 0.5;

    let mut collided = false;
    let mut max_norm_spd = 0.0_f64;
    let mut fault_a = 0.0_f64;
    let mut fault_b = 0.0_f64;

    let pair_dist = cdx.hypot(cdy).max(1.0);
    let pair_nx = cdx / pair_dist;
    let pair_ny = cdy / pair_dist;
    let (pvx_a, pvy_a, pom_a) = pre_kin[0];
    let (pvx_b, pvy_b, pom_b) = pre_kin[1];

    let v_com_into_a = (pvx_a * pair_nx + pvy_a * pair_ny).max(0.0);
    let v_com_into_b = (-(pvx_b * pair_nx + pvy_b * pair_ny)).max(0.0);
    let drv_spd_a = if long_a >= 0.0 {
        tanks[0].spec.forward_speed
    } else {
        tanks[0].spec.reverse_speed
    };
    let drv_spd_b = if long_b >= 0.0 {
        tanks[1].spec.forward_speed
    } else {
        tanks[1].spec.reverse_speed
    };
    let drive_into_a = (long_a * (cos_a * pair_nx + sin_a * pair_ny) * drv_spd_a).max(0.0)
        + turn_a.abs() * tanks[0].spec.turn_rate * 36.0;
    let drive_into_b = (-long_b * (cos_b * pair_nx + sin_b * pair_ny) * drv_spd_b).max(0.0)
        + turn_b.abs() * tanks[1].spec.turn_rate * 36.0;

    let push_a = (v_com_into_a + pom_a.abs() * 28.0).max(drive_into_a * 0.45);
    let push_b = (v_com_into_b + pom_b.abs() * 28.0).max(drive_into_b * 0.45);

    let mut comp_a = inv_a;
    let mut comp_b = inv_b;
    if push_a >= 1.0 && push_b < 8.0 {
        let max_trac_a = tanks[0].spec.mass_kg * TRACK_KINETIC_TRACTION_MU;
        let hold_b = tanks[1].spec.mass_kg * TRACK_STATIC_HOLD_MU;
        let breakaway = ((max_trac_a - hold_b) / max_trac_a.max(1e-6)).max(0.0);
        let imp_exc = if v_com_into_a > IMPACT_JOLT_SPEED_THRESHOLD {
            ((v_com_into_a - IMPACT_JOLT_SPEED_THRESHOLD) / 140.0).min(1.0)
        } else {
            0.0
        };
        let imp_yield = 0.04 * (tanks[0].spec.mass_kg / tanks[1].spec.mass_kg) * imp_exc;
        comp_a = inv_a;
        comp_b = inv_b * breakaway.max(imp_yield);
    } else if push_b >= 1.0 && push_a < 8.0 {
        let max_trac_b = tanks[1].spec.mass_kg * TRACK_KINETIC_TRACTION_MU;
        let hold_a = tanks[0].spec.mass_kg * TRACK_STATIC_HOLD_MU;
        let breakaway = ((max_trac_b - hold_a) / max_trac_b.max(1e-6)).max(0.0);
        let imp_exc = if v_com_into_b > IMPACT_JOLT_SPEED_THRESHOLD {
            ((v_com_into_b - IMPACT_JOLT_SPEED_THRESHOLD) / 140.0).min(1.0)
        } else {
            0.0
        };
        let imp_yield = 0.04 * (tanks[1].spec.mass_kg / tanks[0].spec.mass_kg) * imp_exc;
        comp_b = inv_b;
        comp_a = inv_a * breakaway.max(imp_yield);
    } else if push_a >= 8.0 && push_b >= 8.0 {
        let psum = push_a + push_b;
        comp_a = inv_a * (2.0 * push_b / psum);
        comp_b = inv_b * (2.0 * push_a / psum);
    }

    if iter >= 6 {
        let floor = 0.15 * inv_a.min(inv_b);
        comp_a = comp_a.max(floor);
        comp_b = comp_b.max(floor);
    }
    let comp_sum = {
        let s = comp_a + comp_b;
        if s > 0.0 { s } else { inv_a + inv_b }
    };
    let share_a = comp_a / comp_sum;
    let share_b = comp_b / comp_sum;

    for pa in 0..PART_COUNT {
        let ba = bounds_a[pa];
        for pb in 0..PART_COUNT {
            let bb = bounds_b[pb];
            if ba.2 + BOUNDS_REJECT_GUARD < bb.0
                || bb.2 + BOUNDS_REJECT_GUARD < ba.0
                || ba.3 + BOUNDS_REJECT_GUARD < bb.1
                || bb.3 + BOUNDS_REJECT_GUARD < ba.1
            {
                continue;
            }
            if let Some((nx, ny, pen, cx, cy)) = sat_part_collision(
                &verts_a[PART_START[pa]..PART_START[pa] + PART_SIZE[pa]],
                &verts_b[PART_START[pb]..PART_START[pb] + PART_SIZE[pb]],
            ) {
                collided = true;
                let r_ax = cx - tanks[0].position.x;
                let r_ay = cy - tanks[0].position.y;
                let r_bx = cx - tanks[1].position.x;
                let r_by = cy - tanks[1].position.y;
                let r_cross_na = r_ax * ny - r_ay * nx;
                let r_cross_nb = r_bx * ny - r_by * nx;

                fault_a = fault_a.max(push_a);
                fault_b = fault_b.max(push_b);

                let rvx = tanks[1].velocity.x - tanks[0].velocity.x;
                let rvy = tanks[1].velocity.y - tanks[0].velocity.y;
                let closing = (-(rvx * nx + rvy * ny)).max(0.0);
                max_norm_spd = max_norm_spd.max(closing);

                let corr = (pen - POSITION_SLOP).max(0.0) / comp_sum;
                if corr > 0.0 {
                    tanks[0].position.x -= nx * corr * comp_a;
                    tanks[0].position.y -= ny * corr * comp_a;
                    tanks[1].position.x += nx * corr * comp_b;
                    tanks[1].position.y += ny * corr * comp_b;
                    write_tank_geometry(&tanks[0], &mut verts_a, &mut bounds_a);
                    write_tank_geometry(&tanks[1], &mut verts_b, &mut bounds_b);
                }

                let mut va = tanks[0].velocity;
                let mut vb = tanks[1].velocity;
                apply_frictional_tank_impulse(
                    &mut va,
                    &mut vb,
                    nx,
                    ny,
                    comp_a,
                    comp_b,
                    TANK_TANK_RESTITUTION,
                    TANK_CONTACT_FRICTION,
                );
                tanks[0].velocity = va;
                tanks[1].velocity = vb;

                if tanks[0].angular_velocity * r_cross_na > 0.0 && share_a > 0.0 {
                    tanks[0].angular_velocity *= 1.0 - share_a;
                }
                if tanks[1].angular_velocity * r_cross_nb < 0.0 && share_b > 0.0 {
                    tanks[1].angular_velocity *= 1.0 - share_b;
                }
            }
        }
    }
    (collided, max_norm_spd, fault_a, fault_b)
}

fn sat_part_collision(
    poly_a: &[(f64, f64)],
    poly_b: &[(f64, f64)],
) -> Option<(f64, f64, f64, f64, f64)> {
    let mut best_ax = 0.0;
    let mut best_ay = 0.0;
    let mut best_overlap = f64::INFINITY;
    let mut found = false;

    let mut cax = 0.0;
    let mut cay = 0.0;
    for &(x, y) in poly_a {
        cax += x;
        cay += y;
    }
    cax /= poly_a.len() as f64;
    cay /= poly_a.len() as f64;

    let mut cbx = 0.0;
    let mut cby = 0.0;
    for &(x, y) in poly_b {
        cbx += x;
        cby += y;
    }
    cbx /= poly_b.len() as f64;
    cby /= poly_b.len() as f64;

    let cdx = cbx - cax;
    let cdy = cby - cay;

    for pass in 0..2 {
        let src = if pass == 0 { poly_a } else { poly_b };
        for i in 0..src.len() {
            let p0 = src[i];
            let p1 = src[(i + 1) % src.len()];
            let ex = p1.0 - p0.0;
            let ey = p1.1 - p0.1;
            let elen = ex.hypot(ey).max(1e-12);
            let ax = ey / elen;
            let ay = -ex / elen;

            let mut min_a = f64::INFINITY;
            let mut max_a = f64::NEG_INFINITY;
            for &(x, y) in poly_a {
                let v = x * ax + y * ay;
                min_a = min_a.min(v);
                max_a = max_a.max(v);
            }
            let mut min_b = f64::INFINITY;
            let mut max_b = f64::NEG_INFINITY;
            for &(x, y) in poly_b {
                let v = x * ax + y * ay;
                min_b = min_b.min(v);
                max_b = max_b.max(v);
            }

            let overlap = max_a.min(max_b) - min_a.max(min_b);
            if overlap <= 0.0 {
                return None;
            }
            if overlap < best_overlap {
                let dir = if cdx * ax + cdy * ay >= 0.0 { 1.0 } else { -1.0 };
                best_ax = ax * dir;
                best_ay = ay * dir;
                best_overlap = overlap;
                found = true;
            }
        }
    }

    if found {
        Some((best_ax, best_ay, best_overlap, 0.5 * (cax + cbx), 0.5 * (cay + cby)))
    } else {
        None
    }
}

fn resolve_tank_ball_collisions(state: &mut GameState) {
    let tank_count = state.tanks.len();
    for idx in 0..tank_count {
        let dx = state.ball.position.x - state.tanks[idx].position.x;
        let dy = state.ball.position.y - state.tanks[idx].position.y;
        let max_reach = state.tanks[idx].radius + state.ball.radius + BOUNDS_REJECT_GUARD;
        if dx * dx + dy * dy > max_reach * max_reach {
            continue;
        }
        let Some((nx, ny, pen)) = tank_ball_collision(
            &state.tanks[idx],
            state.ball.position.x,
            state.ball.position.y,
            state.ball.radius,
        ) else {
            continue;
        };

        separate_tank_and_ball(state, idx, nx, ny, pen);
        let (inx, iny) = if let Some((cnx, cny, _)) = tank_ball_collision(
            &state.tanks[idx],
            state.ball.position.x,
            state.ball.position.y,
            state.ball.radius,
        ) {
            (cnx, cny)
        } else {
            (nx, ny)
        };

        let rx = state.ball.position.x - inx * state.ball.radius - state.tanks[idx].position.x;
        let ry = state.ball.position.y - iny * state.ball.radius - state.tanks[idx].position.y;
        let omega = state.tanks[idx].angular_velocity;
        let mut pt_vel = Vec2 {
            x: state.tanks[idx].velocity.x - omega * ry,
            y: state.tanks[idx].velocity.y + omega * rx,
        };
        let prev_pt = pt_vel;
        let inv_tank = 1.0 / state.tanks[idx].spec.mass_kg;
        let inv_ball = 1.0 / state.ball.mass;
        apply_impulse(
            &mut pt_vel,
            &mut state.ball.velocity,
            inx,
            iny,
            inv_tank,
            inv_ball,
            TANK_BALL_RESTITUTION,
        );
        state.tanks[idx].velocity.x += pt_vel.x - prev_pt.x;
        state.tanks[idx].velocity.y += pt_vel.y - prev_pt.y;
    }
}

fn separate_tank_and_ball(state: &mut GameState, idx: usize, nx: f64, ny: f64, overlap: f64) {
    let inv_tank = 1.0 / state.tanks[idx].spec.mass_kg;
    let inv_ball = 1.0 / state.ball.mass;
    let corr = (overlap - POSITION_SLOP).max(0.0) / (inv_tank + inv_ball);

    state.tanks[idx].position.x -= nx * corr * inv_tank;
    state.tanks[idx].position.y -= ny * corr * inv_tank;
    state.ball.position.x += nx * corr * inv_ball;
    state.ball.position.y += ny * corr * inv_ball;

    let cfg = state.config;
    enforce_tank_bounds(&mut state.tanks[idx], &cfg);
    enforce_ball_bounds(state, false);

    if let Some((hnx, hny, hpen)) = tank_ball_collision(
        &state.tanks[idx],
        state.ball.position.x,
        state.ball.position.y,
        state.ball.radius,
    ) {
        if hpen > POSITION_SLOP {
            state.ball.position.x += hnx * hpen;
            state.ball.position.y += hny * hpen;
            enforce_ball_bounds(state, false);
        }
    }

    if let Some((hnx, hny, hpen)) = tank_ball_collision(
        &state.tanks[idx],
        state.ball.position.x,
        state.ball.position.y,
        state.ball.radius,
    ) {
        if hpen > POSITION_SLOP {
            state.tanks[idx].position.x -= hnx * hpen;
            state.tanks[idx].position.y -= hny * hpen;
            enforce_tank_bounds(&mut state.tanks[idx], &cfg);
        }
    }
}

fn tank_ball_collision(tank: &Tank, bx: f64, by: f64, br: f64) -> Option<(f64, f64, f64)> {
    let mut verts = [(0.0, 0.0); TOTAL_VERTS];
    let mut bounds = [(0.0, 0.0, 0.0, 0.0); PART_COUNT];
    write_tank_geometry(tank, &mut verts, &mut bounds);

    let mut best: Option<(f64, f64, f64)> = None;
    for p in 0..PART_COUNT {
        let b = bounds[p];
        if bx - br > b.2 + BOUNDS_REJECT_GUARD
            || bx + br < b.0 - BOUNDS_REJECT_GUARD
            || by - br > b.3 + BOUNDS_REJECT_GUARD
            || by + br < b.1 - BOUNDS_REJECT_GUARD
        {
            continue;
        }
        if let Some((nx, ny, pen)) =
            circle_part_collision(&verts[PART_START[p]..PART_START[p] + PART_SIZE[p]], bx, by, br)
        {
            if best.map_or(true, |(_, _, bpen)| pen > bpen) {
                best = Some((nx, ny, pen));
            }
        }
    }
    best
}

fn circle_part_collision(poly: &[(f64, f64)], cx: f64, cy: f64, r: f64) -> Option<(f64, f64, f64)> {
    let mut closest_px = poly[0].0;
    let mut closest_py = poly[0].1;
    let mut closest_dist = f64::INFINITY;
    let mut closest_enx = 1.0;
    let mut closest_eny = 0.0;
    let mut closest_in_dist = f64::INFINITY;
    let mut closest_in_nx = 1.0;
    let mut closest_in_ny = 0.0;
    let mut inside = true;

    for i in 0..poly.len() {
        let (sx, sy) = poly[i];
        let (ex_pt, ey_pt) = poly[(i + 1) % poly.len()];
        let ex = ex_pt - sx;
        let ey = ey_pt - sy;
        let elen = ex.hypot(ey).max(1e-12);
        let out_x = ey / elen;
        let out_y = -ex / elen;
        let signed = (cx - sx) * out_x + (cy - sy) * out_y;
        if signed > 0.0 {
            inside = false;
        }
        let in_d = signed.abs();
        if in_d < closest_in_dist {
            closest_in_dist = in_d;
            closest_in_nx = out_x;
            closest_in_ny = out_y;
        }

        let len_sq = (ex * ex + ey * ey).max(1e-12);
        let t = clamp(((cx - sx) * ex + (cy - sy) * ey) / len_sq, 0.0, 1.0);
        let px = sx + ex * t;
        let py = sy + ey * t;
        let pd = (cx - px).hypot(cy - py);
        if pd < closest_dist {
            closest_dist = pd;
            closest_px = px;
            closest_py = py;
            closest_enx = out_x;
            closest_eny = out_y;
        }
    }

    if inside {
        return Some((closest_in_nx, closest_in_ny, r + closest_in_dist));
    }
    if closest_dist >= r {
        return None;
    }
    if closest_dist <= EPSILON {
        return Some((closest_enx, closest_eny, r));
    }
    Some((
        (cx - closest_px) / closest_dist,
        (cy - closest_py) / closest_dist,
        r - closest_dist,
    ))
}

fn apply_frictional_tank_impulse(
    va: &mut Vec2,
    vb: &mut Vec2,
    nx: f64,
    ny: f64,
    comp_a: f64,
    comp_b: f64,
    restitution: f64,
    friction_mu: f64,
) {
    let comp_sum = comp_a + comp_b;
    if comp_sum <= 0.0 {
        return;
    }
    let rvx = vb.x - va.x;
    let rvy = vb.y - va.y;
    let spd_norm = rvx * nx + rvy * ny;
    if spd_norm > 0.0 {
        return;
    }
    let jn = -(1.0 + restitution) * spd_norm / comp_sum;
    va.x -= jn * nx * comp_a;
    va.y -= jn * ny * comp_a;
    vb.x += jn * nx * comp_b;
    vb.y += jn * ny * comp_b;

    let tx = -ny;
    let ty = nx;
    let spd_tan = rvx * tx + rvy * ty;
    let max_jt = friction_mu * jn;
    let jt = clamp(-spd_tan / comp_sum, -max_jt, max_jt);
    va.x -= jt * tx * comp_a;
    va.y -= jt * ty * comp_a;
    vb.x += jt * tx * comp_b;
    vb.y += jt * ty * comp_b;
}

fn apply_impulse(
    va: &mut Vec2,
    vb: &mut Vec2,
    nx: f64,
    ny: f64,
    inv_a: f64,
    inv_b: f64,
    restitution: f64,
) {
    let rvx = vb.x - va.x;
    let rvy = vb.y - va.y;
    let spd_norm = rvx * nx + rvy * ny;
    if spd_norm > 0.0 {
        return;
    }
    let j = -(1.0 + restitution) * spd_norm / (inv_a + inv_b);
    va.x -= j * nx * inv_a;
    va.y -= j * ny * inv_a;
    vb.x += j * nx * inv_b;
    vb.y += j * ny * inv_b;
}

// ======================= GOAL-LANE TOPOLOGY & 64-DIM OBSERVATION =======================

#[derive(Clone, Copy, Debug)]
struct GoalLaneTopology {
    best_ray_clearance: f64,
    best_aim_y: f64,
    direct_lane_blocked: bool,
    block_threshold: f64,
    top_corner_clearance: f64,
    bottom_corner_clearance: f64,
    left_flank_room: f64,
    right_flank_room: f64,
    preferred_flank_world_y: f64,
    opp_in_goal_corridor: bool,
}

const GOAL_RAY_OFFSETS: [f64; 9] = [-0.94, -0.71, -0.47, -0.24, 0.0, 0.24, 0.47, 0.71, 0.94];

fn segment_point_clearance(a: Vec2, b: Vec2, p: Vec2) -> f64 {
    let abx = b.x - a.x;
    let aby = b.y - a.y;
    let len = abx.hypot(aby);
    if len <= 1e-6 {
        return (p.x - a.x).hypot(p.y - a.y);
    }
    let ux = abx / len;
    let uy = aby / len;
    let proj = (p.x - a.x) * ux + (p.y - a.y) * uy;
    if proj < -24.0 || proj > len + 20.0 {
        return 999.0;
    }
    let cp = clamp(proj, 0.0, len);
    (p.x - (a.x + ux * cp)).hypot(p.y - (a.y + uy * cp))
}

fn target_goal_for_team(cfg: &ArenaConfig, team: Team) -> (GoalSpec, f64) {
    match team {
        Team::Red => (cfg.right_goal, cfg.field_length),
        Team::Blue => (cfg.left_goal, 0.0),
    }
}

fn own_goal_for_team(cfg: &ArenaConfig, team: Team) -> (GoalSpec, f64) {
    match team {
        Team::Red => (cfg.left_goal, 0.0),
        Team::Blue => (cfg.right_goal, cfg.field_length),
    }
}

fn analyze_goal_lane_topology(state: &GameState, team: Team) -> GoalLaneTopology {
    let cfg = &state.config;
    let ball = &state.ball;
    let attack_sign = team.attack_sign();
    let (target_goal, tg_x) = target_goal_for_team(cfg, team);
    let safe_half = (target_goal.width * 0.5 - ball.radius - 6.0).max(18.0);

    let Some(opp) = state.tanks.iter().find(|c| c.team != team) else {
        let half_w = cfg.field_width * 0.5;
        return GoalLaneTopology {
            best_ray_clearance: 999.0,
            best_aim_y: target_goal.center_y,
            direct_lane_blocked: false,
            block_threshold: 64.0,
            top_corner_clearance: 999.0,
            bottom_corner_clearance: 999.0,
            left_flank_room: half_w,
            right_flank_room: half_w,
            preferred_flank_world_y: if ball.position.y <= half_w { 1.0 } else { -1.0 },
            opp_in_goal_corridor: false,
        };
    };

    let (os, oc) = opp.angle.sin_cos();
    let fork_off = 52.0 * opp.spec.geometry_scale;
    let opp_fork = Vec2 {
        x: opp.position.x + oc * fork_off,
        y: opp.position.y + os * fork_off,
    };
    let opp_spd = opp.velocity.x.hypot(opp.velocity.y);
    let ball_goal_d = (tg_x - ball.position.x).hypot(target_goal.center_y - ball.position.y);
    let pred_lead = if opp_spd >= 12.0 {
        clamp((ball_goal_d / 250.0) * 0.75, 0.0, 0.36)
    } else {
        0.0
    };
    let opp_pred = if pred_lead > 0.0 {
        Vec2 {
            x: clamp(
                opp.position.x + opp.velocity.x * pred_lead,
                36.0,
                cfg.field_length - 36.0,
            ),
            y: clamp(
                opp.position.y + opp.velocity.y * pred_lead,
                36.0,
                cfg.field_width - 36.0,
            ),
        }
    } else {
        opp.position
    };
    let opp_pred_fork = if pred_lead > 0.0 {
        Vec2 {
            x: opp_pred.x + oc * fork_off,
            y: opp_pred.y + os * fork_off,
        }
    } else {
        opp_fork
    };

    let opp_goalie_zone = (opp.chassis_length * 0.95 + 6.0).max(76.0);
    let opp_dist_gx = (tg_x - opp.position.x) * attack_sign;
    let opp_on_goal_line = opp_dist_gx < opp_goalie_zone;
    let outfield_margin = clamp(
        (cfg.field_width * 0.145).min(target_goal.width * 0.36)
            - opp.chassis_width * 0.5
            - ball.radius
            + 14.0,
        12.0,
        23.0,
    );
    let block_threshold =
        opp.chassis_width * 0.5 + ball.radius + if opp_on_goal_line { 4.0 } else { outfield_margin };

    let mut best_clearance = -1.0;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_aim_y = target_goal.center_y;
    let mut top_corner_clearance = 0.0;
    let mut bottom_corner_clearance = 0.0;

    for (idx, &frac) in GOAL_RAY_OFFSETS.iter().enumerate() {
        let aim_y = target_goal.center_y + frac * attack_sign * safe_half;
        let ray_end = Vec2 { x: tg_x, y: aim_y };
        let c_now = segment_point_clearance(ball.position, ray_end, opp.position)
            .min(segment_point_clearance(ball.position, ray_end, opp_fork));
        let clearance = if pred_lead > 0.0 {
            let c_pred = segment_point_clearance(ball.position, ray_end, opp_pred)
                .min(segment_point_clearance(ball.position, ray_end, opp_pred_fork));
            c_now.min(0.3 * c_now + 0.7 * c_pred)
        } else {
            c_now
        };
        if idx == 0 {
            if attack_sign > 0.0 {
                top_corner_clearance = clearance;
            } else {
                bottom_corner_clearance = clearance;
            }
        } else if idx + 1 == GOAL_RAY_OFFSETS.len() {
            if attack_sign > 0.0 {
                bottom_corner_clearance = clearance;
            } else {
                top_corner_clearance = clearance;
            }
        }
        let capped = clearance.min(130.0);
        let center_bonus = (1.0 - frac.abs()) * 12.0;
        let score = capped + if clearance >= block_threshold { center_bonus } else { 0.0 };
        if score > best_score {
            best_score = score;
            best_clearance = clearance;
            best_aim_y = aim_y;
        }
    }

    let ball_dist_gx = (tg_x - ball.position.x) * attack_sign;
    let opp_between_x = opp_dist_gx > -25.0 && opp_dist_gx < ball_dist_gx + 45.0;
    let opp_in_goal_corridor = opp_between_x
        && (opp.position.y - ball.position.y).abs()
            < (target_goal.width * 0.68).max(opp.chassis_width * 1.75);

    let wall_margin = (opp.chassis_width * 0.55 + 12.0).max(44.0);
    let eff_min_y = opp.position.y.min(opp_fork.y).min(opp_pred.y);
    let eff_max_y = opp.position.y.max(opp_fork.y).max(opp_pred.y);
    let top_room = (eff_min_y - wall_margin).max(0.0);
    let bot_room = (cfg.field_width - wall_margin - eff_max_y).max(0.0);

    let (left_flank_room, right_flank_room) = if attack_sign > 0.0 {
        (top_room, bot_room)
    } else {
        (bot_room, top_room)
    };

    let ball_bias_left = (cfg.field_width * 0.5 - ball.position.y) * attack_sign * 0.18;
    let prefer_attack_left = left_flank_room + ball_bias_left >= right_flank_room;
    let preferred_flank_world_y = if prefer_attack_left {
        -attack_sign
    } else {
        attack_sign
    };

    GoalLaneTopology {
        best_ray_clearance: best_clearance,
        best_aim_y,
        direct_lane_blocked: opp_between_x && best_clearance < block_threshold,
        block_threshold,
        top_corner_clearance,
        bottom_corner_clearance,
        left_flank_room,
        right_flank_room,
        preferred_flank_world_y,
        opp_in_goal_corridor,
    }
}

#[derive(Clone, Copy)]
struct ObsNoise {
    pos_mm: f64,
    angle_rad: f64,
    vel_mm_s: f64,
}

impl ObsNoise {
    const ZERO: Self = Self {
        pos_mm: 0.0,
        angle_rad: 0.0,
        vel_mm_s: 0.0,
    };
}

fn extract_observation(
    state: &GameState,
    team: Team,
    tank_idx: usize,
    history: &TankHistory,
    topology: &GoalLaneTopology,
    noise: ObsNoise,
    rng: &mut Rng,
) -> [f64; OBS_DIM] {
    let cfg = &state.config;
    let tank = &state.tanks[tank_idx];
    let attack_sign = team.attack_sign();
    let arena_diag = cfg.field_length.hypot(cfg.field_width).max(1.0);
    let close_scale = (tank.fork_reach + state.ball.radius).max(40.0);
    let pocket_offset = 51.6 * tank.spec.geometry_scale;

    let tx = if noise.pos_mm > 0.0 {
        clamp(tank.position.x + rng.normal() * noise.pos_mm, 0.0, cfg.field_length)
    } else {
        tank.position.x
    };
    let ty = if noise.pos_mm > 0.0 {
        clamp(tank.position.y + rng.normal() * noise.pos_mm, 0.0, cfg.field_width)
    } else {
        tank.position.y
    };
    let tangle = if noise.angle_rad > 0.0 {
        normalize_angle(tank.angle + rng.normal() * noise.angle_rad)
    } else {
        tank.angle
    };

    let bx = if noise.pos_mm > 0.0 {
        clamp(state.ball.position.x + rng.normal() * noise.pos_mm, 0.0, cfg.field_length)
    } else {
        state.ball.position.x
    };
    let by = if noise.pos_mm > 0.0 {
        clamp(state.ball.position.y + rng.normal() * noise.pos_mm, 0.0, cfg.field_width)
    } else {
        state.ball.position.y
    };
    let bvx = if noise.vel_mm_s > 0.0 {
        state.ball.velocity.x + rng.normal() * noise.vel_mm_s
    } else {
        state.ball.velocity.x
    };
    let bvy = if noise.vel_mm_s > 0.0 {
        state.ball.velocity.y + rng.normal() * noise.vel_mm_s
    } else {
        state.ball.velocity.y
    };

    let (target_goal, tg_x) = target_goal_for_team(cfg, team);
    let (own_goal, og_x) = own_goal_for_team(cfg, team);

    let (sin_a, cos_a) = tangle.sin_cos();
    let to_body = |wx: f64, wy: f64| -> Vec2 {
        let dx = wx - tx;
        let dy = wy - ty;
        Vec2 {
            x: dx * cos_a + dy * sin_a,
            y: -dx * sin_a + dy * cos_a,
        }
    };
    let vec_to_body = |vx: f64, vy: f64| -> Vec2 {
        Vec2 {
            x: vx * cos_a + vy * sin_a,
            y: -vx * sin_a + vy * cos_a,
        }
    };

    let f0 = clamp(cfg.field_length / 1500.0, 0.0, 2.0) - 0.65;
    let f1 = clamp(cfg.field_width / 1000.0, 0.0, 2.0) - 0.75;
    let f2 = clamp(target_goal.width / cfg.field_width, 0.0, 1.0);
    let f3 = clamp(
        ((target_goal.center_y - cfg.field_width * 0.5) / (cfg.field_width * 0.5)) * attack_sign,
        -1.0,
        1.0,
    );
    let f4 = clamp((state.ball.radius + tank.fork_reach) / 120.0, 0.0, 2.0) - 0.78;
    let f5 = clamp(tank.chassis_width / 100.0, 0.0, 2.0) - 0.83;

    let norm_x = ((tx - cfg.field_length * 0.5) / (cfg.field_length * 0.5)) * attack_sign;
    let norm_y = ((ty - cfg.field_width * 0.5) / (cfg.field_width * 0.5)) * attack_sign;
    let attack_angle = match team {
        Team::Red => tangle,
        Team::Blue => normalize_angle(std::f64::consts::PI - tangle),
    };
    let attack_cos = attack_angle.cos();
    let attack_sin = match team {
        Team::Red => tangle.sin(),
        Team::Blue => -tangle.sin(),
    };

    let body_vel = vec_to_body(tank.velocity.x, tank.velocity.y);
    let v_fwd = clamp(body_vel.x / 200.0, -1.5, 1.5);
    let v_lat = clamp(body_vel.y / 200.0, -1.5, 1.5);
    let omega_norm = clamp(tank.angular_velocity / 3.0, -1.5, 1.5);

    let dist_attack_wall = match team {
        Team::Red => (cfg.field_length - tx) / cfg.field_length,
        Team::Blue => tx / cfg.field_length,
    };
    let dist_own_wall = 1.0 - dist_attack_wall;
    let dist_top_wall = ty / cfg.field_width;
    let dist_bot_wall = (cfg.field_width - ty) / cfg.field_width;
    let dist_left_side = match team {
        Team::Red => dist_top_wall,
        Team::Blue => dist_bot_wall,
    };

    let ball_body = to_body(bx, by);
    let d_me_ball = ball_body.x.hypot(ball_body.y);
    let ball_macro_f = clamp(ball_body.x / arena_diag, -1.0, 1.0);
    let ball_macro_l = clamp(ball_body.y / arena_diag, -1.0, 1.0);
    let ball_close_f = clamp(ball_body.x / close_scale, -1.0, 1.0);
    let ball_close_l = clamp(ball_body.y / close_scale, -1.0, 1.0);

    let pocket_dx = ball_body.x - pocket_offset;
    let pocket_dy = ball_body.y;
    let pocket_dist = pocket_dx.hypot(pocket_dy).max(1e-6);
    let pocket_f = clamp(pocket_dx / (state.ball.radius * 3.0), -1.0, 1.0);
    let pocket_l = clamp(pocket_dy / (tank.chassis_width * 0.5), -1.0, 1.0);
    let pocket_b_cos = pocket_dx / pocket_dist;
    let pocket_b_sin = pocket_dy / pocket_dist;

    let ball_vel_body = vec_to_body(bvx, bvy);
    let ball_vel_f = clamp(ball_vel_body.x / 320.0, -1.0, 1.0);
    let ball_vel_l = clamp(ball_vel_body.y / 320.0, -1.0, 1.0);

    let tg_left = to_body(tg_x, target_goal.center_y - attack_sign * (target_goal.width * 0.5));
    let tg_right = to_body(tg_x, target_goal.center_y + attack_sign * (target_goal.width * 0.5));
    let tg_center = to_body(tg_x, target_goal.center_y);
    let og_center = to_body(og_x, own_goal.center_y);

    let (tgc_cos, tgc_sin, tgc_dist) = bearing_and_dist(tg_center, arena_diag);
    let (tgl_cos, tgl_sin) = bearing(tg_left);
    let (tgr_cos, tgr_sin) = bearing(tg_right);
    let (ogc_cos, ogc_sin, _) = bearing_and_dist(og_center, arena_diag);
    let b2g_dist = ((tg_x - bx).hypot(target_goal.center_y - by) / arena_diag).clamp(0.0, 1.0);

    let mut has_opp = 0.0;
    let mut opp_macro_f = 1.0;
    let mut opp_macro_l = 0.0;
    let mut opp_b_cos = -1.0;
    let mut opp_b_sin = 0.0;
    let mut opp_clear = 1.0;
    let mut d_opp_ball = arena_diag;

    if let Some(opp) = state.tanks.iter().find(|cand| cand.team != team) {
        has_opp = 1.0;
        let ox = if noise.pos_mm > 0.0 {
            opp.position.x + rng.normal() * noise.pos_mm
        } else {
            opp.position.x
        };
        let oy = if noise.pos_mm > 0.0 {
            opp.position.y + rng.normal() * noise.pos_mm
        } else {
            opp.position.y
        };
        let opp_body = to_body(ox, oy);
        opp_macro_f = clamp(opp_body.x / arena_diag, -1.0, 1.0);
        opp_macro_l = clamp(opp_body.y / arena_diag, -1.0, 1.0);
        let (oc, os) = bearing(opp_body);
        opp_b_cos = oc;
        opp_b_sin = os;
        let cdist = opp_body.x.hypot(opp_body.y);
        opp_clear = clamp((cdist - tank.radius - opp.radius) / 160.0, -1.0, 1.0);
        d_opp_ball = (bx - ox).hypot(by - oy);
    }

    let mut step_fwd_delta = 0.0;
    let mut step_ang_delta = 0.0;
    if let (Some(ppos), Some(pang)) = (history.prev_pos, history.prev_angle) {
        let mv = vec_to_body(tx - ppos.x, ty - ppos.y);
        step_fwd_delta = clamp(mv.x / 25.0, -1.0, 1.0);
        step_ang_delta = clamp(normalize_angle(tangle - pang) / 0.35, -1.0, 1.0);
    }

    let open_aim_y = topology.best_aim_y;
    let os_dx = tg_x - bx;
    let os_dy = open_aim_y - by;
    let os_len = os_dx.hypot(os_dy).max(1.0);
    let shot_ux = os_dx / os_len;
    let shot_uy = os_dy / os_len;
    let rel_shot_ang = normalize_angle(shot_uy.atan2(shot_ux) - tangle);
    let shot_align_cos = rel_shot_ang.cos();
    let shot_align_sin = rel_shot_ang.sin();

    let pocket_wx = tx + cos_a * pocket_offset;
    let pocket_wy = ty + sin_a * pocket_offset;
    let p2b_x = bx - pocket_wx;
    let p2b_y = by - pocket_wy;
    let behind_ball_score = clamp((p2b_x * shot_ux + p2b_y * shot_uy) / 140.0, -1.0, 1.0);
    let lateral_shot_err = clamp((-p2b_x * shot_uy + p2b_y * shot_ux) / 80.0, -1.0, 1.0);
    let open_aim_offset = clamp(
        ((open_aim_y - target_goal.center_y) / (target_goal.width * 0.5).max(20.0)) * attack_sign,
        -1.0,
        1.0,
    );

    let in_pocket_x = pocket_dx >= -6.0 && pocket_dx <= state.ball.radius + 22.0;
    let in_pocket_y = pocket_dy.abs() <= 36.0 * tank.spec.geometry_scale;
    let ball_in_pocket = if in_pocket_x && in_pocket_y {
        clamp(1.0 - (pocket_dx - state.ball.radius).hypot(pocket_dy) / 48.0, 0.0, 1.0)
    } else {
        0.0
    };

    let min_ball_wall = bx
        .min(cfg.field_length - bx)
        .min(by)
        .min(cfg.field_width - by);
    let ball_wall_prox = 1.0 - clamp((min_ball_wall - state.ball.radius) / 75.0, 0.0, 1.0);
    let turn_streak_norm = clamp((history.turn_streak as f64) / 6.0, -1.0, 1.0);

    let ball_spd = bvx.hypot(bvy);
    let rolling_friction_norm = clamp(history.rolling_friction_est / 150.0 - 0.8, -1.0, 1.5);
    let est_stop_dist = estimate_ball_stop_distance(
        ball_spd,
        history.rolling_friction_est,
        ball_damping_for_friction(history.rolling_friction_est),
    );
    let ball_stop_dist_norm = clamp(est_stop_dist / arena_diag, 0.0, 1.0);

    // Macro Tactical Vision features (58..63) matching src/ai/observation.ts
    let best_ray_clear_norm = clamp((topology.best_ray_clearance - 72.0) / 90.0, -1.0, 1.0);
    let best_unblocked_aim_norm = open_aim_offset;
    let left_vs_right_flank_norm = clamp(
        (topology.left_flank_room - topology.right_flank_room) / (cfg.field_width * 0.45),
        -1.0,
        1.0,
    );
    let possession_adv_norm = if has_opp > 0.5 {
        clamp((d_opp_ball - d_me_ball) / 280.0, -1.0, 1.0)
    } else {
        1.0
    };
    let clinch_stall_norm = clamp(history.clinch_seconds / 0.8, 0.0, 1.5);
    let opp_blocking_corridor = if topology.direct_lane_blocked {
        1.0
    } else if topology.opp_in_goal_corridor {
        0.5
    } else {
        0.0
    };

    [
        f0,
        f1,
        f2,
        f3,
        f4,
        f5,
        clamp(norm_x, -1.0, 1.0),
        clamp(norm_y, -1.0, 1.0),
        attack_cos,
        attack_sin,
        v_fwd,
        v_lat,
        omega_norm,
        clamp(dist_attack_wall, 0.0, 1.0),
        clamp(dist_own_wall, 0.0, 1.0),
        clamp(dist_left_side * 2.0 - 1.0, -1.0, 1.0),
        ball_macro_f,
        ball_macro_l,
        ball_close_f,
        ball_close_l,
        pocket_f,
        pocket_l,
        pocket_b_cos,
        pocket_b_sin,
        ball_vel_f,
        ball_vel_l,
        tgc_cos,
        tgc_sin,
        tgc_dist,
        tgl_cos,
        tgl_sin,
        tgr_cos,
        tgr_sin,
        ogc_cos,
        ogc_sin,
        b2g_dist,
        has_opp,
        opp_macro_f,
        opp_macro_l,
        opp_b_cos,
        opp_b_sin,
        opp_clear,
        history.prev_cmd.left as f64,
        history.prev_cmd.right as f64,
        history.prev2_cmd.left as f64,
        history.prev2_cmd.right as f64,
        step_fwd_delta,
        step_ang_delta,
        shot_align_cos,
        shot_align_sin,
        behind_ball_score,
        lateral_shot_err,
        open_aim_offset,
        ball_in_pocket,
        ball_wall_prox,
        turn_streak_norm,
        rolling_friction_norm,
        ball_stop_dist_norm,
        best_ray_clear_norm,
        best_unblocked_aim_norm,
        left_vs_right_flank_norm,
        possession_adv_norm,
        clinch_stall_norm,
        opp_blocking_corridor,
    ]
}

fn bearing(v: Vec2) -> (f64, f64) {
    let d = v.x.hypot(v.y).max(1e-6);
    (v.x / d, v.y / d)
}

fn bearing_and_dist(v: Vec2, scale: f64) -> (f64, f64, f64) {
    let d = v.x.hypot(v.y);
    if d <= 1e-6 {
        (1.0, 0.0, 0.0)
    } else {
        (v.x / d, v.y / d, clamp(d / scale, 0.0, 1.0))
    }
}

// ======================= TIER-1/2/3 HIERARCHICAL GEODESIC SUBGOAL + SE(2) MPC =======================

#[derive(Clone, Copy)]
struct Se2Pose {
    x: f64,
    y: f64,
    angle: f64,
    is_corner_or_pry: bool,
}

#[derive(Clone, Copy)]
struct TacticalSubgoalSpec {
    ball_target: Vec2,
    goal_mouth_half_width: f64,
    tank_pose: Se2Pose,
    is_defensive_shadow: bool,
    is_clinch_disengage_stage: bool,
    avoid_opp_fork_trap: bool,
}

/// Applies the exact topological priors/masks used by `selectCommittedTactic` in `src/ai/mpcPlanner.ts`,
/// so the neural policy learns true residual logits with zero train/runtime mismatch.
fn apply_tactical_priors(
    state: &GameState,
    team: Team,
    tank_idx: usize,
    topology: &GoalLaneTopology,
    raw_logits: &[f64; TACTIC_DIM],
    history: &TankHistory,
    memory: &MpcMemory,
) -> [f64; TACTIC_DIM] {
    let cfg = &state.config;
    let ball = &state.ball;
    let tank = &state.tanks[tank_idx];
    let attack_sign = team.attack_sign();
    let (own_goal, og_x) = own_goal_for_team(cfg, team);
    let opp = state.tanks.iter().find(|c| c.team != team);

    let mut logits = *raw_logits;
    let hard_mask = -1.0e9_f64;
    let d_me = (ball.position.x - tank.position.x).hypot(ball.position.y - tank.position.y);
    let d_opp = opp
        .map(|o| (ball.position.x - o.position.x).hypot(ball.position.y - o.position.y))
        .unwrap_or(9999.0);

    let incoming_vx = -ball.velocity.x * attack_sign;
    let ball_spd = ball.velocity.x.hypot(ball.velocity.y);
    let dist_own_x = (ball.position.x - og_x) * attack_sign;
    let tank_dist_own_x = (tank.position.x - og_x) * attack_sign;
    let on_goal_side = tank_dist_own_x <= dist_own_x + 12.0;
    let breakaway_own_x = (cfg.field_length * 0.22).min(180.0);
    let winning_slow_loose =
        on_goal_side && d_me + 18.0 < d_opp && incoming_vx < 55.0 && ball_spd < 75.0;
    let contested_midfield_race =
        d_me <= d_opp + 38.0 && incoming_vx < 65.0 && dist_own_x > cfg.field_length * 0.34;
    if incoming_vx > 90.0
        && dist_own_x < cfg.field_length * 0.54
        && (ball.position.y - own_goal.center_y).abs() < own_goal.width * 1.15
    {
        logits[TACTIC_GOALSIDE_INTERCEPT] += 2.6;
    } else if winning_slow_loose
        || (d_me + 70.0 < d_opp && incoming_vx < 65.0 && dist_own_x > breakaway_own_x)
        || contested_midfield_race
    {
        logits[TACTIC_GOALSIDE_INTERCEPT] = hard_mask;
    }

    let opp_can_clinch = opp.map_or(false, |o| d_opp < o.fork_reach + ball.radius + 36.0);
    if history.clinch_seconds >= 0.4 && opp_can_clinch {
        let prefer_left = topology.left_flank_room >= topology.right_flank_room;
        logits[if prefer_left { TACTIC_PRY_LEFT } else { TACTIC_PRY_RIGHT }] += 3.2;
        logits[if prefer_left { TACTIC_PRY_RIGHT } else { TACTIC_PRY_LEFT }] += 2.2;
        logits[TACTIC_DIRECT_STRIKE] -= 2.5;
    } else if !opp_can_clinch || history.clinch_seconds < 0.22 {
        logits[TACTIC_PRY_LEFT] = hard_mask;
        logits[TACTIC_PRY_RIGHT] = hard_mask;
    }

    if topology.direct_lane_blocked && opp.is_some() {
        logits[TACTIC_DIRECT_STRIKE] -= 2.2;
        if topology.left_flank_room >= topology.right_flank_room - 15.0 {
            logits[TACTIC_FLANK_LEFT] += 1.6
                + if topology.left_flank_room > topology.right_flank_room + 25.0 {
                    0.5
                } else {
                    0.0
                };
        }
        if topology.right_flank_room >= topology.left_flank_room - 15.0 {
            logits[TACTIC_FLANK_RIGHT] += 1.6
                + if topology.right_flank_room > topology.left_flank_room + 25.0 {
                    0.5
                } else {
                    0.0
                };
        }
    } else if !topology.opp_in_goal_corridor || opp.is_none() {
        logits[TACTIC_FLANK_LEFT] = hard_mask;
        logits[TACTIC_FLANK_RIGHT] = hard_mask;
        if d_me <= d_opp + 85.0 {
            logits[TACTIC_DIRECT_STRIKE] += 1.6;
        }
    } else if history.clinch_seconds < 0.25 && d_me <= d_opp + 85.0 {
        logits[TACTIC_DIRECT_STRIKE] += 1.4;
    }

    let prev = memory.active_tactic;
    if logits[prev] > hard_mask * 0.1 {
        let valid = if prev == TACTIC_DIRECT_STRIKE {
            !topology.direct_lane_blocked
        } else if prev == TACTIC_FLANK_LEFT || prev == TACTIC_FLANK_RIGHT {
            topology.direct_lane_blocked || topology.opp_in_goal_corridor
        } else {
            true
        };
        if valid {
            logits[prev] += if memory.tactic_hold_ticks > 0 { 1.35 } else { 0.48 };
        }
    }

    logits
}

fn record_tactic_commitment(chosen_tactic: usize, memory: &mut MpcMemory) {
    if chosen_tactic == memory.active_tactic {
        memory.tactic_hold_ticks = (memory.tactic_hold_ticks - 1).max(0);
    } else {
        memory.active_tactic = chosen_tactic;
        memory.tactic_hold_ticks =
            if chosen_tactic == TACTIC_PRY_LEFT || chosen_tactic == TACTIC_PRY_RIGHT {
                9
            } else {
                14
            };
    }
}

fn compute_feasible_se2_pose_for_ball_target(
    state: &GameState,
    team: Team,
    tank_idx: usize,
    ball_target: Vec2,
    safe_wx: f64,
    safe_wy: f64,
    hug_wall: f64,
) -> Se2Pose {
    let cfg = &state.config;
    let tank = &state.tanks[tank_idx];
    let l = cfg.field_length;
    let w = cfg.field_width;
    let bx = state.ball.position.x;
    let by = state.ball.position.y;
    let attack_sign = team.attack_sign();
    let scale = tank.spec.geometry_scale;
    let (target_goal, tg_x) = target_goal_for_team(cfg, team);
    let (own_goal, og_x) = own_goal_for_team(cfg, team);

    let corner_zone = tank.fork_reach * 0.95 + 6.0;
    let side_zone = tank.chassis_width * 0.5 + state.ball.radius * 0.65;
    let near_lr = bx < corner_zone || bx > l - corner_zone;
    let near_tb = by < side_zone || by > w - side_zone;
    let is_att = (bx - tg_x).abs() < (bx - og_x).abs();
    let nearest_goal = if is_att { target_goal } else { own_goal };
    let in_mouth_y = (by - nearest_goal.center_y).abs() < nearest_goal.width * 0.46;

    if near_lr && (by < corner_zone || by > w - corner_zone) && !in_mouth_y {
        let hug = (tank.chassis_width * 0.54).max(45.0).min(l.min(w) * 0.28);
        let clamp_cx = (84.0 * scale).min(l * 0.28);
        let clamp_cy = (86.0 * scale).min(w * 0.28);
        if is_att {
            return Se2Pose {
                x: clamp(bx - attack_sign * (76.0 * scale), clamp_cx, l - clamp_cx),
                y: if by < w * 0.5 { hug } else { w - hug },
                angle: if attack_sign > 0.0 { 0.0 } else { std::f64::consts::PI },
                is_corner_or_pry: true,
            };
        }
        let to_cy = if by < w * 0.5 { -1.0 } else { 1.0 };
        return Se2Pose {
            x: clamp(bx + attack_sign * (26.0 * scale), hug, l - hug),
            y: clamp(by - to_cy * (78.0 * scale), clamp_cy, w - clamp_cy),
            angle: if to_cy < 0.0 {
                -std::f64::consts::FRAC_PI_2
            } else {
                std::f64::consts::FRAC_PI_2
            },
            is_corner_or_pry: true,
        };
    }

    let dist_own_x = (bx - og_x) * attack_sign;
    if dist_own_x < corner_zone + 2.0 {
        let outward_y: f64 = if by >= own_goal.center_y { 1.0 } else { -1.0 };
        let sweep_ang = if outward_y > 0.0 {
            std::f64::consts::FRAC_PI_2
        } else {
            -std::f64::consts::FRAC_PI_2
        };
        let on_safe_side = (by - tank.position.y) * outward_y > 18.0
            && (by - own_goal.center_y).abs() > own_goal.width * 0.46;
        if on_safe_side {
            return Se2Pose {
                x: clamp(bx, hug_wall, l - hug_wall),
                y: clamp(by, safe_wy, w - safe_wy),
                angle: (by - tank.position.y).atan2(bx - tank.position.x),
                is_corner_or_pry: true,
            };
        }
        let app_y = by - outward_y * (51.6 * scale + state.ball.radius + 10.0);
        if app_y >= safe_wy && app_y <= w - safe_wy {
            return Se2Pose {
                x: clamp(og_x + attack_sign * hug_wall, hug_wall, l - hug_wall),
                y: app_y,
                angle: sweep_ang,
                is_corner_or_pry: true,
            };
        }
        let to_cy = if by < w * 0.5 { -1.0 } else { 1.0 };
        let clamp_cy = (84.0 * scale).min(w * 0.28);
        return Se2Pose {
            x: clamp(og_x + attack_sign * hug_wall, hug_wall, l - hug_wall),
            y: clamp(by - to_cy * (76.0 * scale), clamp_cy, w - clamp_cy),
            angle: if to_cy < 0.0 {
                -std::f64::consts::FRAC_PI_2
            } else {
                std::f64::consts::FRAC_PI_2
            },
            is_corner_or_pry: true,
        };
    }

    if near_tb {
        let behind_x = bx - attack_sign * (51.6 * scale + state.ball.radius + 14.0);
        if behind_x >= safe_wx && behind_x <= l - safe_wx {
            let inward_y: f64 = if by < w * 0.5 { 1.0 } else { -1.0 };
            let side_hug = (tank.chassis_width * 0.57).max(48.0);
            return Se2Pose {
                x: behind_x,
                y: if by < w * 0.5 { side_hug } else { w - side_hug },
                angle: (inward_y * 0.14).atan2(attack_sign * 0.99),
                is_corner_or_pry: false,
            };
        }
    }

    let dist_tg_x = (tg_x - bx) * attack_sign;
    if dist_tg_x < state.ball.radius + 32.0
        && (by - target_goal.center_y).abs() > target_goal.width * 0.45
    {
        let inward_gy: f64 = if by > target_goal.center_y { -1.0 } else { 1.0 };
        let behind_y = by - inward_gy * (51.6 * scale + state.ball.radius + 10.0);
        if behind_y >= safe_wy && behind_y <= w - safe_wy {
            let pull_depth_x = (tg_x - ball_target.x) * attack_sign;
            let sweep_ang = if pull_depth_x > 120.0 {
                (ball_target.y - by).atan2(ball_target.x - bx)
            } else if inward_gy > 0.0 {
                std::f64::consts::FRAC_PI_2
            } else {
                -std::f64::consts::FRAC_PI_2
            };
            return Se2Pose {
                x: clamp(tg_x - attack_sign * hug_wall, hug_wall, l - hug_wall),
                y: behind_y,
                angle: sweep_ang,
                is_corner_or_pry: true,
            };
        }
        let hug = (tank.chassis_width * 0.54).max(45.0).min(l.min(w) * 0.28);
        let clamp_cx = (84.0 * scale).min(l * 0.28);
        return Se2Pose {
            x: clamp(bx - attack_sign * (76.0 * scale), clamp_cx, l - clamp_cx),
            y: clamp(by + inward_gy * (26.0 * scale), hug, w - hug),
            angle: if attack_sign > 0.0 { 0.0 } else { std::f64::consts::PI },
            is_corner_or_pry: true,
        };
    }

    let sdx = ball_target.x - bx;
    let sdy = ball_target.y - by;
    let slen = sdx.hypot(sdy).max(1.0);
    let setup = 51.6 * scale + state.ball.radius + 14.0;
    let setup_x = clamp(bx - (sdx / slen) * setup, safe_wx, l - safe_wx);
    let setup_y = clamp(by - (sdy / slen) * setup, safe_wy, w - safe_wy);

    let ahead_ball = (tank.position.x - bx) * attack_sign;
    if ahead_ball > -12.0 {
        let seg_x = setup_x - tank.position.x;
        let seg_y = setup_y - tank.position.y;
        let seg_len = seg_x.hypot(seg_y);
        if seg_len > 36.0 {
            let ux = seg_x / seg_len;
            let uy = seg_y / seg_len;
            let rbx = bx - tank.position.x;
            let rby = by - tank.position.y;
            let proj = rbx * ux + rby * uy;
            let perp = -rbx * uy + rby * ux;
            let avoid_r = tank.chassis_width * 0.54 + state.ball.radius + 16.0;
            if proj > -8.0 && proj < seg_len + 8.0 && perp.abs() < avoid_r {
                if (tank.position.y - by) * (setup_y - by) < -180.0 {
                    let back_x = clamp(bx - attack_sign * (avoid_r + 10.0), safe_wx, l - safe_wx);
                    let back_y = clamp(0.5 * (by + setup_y), safe_wy, w - safe_wy);
                    return Se2Pose {
                        x: back_x,
                        y: back_y,
                        angle: (setup_y - back_y).atan2(setup_x - back_x),
                        is_corner_or_pry: false,
                    };
                }
                let top_room = by - safe_wy;
                let bot_room = w - safe_wy - by;
                let mut detour_sign = if (setup_y - by).abs() > 22.0 {
                    if setup_y >= by { 1.0 } else { -1.0 }
                } else if tank.position.y <= by {
                    -1.0
                } else {
                    1.0
                };
                if detour_sign < 0.0 && top_room < avoid_r - 8.0 && bot_room > top_room + 18.0 {
                    detour_sign = 1.0;
                } else if detour_sign > 0.0 && bot_room < avoid_r - 8.0 && top_room > bot_room + 18.0
                {
                    detour_sign = -1.0;
                }
                let wp_x = clamp(bx - attack_sign * 26.0, safe_wx, l - safe_wx);
                let wp_y = clamp(by + detour_sign * (avoid_r + 8.0), safe_wy, w - safe_wy);
                return Se2Pose {
                    x: wp_x,
                    y: wp_y,
                    angle: (setup_y - wp_y).atan2(setup_x - wp_x),
                    is_corner_or_pry: false,
                };
            }
        }
    }

    Se2Pose {
        x: setup_x,
        y: setup_y,
        angle: sdy.atan2(sdx),
        is_corner_or_pry: false,
    }
}

fn build_tactical_subgoal(
    state: &GameState,
    team: Team,
    tank_idx: usize,
    tactic: usize,
    topology: &GoalLaneTopology,
) -> TacticalSubgoalSpec {
    let cfg = &state.config;
    let ball = &state.ball;
    let tank = &state.tanks[tank_idx];
    let l = cfg.field_length;
    let w = cfg.field_width;
    let bx = ball.position.x;
    let by = ball.position.y;
    let attack_sign = team.attack_sign();
    let scale = tank.spec.geometry_scale;
    let (target_goal, tg_x) = target_goal_for_team(cfg, team);
    let (own_goal, og_x) = own_goal_for_team(cfg, team);
    let opp = state.tanks.iter().find(|c| c.team != team);

    let safe_wy = (tank.chassis_width * 0.55 + 9.0).max(52.0).min(w * 0.32);
    let safe_wx = (tank.chassis_width * 0.55 + 10.0).max(54.0).min(l * 0.32);
    let hug_wall = (tank.chassis_width * 0.55).max(46.0).min(l.min(w) * 0.28);

    let dist_own_x = (bx - og_x) * attack_sign;
    if dist_own_x < tank.fork_reach + 9.0 {
        let outward_y = if by >= own_goal.center_y { 1.0 } else { -1.0 };
        let clear_mx = (safe_wx + 16.0).min(80.0);
        let clear_target = Vec2 {
            x: clamp(og_x + attack_sign * (l * 0.25).min(220.0), clear_mx, l - clear_mx),
            y: clamp(by + outward_y * (w * 0.20).min(115.0), safe_wy, w - safe_wy),
        };
        let tank_pose = compute_feasible_se2_pose_for_ball_target(
            state,
            team,
            tank_idx,
            clear_target,
            safe_wx,
            safe_wy,
            hug_wall,
        );
        return TacticalSubgoalSpec {
            ball_target: clear_target,
            goal_mouth_half_width: 0.0,
            tank_pose,
            is_defensive_shadow: false,
            is_clinch_disengage_stage: false,
            avoid_opp_fork_trap: false,
        };
    }

    let incoming_vx = -ball.velocity.x * attack_sign;
    let max_goal_half = (own_goal.width * 0.44).max(16.0);
    let threat_goal_y = if incoming_vx > 35.0 && dist_own_x > 10.0 {
        clamp(
            by + ball.velocity.y * (dist_own_x / incoming_vx).min(1.2),
            own_goal.center_y - max_goal_half,
            own_goal.center_y + max_goal_half,
        )
    } else if let Some(o) = opp {
        let opp_to_bx = (bx - o.position.x) * -attack_sign;
        if opp_to_bx > 12.0 && dist_own_x > 10.0 {
            let slope_y = (by - o.position.y) / opp_to_bx;
            clamp(
                by + slope_y * dist_own_x,
                own_goal.center_y - max_goal_half,
                own_goal.center_y + max_goal_half,
            )
        } else {
            clamp(by, own_goal.center_y - max_goal_half, own_goal.center_y + max_goal_half)
        }
    } else {
        own_goal.center_y
    };

    let d_me_now = (bx - tank.position.x).hypot(by - tank.position.y);
    let d_opp_now = opp
        .map(|o| (bx - o.position.x).hypot(by - o.position.y))
        .unwrap_or(9999.0);
    let tank_dist_own_x = (tank.position.x - og_x) * attack_sign;
    let ray_frac = clamp(tank_dist_own_x / dist_own_x.max(40.0), 0.0, 1.0);
    let ray_y_tank = threat_goal_y + (by - threat_goal_y) * ray_frac;
    let not_goal_side =
        tank_dist_own_x > dist_own_x - 18.0 || (tank.position.y - ray_y_tank).abs() > 58.0;

    let urgent_close_def = dist_own_x > hug_wall + 36.0
        && dist_own_x < (l * 0.33).min(280.0)
        && not_goal_side
        && (by - own_goal.center_y).abs() < own_goal.width * 0.78
        && (incoming_vx > 45.0 || (opp.is_some() && d_opp_now < 135.0 && d_opp_now < d_me_now + 42.0));

    if tactic == TACTIC_GOALSIDE_INTERCEPT || urgent_close_def {
        let pred_bx = clamp(bx + ball.velocity.x * 0.22, ball.radius, l - ball.radius);
        let pred_by = clamp(by + ball.velocity.y * 0.22, ball.radius, w - ball.radius);
        let dx_own = pred_bx - og_x;
        let dy_own = pred_by - threat_goal_y;
        let dist_own = dx_own.hypot(dy_own).max(1.0);
        let ball_spd = ball.velocity.x.hypot(ball.velocity.y);
        let opp_spd = opp.map(|o| o.velocity.x.hypot(o.velocity.y)).unwrap_or(0.0);
        let open_shadow = (l * 0.27).min(245.0);

        if urgent_close_def
            || (dist_own > open_shadow
                && d_me_now > tank.fork_reach + ball.radius + 58.0
                && (ball_spd > 42.0 || (opp_spd > 32.0 && d_opp_now + 35.0 < d_me_now)))
        {
            let min_g = hug_wall + 10.0;
            let max_g = (l * 0.28).min(255.0).max(min_g + 20.0);
            let guard_d = clamp(
                dist_own * if urgent_close_def { 0.42 } else { 0.46 },
                min_g,
                max_g,
            );
            let gx = clamp(og_x + (dx_own / dist_own) * guard_d, safe_wx, l - safe_wx);
            let gy = clamp(
                threat_goal_y + (dy_own / dist_own) * guard_d,
                safe_wy,
                w - safe_wy,
            );
            return TacticalSubgoalSpec {
                ball_target: Vec2 {
                    x: tg_x,
                    y: topology.best_aim_y,
                },
                goal_mouth_half_width: 0.0,
                tank_pose: Se2Pose {
                    x: gx,
                    y: gy,
                    angle: (pred_by - gy).atan2(pred_bx - gx),
                    is_corner_or_pry: false,
                },
                is_defensive_shadow: true,
                is_clinch_disengage_stage: false,
                avoid_opp_fork_trap: false,
            };
        }
    }

    if (tactic == TACTIC_PRY_LEFT || tactic == TACTIC_PRY_RIGHT) && opp.is_some() {
        let mut pry_wy = if tactic == TACTIC_PRY_LEFT {
            -attack_sign
        } else {
            attack_sign
        };
        let wall_pry_margin = (w * 0.19).min(115.0);
        if (pry_wy < 0.0 && by < wall_pry_margin) || (pry_wy > 0.0 && by > w - wall_pry_margin) {
            pry_wy = -pry_wy;
        }
        let pry_mx = (safe_wx + 12.0).min(70.0);
        let pry_my = (safe_wy + 6.0).min(62.0);
        let ball_target = Vec2 {
            x: clamp(bx - attack_sign * 28.0, pry_mx, l - pry_mx),
            y: clamp(by + pry_wy * 180.0, pry_my, w - pry_my),
        };
        let opp_pushing = opp
            .map(|o| (o.last_applied_cmd.left as i32) + (o.last_applied_cmd.right as i32) > 0)
            .unwrap_or(false);
        let lat_offset = (by - tank.position.y) * pry_wy;
        if lat_offset < 64.0 {
            let back_d = if opp_pushing { 66.0 } else { 112.0 };
            let side_d = if opp_pushing { 94.0 } else { 104.0 };
            let stage_x = clamp(bx - attack_sign * back_d, safe_wx, l - safe_wx);
            let stage_y = clamp(by - pry_wy * side_d, safe_wy, w - safe_wy);
            return TacticalSubgoalSpec {
                ball_target,
                goal_mouth_half_width: 0.0,
                tank_pose: Se2Pose {
                    x: stage_x,
                    y: stage_y,
                    angle: (by - stage_y).atan2(bx - stage_x),
                    is_corner_or_pry: true,
                },
                is_defensive_shadow: false,
                is_clinch_disengage_stage: true,
                avoid_opp_fork_trap: true,
            };
        }
        let setup_x = clamp(bx - attack_sign * 24.0, safe_wx, l - safe_wx);
        let setup_y = clamp(
            by - pry_wy * (51.6 * scale + ball.radius + 12.0),
            safe_wy,
            w - safe_wy,
        );
        return TacticalSubgoalSpec {
            ball_target,
            goal_mouth_half_width: 0.0,
            tank_pose: Se2Pose {
                x: setup_x,
                y: setup_y,
                angle: (ball_target.y - setup_y).atan2(ball_target.x - setup_x),
                is_corner_or_pry: true,
            },
            is_defensive_shadow: false,
            is_clinch_disengage_stage: false,
            avoid_opp_fork_trap: true,
        };
    }

    let opp_goalie_zone = opp
        .map(|o| (o.chassis_length * 0.95 + 6.0).max(76.0))
        .unwrap_or(88.0);
    let opp_dist_gx = opp
        .map(|o| (tg_x - o.position.x) * attack_sign)
        .unwrap_or(999.0);
    let opp_on_goal_line = opp_dist_gx < opp_goalie_zone;
    let opp_fork_y = opp
        .map(|o| o.position.y + o.angle.sin() * (52.0 * o.spec.geometry_scale))
        .unwrap_or(0.0);
    let opp_mid_y = opp
        .map(|o| 0.5 * (o.position.y + opp_fork_y))
        .unwrap_or(0.0);
    let req_bypass_y = opp
        .map(|o| {
            (o.chassis_width * 0.5 + tank.chassis_width * 0.46 + ball.radius * 0.65)
                .min(w * 0.145)
                .min(w * 0.5 - safe_wy - 10.0)
        })
        .unwrap_or(0.0);
    let ball_upstream = opp
        .map(|o| (bx - o.position.x) * -attack_sign > 8.0 && opp_dist_gx > 0.0)
        .unwrap_or(false);
    let corridor_needs_bypass = opp.is_some()
        && (topology.direct_lane_blocked
            || (!opp_on_goal_line
                && topology.opp_in_goal_corridor
                && ball_upstream
                && (by - opp_mid_y).abs() < req_bypass_y));

    let mut use_flank = tactic == TACTIC_FLANK_LEFT || tactic == TACTIC_FLANK_RIGHT;
    let mut flank_wy = if tactic == TACTIC_FLANK_LEFT {
        -attack_sign
    } else if tactic == TACTIC_FLANK_RIGHT {
        attack_sign
    } else {
        topology.preferred_flank_world_y
    };

    if !use_flank && corridor_needs_bypass {
        use_flank = true;
        flank_wy = topology.preferred_flank_world_y;
    }

    if use_flank && opp.is_some() {
        let o = opp.unwrap();
        let control_dist = tank.fork_reach + ball.radius + 54.0;
        let opp_spd = o.velocity.x.hypot(o.velocity.y);
        let opp_is_parked =
            o.last_applied_cmd.left == 0 && o.last_applied_cmd.right == 0 && opp_spd < 12.0;
        let opp_v_ball = ((bx - o.position.x) * o.velocity.x + (by - o.position.y) * o.velocity.y)
            / d_opp_now.max(1.0);
        let even_open_race = !opp_is_parked
            && d_opp_now > control_dist + 15.0
            && (d_me_now - d_opp_now).abs() < 75.0;
        if d_me_now > control_dist
            && d_opp_now < d_me_now + 85.0
            && (opp_v_ball > 40.0 || even_open_race)
        {
            use_flank = false;
        }
    }

    let mut avoid_opp_fork_trap = false;
    let mut goal_mouth_half_width = 0.0;
    if use_flank && opp.is_some() {
        let o = opp.unwrap();
        let opp_shifted_box = opp_dist_gx < (l * 0.20).min(175.0)
            && (opp_mid_y - target_goal.center_y).abs() > target_goal.width * 0.22;
        let min_wing_room = (safe_wy + o.chassis_width * 0.5 + 24.0).min(135.0);
        if !opp_shifted_box && (by - opp_mid_y).abs() > 18.0 {
            let b_side = if by < opp_mid_y { -1.0 } else { 1.0 };
            let has_room = if b_side < 0.0 {
                opp_mid_y > min_wing_room
            } else {
                w - opp_mid_y > min_wing_room
            };
            if has_room {
                flank_wy = b_side;
            }
        }
    }

    let needs_flank_gate = use_flank && corridor_needs_bypass;

    let ball_target = if needs_flank_gate && opp.is_some() {
        let o = opp.unwrap();
        avoid_opp_fork_trap = true;
        if opp_on_goal_line {
            let sweet_dx = clamp(
                (opp_dist_gx + 92.0).max(target_goal.width * 0.8),
                138.0,
                (l * 0.30).min(225.0),
            );
            let sweet_oy = (target_goal.width * 0.56).min(w * 0.5 - safe_wy - 6.0);
            let mut sweet_y = target_goal.center_y + flank_wy * sweet_oy;
            if sweet_y < safe_wy + 4.0 || sweet_y > w - safe_wy - 4.0 {
                flank_wy = -flank_wy;
                sweet_y = clamp(
                    target_goal.center_y + flank_wy * sweet_oy,
                    safe_wy + 4.0,
                    w - safe_wy - 4.0,
                );
            }
            let sweet_x = clamp(tg_x - attack_sign * sweet_dx, safe_wx, l - safe_wx);
            Vec2 {
                x: sweet_x,
                y: sweet_y,
            }
        } else {
            let anchor_y = if flank_wy < 0.0 {
                o.position.y.min(opp_fork_y)
            } else {
                o.position.y.max(opp_fork_y)
            };
            let lat_span = o.chassis_width * 0.85 + ball.radius + 72.0;
            let min_fy = safe_wy + 4.0;
            let mut cand_y = anchor_y + flank_wy * lat_span;
            if cand_y < min_fy || cand_y > w - min_fy {
                let alt_sign = -flank_wy;
                let alt_anchor = if alt_sign < 0.0 {
                    o.position.y.min(opp_fork_y)
                } else {
                    o.position.y.max(opp_fork_y)
                };
                let alt_y = alt_anchor + alt_sign * lat_span;
                if alt_y >= min_fy && alt_y <= w - min_fy {
                    cand_y = alt_y;
                }
            }
            let flank_y = clamp(cand_y, min_fy, w - min_fy);
            let opp_front_x = o.position.x - attack_sign * (o.fork_reach * 0.55 + 24.0);
            let min_fwd_x = bx + attack_sign * 105.0;
            let raw_fx = if attack_sign > 0.0 {
                opp_front_x.max(min_fwd_x)
            } else {
                opp_front_x.min(min_fwd_x)
            };
            let flank_mx = (safe_wx + 10.0).min(72.0);
            let flank_x = clamp(raw_fx, flank_mx, l - flank_mx);
            Vec2 {
                x: flank_x,
                y: flank_y,
            }
        }
    } else {
        let dist_gx = (tg_x - bx) * attack_sign;
        let min_behind_y = safe_wy + 51.6 * scale + ball.radius + 10.0;
        if dist_gx < 85.0 && (by - target_goal.center_y).abs() > target_goal.width * 0.45 {
            if by < min_behind_y || by > w - min_behind_y {
                let stage_y = if by < w * 0.5 {
                    (min_behind_y + 14.0).min(w * 0.5)
                } else {
                    (w - min_behind_y - 14.0).max(w * 0.5)
                };
                Vec2 {
                    x: clamp(tg_x - attack_sign * 42.0, 32.0, l - 32.0),
                    y: stage_y,
                }
            } else {
                let near_guarded = opp
                    .map(|o| opp_dist_gx < 145.0 && (o.position.y - by).abs() < 215.0)
                    .unwrap_or(false);
                let pull_x = if near_guarded {
                    (opp_dist_gx + 88.0).max(168.0).min(220.0)
                } else {
                    65.0
                };
                avoid_opp_fork_trap = near_guarded;
                Vec2 {
                    x: clamp(tg_x - attack_sign * pull_x, safe_wx, l - safe_wx),
                    y: target_goal.center_y,
                }
            }
        } else {
            let safe_half = (target_goal.width * 0.5 - ball.radius - 12.0).max(20.0);
            let near_clear = if flank_wy < 0.0 {
                topology.top_corner_clearance
            } else {
                topology.bottom_corner_clearance
            };
            let near_open = !opp_on_goal_line
                && near_clear >= topology.block_threshold
                && topology.best_ray_clearance <= near_clear + 26.0;
            let aim_y = if use_flank && opp.is_some() && topology.opp_in_goal_corridor && near_open {
                clamp(
                    target_goal.center_y + flank_wy * (safe_half * 0.8).min(68.0),
                    target_goal.center_y - safe_half,
                    target_goal.center_y + safe_half,
                )
            } else {
                topology.best_aim_y
            };
            goal_mouth_half_width = if opp.is_some() && topology.opp_in_goal_corridor {
                (safe_half * 0.35).min(22.0)
            } else {
                (safe_half - (aim_y - target_goal.center_y).abs()).max(18.0)
            };
            avoid_opp_fork_trap = opp.is_some() && topology.opp_in_goal_corridor;
            Vec2 { x: tg_x, y: aim_y }
        }
    };

    let tank_pose = compute_feasible_se2_pose_for_ball_target(
        state,
        team,
        tank_idx,
        ball_target,
        safe_wx,
        safe_wy,
        hug_wall,
    );

    TacticalSubgoalSpec {
        ball_target,
        goal_mouth_half_width,
        tank_pose,
        is_defensive_shadow: false,
        is_clinch_disengage_stage: false,
        avoid_opp_fork_trap,
    }
}

fn is_shot_guaranteed_to_coast_in(
    state: &GameState,
    team: Team,
    rolling_friction_est: f64,
) -> bool {
    let (target_goal, tg_x) = target_goal_for_team(&state.config, team);
    let attack_sign = team.attack_sign();
    let vx_goal = state.ball.velocity.x * attack_sign;
    if vx_goal < 75.0 {
        return false;
    }
    let dist_x = (tg_x - state.ball.position.x) * attack_sign;
    let eff_c = rolling_friction_est.max(8.0);
    let roll_dist = estimate_ball_stop_distance(vx_goal, eff_c, ball_damping_for_friction(eff_c));
    if dist_x <= 0.0 || dist_x > (roll_dist * 0.72).min(220.0) {
        return false;
    }
    if let Some(o) = state.tanks.iter().find(|t| t.team != team) {
        let opp_d = (tg_x - o.position.x) * attack_sign;
        if opp_d < dist_x + 60.0 && (o.position.y - target_goal.center_y).abs() < target_goal.width * 0.75
        {
            return false;
        }
    }
    let proj_y = state.ball.position.y + state.ball.velocity.y * (dist_x / vx_goal);
    let safe_half = (target_goal.width * 0.36 - state.ball.radius * 0.5).max(0.0);
    (proj_y - target_goal.center_y).abs() <= safe_half
}

const MPC_PLANS: [[usize; MPC_HORIZON]; 24] = [
    [ACT_FORWARD; 9],
    [ACT_REVERSE; 9],
    [ACT_LEFT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_RIGHT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_LEFT, ACT_LEFT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_RIGHT, ACT_RIGHT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_FORWARD, ACT_LEFT, ACT_FORWARD, ACT_FORWARD, ACT_LEFT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_FORWARD, ACT_RIGHT, ACT_FORWARD, ACT_FORWARD, ACT_RIGHT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_REVERSE, ACT_REVERSE, ACT_REVERSE, ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_REVERSE, ACT_REVERSE, ACT_REVERSE, ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_REVERSE, ACT_REVERSE, ACT_REVERSE, ACT_REVERSE, ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_FORWARD],
    [ACT_REVERSE, ACT_REVERSE, ACT_REVERSE, ACT_REVERSE, ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_FORWARD],
    [ACT_FORWARD, ACT_FORWARD, ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_FORWARD, ACT_FORWARD, ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD],
    [ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_FORWARD, ACT_FORWARD],
    [ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_FORWARD, ACT_FORWARD],
    [ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_LEFT, ACT_LEFT, ACT_FORWARD, ACT_FORWARD],
    [ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_RIGHT, ACT_RIGHT, ACT_FORWARD, ACT_FORWARD],
    [ACT_LEFT, ACT_LEFT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_RIGHT, ACT_RIGHT, ACT_RIGHT, ACT_FORWARD],
    [ACT_RIGHT, ACT_RIGHT, ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_LEFT, ACT_LEFT, ACT_LEFT, ACT_FORWARD],
];

const POSE_PARKING_PLANS: [[usize; MPC_HORIZON]; 6] = [
    [ACT_STOP; 9],
    [ACT_LEFT, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP],
    [ACT_RIGHT, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP],
    [ACT_LEFT, ACT_LEFT, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP],
    [ACT_RIGHT, ACT_RIGHT, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP],
    [ACT_FORWARD, ACT_FORWARD, ACT_FORWARD, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP, ACT_STOP],
];

fn ball_in_opponent_fork_mouth(ball_pos: Vec2, ball_radius: f64, opp: &Tank) -> f64 {
    let scale = opp.spec.geometry_scale;
    let (sin_o, cos_o) = opp.angle.sin_cos();
    let dx = ball_pos.x - opp.position.x;
    let dy = ball_pos.y - opp.position.y;
    let local_x = dx * cos_o + dy * sin_o;
    let local_y = (-dx * sin_o + dy * cos_o).abs();
    let min_x = 38.0 * scale;
    let max_x = 76.0 * scale + ball_radius;
    let max_y = 42.0 * scale + ball_radius * 0.45;
    if local_x < min_x || local_x > max_x || local_y > max_y {
        return 0.0;
    }
    let pdx = (local_x - (51.6 * scale + ball_radius * 0.6)) / (28.0 * scale + ball_radius);
    let pdy = local_y / max_y;
    clamp(1.0 - pdx.hypot(pdy), 0.0, 1.0)
}

fn ball_distance_to_subgoal(ball_pos: Vec2, subgoal: &TacticalSubgoalSpec) -> f64 {
    let dx = subgoal.ball_target.x - ball_pos.x;
    let abs_dy = (subgoal.ball_target.y - ball_pos.y).abs();
    if subgoal.goal_mouth_half_width <= 0.0 {
        return dx.hypot(abs_dy);
    }
    let excess_y = (abs_dy - subgoal.goal_mouth_half_width).max(0.0);
    dx.hypot(excess_y) + 0.12 * abs_dy.min(subgoal.goal_mouth_half_width)
}

fn execute_tactical_mpc(
    state: &GameState,
    team: Team,
    tank_idx: usize,
    chosen_tactic: usize,
    topology: &GoalLaneTopology,
    rolling_friction_est: f64,
    memory: &mut MpcMemory,
) -> usize {
    if is_shot_guaranteed_to_coast_in(state, team, rolling_friction_est) {
        memory.prev_plan = Some([ACT_STOP; MPC_HORIZON]);
        memory.last_action = ACT_STOP;
        return ACT_STOP;
    }

    let subgoal = build_tactical_subgoal(state, team, tank_idx, chosen_tactic, topology);
    let eff_c = rolling_friction_est.max(10.0);
    let eff_k = ball_damping_for_friction(eff_c);

    let mut best_score = f64::NEG_INFINITY;
    let mut best_plan = MPC_PLANS[0];
    let allow_park = subgoal.is_defensive_shadow || subgoal.is_clinch_disengage_stage;

    let mut shifted_opt: Option<[usize; MPC_HORIZON]> = None;
    if let Some(prev) = memory.prev_plan {
        let mut sh = [ACT_FORWARD; MPC_HORIZON];
        sh[..MPC_HORIZON - 1].copy_from_slice(&prev[1..]);
        sh[MPC_HORIZON - 1] = prev[MPC_HORIZON - 1];
        if sh[0] != ACT_STOP || allow_park {
            shifted_opt = Some(sh);
        }
    }

    for i in 0..MPC_PLANS.len() {
        let p = MPC_PLANS[i];
        let b = if p[0] == memory.last_action && p[0] != ACT_STOP {
            0.022
        } else {
            0.0
        };
        let score = evaluate_mpc_rollout(state, team, tank_idx, &p, &subgoal, eff_c, eff_k) + b;
        if score > best_score {
            best_score = score;
            best_plan = p;
        }
    }

    if allow_park {
        for p in &POSE_PARKING_PLANS {
            let score = evaluate_mpc_rollout(state, team, tank_idx, p, &subgoal, eff_c, eff_k);
            if score > best_score {
                best_score = score;
                best_plan = *p;
            }
        }
    }

    if let Some(sh) = shifted_opt {
        let b = if sh[0] == ACT_STOP { 0.01 } else { 0.048 };
        let score = evaluate_mpc_rollout(state, team, tank_idx, &sh, &subgoal, eff_c, eff_k) + b;
        if score > best_score {
            best_plan = sh;
        }
    }

    let act = best_plan[0];
    memory.prev_plan = Some(best_plan);
    memory.last_action = act;
    act
}

fn evaluate_mpc_rollout(
    initial: &GameState,
    team: Team,
    my_idx: usize,
    plan: &[usize; MPC_HORIZON],
    subgoal: &TacticalSubgoalSpec,
    eff_c: f64,
    eff_k: f64,
) -> f64 {
    let mut sim = initial.clone();
    sim.config.ball_rolling_friction = eff_c;
    sim.config.ball_damping_per_sec = eff_k;
    for t in &mut sim.tanks {
        t.spec.command_latency_frames = 0;
        t.cmd_queue.clear();
    }

    let cfg = sim.config;
    let attack_sign = team.attack_sign();
    let arena_diag = cfg.field_length.hypot(cfg.field_width).max(1.0);
    let (own_goal, og_x) = own_goal_for_team(&cfg, team);
    let opp_idx = sim.tank_index(team.opposite());
    let init_opp_cmd = opp_idx
        .map(|oi| sim.tanks[oi].last_applied_cmd)
        .unwrap_or(CMD_STOP);
    let opp_parked = opp_idx.map_or(true, |oi| {
        let o = &sim.tanks[oi];
        init_opp_cmd.left == 0
            && init_opp_cmd.right == 0
            && o.velocity.x.hypot(o.velocity.y) < 15.0
            && o.angular_velocity.abs() < 0.25
    });

    let init_wc = sim
        .ball
        .position
        .x
        .min(cfg.field_length - sim.ball.position.x)
        .min(sim.ball.position.y)
        .min(cfg.field_width - sim.ball.position.y)
        - sim.ball.radius;
    let ball_pinned = init_wc < 18.0;

    let fixed_bt = subgoal.ball_target;
    let init_sub_dist = ball_distance_to_subgoal(sim.ball.position, subgoal);
    let init_own_dist = (og_x - sim.ball.position.x).hypot(own_goal.center_y - sim.ball.position.y);

    let mut pen = 0.0;
    let prev_app = sim.tanks[my_idx].last_applied_cmd;
    let step0_cmd = action_to_cmd(plan[0]);
    let was_turn = (prev_app.left as i32) * (prev_app.right as i32) < 0;
    let now_turn = (step0_cmd.left as i32) * (step0_cmd.right as i32) < 0;
    if was_turn && now_turn && prev_app.left != step0_cmd.left {
        pen += 0.085;
    }
    let prev_long = (prev_app.left as i32) + (prev_app.right as i32);
    let step0_long = (step0_cmd.left as i32) + (step0_cmd.right as i32);
    if prev_long * step0_long < 0 {
        pen += 0.055;
    }

    let mut prev_act: Option<usize> = None;
    let mut best_mid_prog = 0.0_f64;
    let mut touched_ball = false;
    let mut entered_fork_trap = false;

    for (step, &act) in plan.iter().enumerate() {
        let my_cmd = action_to_cmd(act);
        let opp_cmd = if opp_parked {
            CMD_STOP
        } else if step == 0 {
            init_opp_cmd
        } else if let Some(oi) = opp_idx {
            predict_reactive_opp_cmd(&sim, oi)
        } else {
            CMD_STOP
        };
        let (rc, bc) = match team {
            Team::Red => (my_cmd, opp_cmd),
            Team::Blue => (opp_cmd, my_cmd),
        };

        if act != ACT_STOP {
            pen += 0.0025;
            if let Some(pa) = prev_act {
                if pa != act && pa != ACT_STOP {
                    let pc = action_to_cmd(pa);
                    let rev = (pc.left as i32) * (my_cmd.left as i32) < 0
                        || (pc.right as i32) * (my_cmd.right as i32) < 0;
                    pen += if rev { 0.01 } else { 0.003 };
                }
            }
        }
        prev_act = Some(act);

        let prev_col = sim.tanks[my_idx].telemetry.opponent_collisions;
        let prev_st = sim.tanks[my_idx].telemetry.wall_stall_seconds;
        let prev_sl = sim.tanks[my_idx].telemetry.track_slip_seconds;
        let d_me_ball = (sim.ball.position.x - sim.tanks[my_idx].position.x)
            .hypot(sim.ball.position.y - sim.tanks[my_idx].position.y);
        let contesting = d_me_ball < sim.tanks[my_idx].radius + sim.ball.radius + 68.0;
        if d_me_ball < sim.tanks[my_idx].fork_reach + sim.ball.radius + 6.0 {
            touched_ball = true;
        }

        let mut driving_into_opp = false;
        if let Some(oi) = opp_idx {
            let to_ox = sim.tanks[oi].position.x - sim.tanks[my_idx].position.x;
            let to_oy = sim.tanks[oi].position.y - sim.tanks[my_idx].position.y;
            let to_olen = to_ox.hypot(to_oy).max(1.0);
            let long_cmd = (my_cmd.left as i32) + (my_cmd.right as i32);
            if long_cmd != 0 {
                let sign = if long_cmd > 0 { 1.0 } else { -1.0 };
                let (ms, mc) = sim.tanks[my_idx].angle.sin_cos();
                driving_into_opp = ((mc * sign) * to_ox + (ms * sign) * to_oy) / to_olen > 0.15;
            }
        }

        for _ in 0..3 {
            step_game_iters(&mut sim, rc, bc, 1.0 / 30.0, 2);
            if let Some(g) = sim.last_goal {
                let speed_bonus = ((MPC_HORIZON - step) as f64 / (MPC_HORIZON as f64)) * 4.5;
                return (if g == team {
                    26.0 + speed_bonus
                } else {
                    -32.0 - speed_bonus
                }) - pen;
            }
        }

        if sim.tanks[my_idx].telemetry.opponent_collisions > prev_col {
            pen += if contesting || touched_ball {
                0.008
            } else if driving_into_opp {
                0.75
            } else {
                0.015
            };
        }
        let st_dt = sim.tanks[my_idx].telemetry.wall_stall_seconds - prev_st;
        if st_dt > 0.01 {
            pen += st_dt * 1.15;
        }
        let sl_dt = sim.tanks[my_idx].telemetry.track_slip_seconds - prev_sl;
        if sl_dt > 0.01 && !contesting {
            pen += sl_dt * 1.35;
        }

        if subgoal.avoid_opp_fork_trap {
            if let Some(oi) = opp_idx {
                if ball_in_opponent_fork_mouth(sim.ball.position, sim.ball.radius, &sim.tanks[oi])
                    > 0.15
                {
                    entered_fork_trap = true;
                }
            }
        }

        let cur_d = ball_distance_to_subgoal(sim.ball.position, subgoal);
        let prog = (init_sub_dist - cur_d) / arena_diag;
        if prog > best_mid_prog {
            best_mid_prog = prog;
        }
    }

    let end_me = &sim.tanks[my_idx];
    let end_ball = &sim.ball;

    if subgoal.is_defensive_shadow || subgoal.is_clinch_disengage_stage {
        let d_pose = (end_me.position.x - subgoal.tank_pose.x).hypot(end_me.position.y - subgoal.tank_pose.y);
        let align = normalize_angle(subgoal.tank_pose.angle - end_me.angle).cos();
        return -2.65 * (d_pose / arena_diag) + 0.56 * align * (-d_pose / 190.0).exp() - pen;
    }

    let end_sub_dist = ball_distance_to_subgoal(end_ball.position, subgoal);
    let end_own_dist = (og_x - end_ball.position.x).hypot(own_goal.center_y - end_ball.position.y);

    let ball_subgoal_gain = (init_sub_dist - end_sub_dist) / arena_diag;
    let mut score = 4.8 * ball_subgoal_gain + 1.15 * best_mid_prog;
    score += 0.95 * (end_own_dist / arena_diag).min(0.42);
    if init_own_dist < 195.0 {
        score += 2.4 * ((end_own_dist - init_own_dist) / arena_diag);
    }

    if subgoal.avoid_opp_fork_trap {
        if let Some(oi) = opp_idx {
            let trap_depth =
                ball_in_opponent_fork_mouth(end_ball.position, end_ball.radius, &sim.tanks[oi]);
            if trap_depth > 0.0 {
                score -= 1.45 * trap_depth;
            } else if entered_fork_trap {
                score -= 0.35;
            }
        }
    }

    let own_danger_x = (end_ball.position.x - og_x) * attack_sign;
    if own_danger_x < 95.0 && (end_ball.position.y - own_goal.center_y).abs() < own_goal.width * 0.52 {
        score -= 1.65 * (1.0 - own_danger_x / 95.0);
    }

    let clamped_aim_y = if subgoal.goal_mouth_half_width > 0.0 {
        clamp(
            end_ball.position.y,
            fixed_bt.y - subgoal.goal_mouth_half_width,
            fixed_bt.y + subgoal.goal_mouth_half_width,
        )
    } else {
        fixed_bt.y
    };
    let sub_dx = fixed_bt.x - end_ball.position.x;
    let sub_dy = clamped_aim_y - end_ball.position.y;
    let sub_len = sub_dx.hypot(sub_dy).max(1.0);
    let ux = sub_dx / sub_len;
    let uy = sub_dy / sub_len;
    score += 0.58 * clamp((end_ball.velocity.x * ux + end_ball.velocity.y * uy) / 220.0, -0.8, 1.2);

    if ball_pinned {
        let end_wc = end_ball
            .position
            .x
            .min(cfg.field_length - end_ball.position.x)
            .min(end_ball.position.y)
            .min(cfg.field_width - end_ball.position.y)
            - end_ball.radius;
        score += 0.62 * clamp((end_wc - init_wc) / 48.0, -0.3, 1.0);
    }

    let (sin_a, cos_a) = end_me.angle.sin_cos();
    let p_off = 51.6 * end_me.spec.geometry_scale;
    let d_pb = (end_ball.position.x - (end_me.position.x + cos_a * p_off))
        .hypot(end_ball.position.y - (end_me.position.y + sin_a * p_off));
    let sub_h_cos = normalize_angle(uy.atan2(ux) - end_me.angle).cos();
    if ball_subgoal_gain > 0.008 && d_pb < end_ball.radius + 22.0 && sub_h_cos > 0.25 {
        score += 0.50 * (1.0 - d_pb / (end_ball.radius + 22.0)) * sub_h_cos;
    }

    let safe_wy = (end_me.chassis_width * 0.55 + 9.0).max(52.0).min(cfg.field_width * 0.32);
    let safe_wx = (end_me.chassis_width * 0.55 + 10.0).max(54.0).min(cfg.field_length * 0.32);
    let hug_wall = (end_me.chassis_width * 0.55).max(46.0).min(cfg.field_length.min(cfg.field_width) * 0.28);
    let cur_ref = if touched_ball {
        compute_feasible_se2_pose_for_ball_target(
            &sim,
            team,
            my_idx,
            fixed_bt,
            safe_wx,
            safe_wy,
            hug_wall,
        )
    } else {
        subgoal.tank_pose
    };

    score += evaluate_unimodal_se2_pose_potential(end_me, cur_ref, arena_diag, 1.85, 0.46);

    let ahead = (end_me.position.x - end_ball.position.x) * attack_sign;
    if ahead > end_ball.radius * 0.5 && !cur_ref.is_corner_or_pry {
        score -= 0.28 * clamp(ahead / 120.0, 0.0, 1.5);
    }

    score - pen
}

fn evaluate_unimodal_se2_pose_potential(
    tank: &Tank,
    target: Se2Pose,
    arena_diag: f64,
    dist_weight: f64,
    heading_weight: f64,
) -> f64 {
    let dx = target.x - tank.position.x;
    let dy = target.y - tank.position.y;
    let d_pose = dx.hypot(dy);
    let cap = (-(d_pose * d_pose) / (68.0 * 68.0)).exp();
    let (rs, rc) = target.angle.sin_cos();
    let (gx, gy) = if d_pose > 14.0 {
        (
            (1.0 - cap) * (dx / d_pose) + cap * rc,
            (1.0 - cap) * (dy / d_pose) + cap * rs,
        )
    } else {
        (rc, rs)
    };
    let guide_align = normalize_angle(gy.atan2(gx) - tank.angle).cos();
    -dist_weight * (d_pose / arena_diag) + heading_weight * guide_align
}

fn predict_reactive_opp_cmd(sim: &GameState, opp_idx: usize) -> TrackCommand {
    let opp = &sim.tanks[opp_idx];
    let opp_sign = opp.team.attack_sign();
    let (opp_own_goal, og_x) = own_goal_for_team(&sim.config, opp.team);
    let incoming = -sim.ball.velocity.x * opp_sign;
    let dist_own_x = (sim.ball.position.x - og_x) * opp_sign;

    let (tx, ty) = if incoming > 80.0 && dist_own_x < sim.config.field_length * 0.45 {
        let half_m = opp_own_goal.width * 0.42;
        (
            og_x + opp_sign * 68.0,
            clamp(
                sim.ball.position.y,
                opp_own_goal.center_y - half_m,
                opp_own_goal.center_y + half_m,
            ),
        )
    } else {
        let behind_x = sim.ball.position.x - opp_sign * 56.0;
        let opp_behind = (sim.ball.position.x - opp.position.x) * opp_sign > 22.0;
        (
            if opp_behind {
                sim.ball.position.x
            } else {
                clamp(behind_x, 54.0, sim.config.field_length - 54.0)
            },
            sim.ball.position.y,
        )
    };

    let dx = tx - opp.position.x;
    let dy = ty - opp.position.y;
    if dx.hypot(dy) < 14.0 {
        return CMD_STOP;
    }
    let err = normalize_angle(dy.atan2(dx) - opp.angle);
    if err.abs() <= 0.24 {
        CMD_FORWARD
    } else if err > 0.0 {
        CMD_RIGHT
    } else {
        CMD_LEFT
    }
}

/// Active human-like shadow goalkeeper that slides laterally along the goal line and rushes box balls.
fn active_shadow_goalie_opponent(state: &GameState, team: Team, tank_idx: usize) -> usize {
    let cfg = &state.config;
    let tank = &state.tanks[tank_idx];
    let ball = &state.ball;
    let attack_sign = team.attack_sign();
    let (own_goal, og_x) = own_goal_for_team(cfg, team);
    let dist_own_x = (ball.position.x - og_x) * attack_sign;

    let (tx, ty) = if dist_own_x < (cfg.field_length * 0.21).min(185.0)
        && (ball.position.y - own_goal.center_y).abs() < own_goal.width * 0.85
    {
        (ball.position.x, ball.position.y)
    } else {
        let max_half = own_goal.width * 0.38;
        (
            og_x + attack_sign * 72.0,
            clamp(
                ball.position.y,
                own_goal.center_y - max_half,
                own_goal.center_y + max_half,
            ),
        )
    };

    let dx = tx - tank.position.x;
    let dy = ty - tank.position.y;
    let dist = dx.hypot(dy);
    if dist < 12.0 {
        let face = normalize_angle(
            (ball.position.y - tank.position.y).atan2(ball.position.x - tank.position.x)
                - tank.angle,
        );
        return if face.abs() < 0.18 {
            ACT_STOP
        } else if face > 0.0 {
            ACT_RIGHT
        } else {
            ACT_LEFT
        };
    }
    let ang = dy.atan2(dx);
    let fwd_err = normalize_angle(ang - tank.angle);
    let rev_err = normalize_angle(ang + std::f64::consts::PI - tank.angle);
    if dist < 110.0 && rev_err.abs() < 0.28 {
        ACT_REVERSE
    } else if fwd_err.abs() < 0.24 {
        ACT_FORWARD
    } else if fwd_err > 0.0 {
        ACT_RIGHT
    } else {
        ACT_LEFT
    }
}

/// Fast aggressive SE(2) ball-chaser opponent for sparring and baseline benchmarking.
fn fast_se2_opponent(state: &GameState, team: Team, tank_idx: usize, last_action: usize) -> usize {
    let cfg = &state.config;
    let tank = &state.tanks[tank_idx];
    let ball = &state.ball;
    let topo = analyze_goal_lane_topology(state, team);
    let (_, tg_x) = target_goal_for_team(cfg, team);
    let safe_wy = (tank.chassis_width * 0.55 + 10.0).max(55.0);
    let safe_wx = (tank.chassis_width * 0.55 + 11.0).max(56.0);
    let hug_wall = (tank.chassis_width * 0.55).max(46.0);
    let bt = Vec2 {
        x: tg_x,
        y: topo.best_aim_y,
    };
    let pose = compute_feasible_se2_pose_for_ball_target(state, team, tank_idx, bt, safe_wx, safe_wy, hug_wall);

    let (sin_a, cos_a) = tank.angle.sin_cos();
    let pwx = tank.position.x + cos_a * (51.6 * tank.spec.geometry_scale);
    let pwy = tank.position.y + sin_a * (51.6 * tank.spec.geometry_scale);
    let p_dist = (ball.position.x - pwx).hypot(ball.position.y - pwy);
    let shot_ang = (topo.best_aim_y - ball.position.y).atan2(tg_x - ball.position.x);
    let shot_err = normalize_angle(shot_ang - tank.angle);

    if p_dist < ball.radius + 24.0 && shot_err.abs() < 0.40 {
        if shot_err.abs() <= 0.11 {
            return ACT_FORWARD;
        }
        return if shot_err > 0.0 { ACT_RIGHT } else { ACT_LEFT };
    }

    let dx = pose.x - tank.position.x;
    let dy = pose.y - tank.position.y;
    let dist = dx.hypot(dy);
    let target_ang = if dist > 38.0 { dy.atan2(dx) } else { pose.angle };
    let err = normalize_angle(target_ang - tank.angle);
    let tol = if last_action == ACT_FORWARD { 0.24 } else { 0.18 };
    if dist < 14.0 && normalize_angle(pose.angle - tank.angle).abs() < 0.16 {
        ACT_FORWARD
    } else if err.abs() <= tol {
        ACT_FORWARD
    } else if err > 0.0 {
        ACT_RIGHT
    } else {
        ACT_LEFT
    }
}

// ======================= CONST-GENERIC RESIDUAL MLP & ADAM =======================

struct MlpForward<const H: usize, const OUT: usize> {
    h1: [f32; H],
    z2: [f32; H],
    h2: [f32; H],
    out: [f64; OUT],
}

fn mlp_init(in_dim: usize, h_dim: usize, out_dim: usize, rng: &mut Rng, out_scale: f64) -> Vec<f32> {
    let sizes = [in_dim, h_dim, h_dim, out_dim];
    let mut w = Vec::new();
    for l in 0..3 {
        let fi = sizes[l];
        let fo = sizes[l + 1];
        let scale = if l == 2 {
            out_scale
        } else if l == 1 {
            (2.0 / ((fi + fo) as f64)).sqrt() * 0.45
        } else {
            (2.0 / ((fi + fo) as f64)).sqrt() * 0.70
        };
        for _ in 0..fo {
            for _ in 0..fi {
                w.push((rng.range(-1.0, 1.0) * scale) as f32);
            }
            w.push(0.0);
        }
    }
    w
}

/// Seeds channels 0..6 of the Tactical Policy with structured macro-vision features (58..63)
/// while keeping channels 6..128 random for PPO residual discovery.
fn seed_tactical_actor(rng: &mut Rng) -> Vec<f32> {
    let mut w = mlp_init(OBS_DIM, ACTOR_H, TACTIC_DIM, rng, 0.04);
    let in_stride = OBS_DIM + 1;
    let h_stride = ACTOR_H + 1;
    let l2_off = ACTOR_H * in_stride;
    let out_off = l2_off + ACTOR_H * h_stride;

    for ch in 0..6 {
        for j in 0..in_stride {
            w[ch * in_stride + j] = 0.0;
        }
        for j in 0..h_stride {
            w[l2_off + ch * h_stride + j] = 0.0;
        }
    }
    for act in 0..TACTIC_DIM {
        for ch in 0..6 {
            w[out_off + act * h_stride + ch] = 0.0;
        }
        w[out_off + act * h_stride + ACTOR_H] = 0.0;
    }

    let set_in = |weights: &mut [f32], ch: usize, feat: usize, val: f32, bias: f32| {
        weights[ch * in_stride + feat] = val;
        weights[ch * in_stride + OBS_DIM] = bias;
    };
    let set_out = |weights: &mut [f32], act: usize, ch: usize, val: f32| {
        weights[out_off + act * h_stride + ch] = val;
    };

    // ch0: open ray clearance (58)
    set_in(&mut w, 0, 58, 1.8, 0.05);
    // ch1: opponent in/blocking corridor (63)
    set_in(&mut w, 1, 63, 1.8, -0.2);
    // ch2: left vs right flank room asymmetry (60)
    set_in(&mut w, 2, 60, 2.0, 0.0);
    // ch3: possession advantage (61)
    set_in(&mut w, 3, 61, 1.8, 0.0);
    // ch4: clinch stall timer (62)
    set_in(&mut w, 4, 62, 2.0, -0.4);

    set_out(&mut w, TACTIC_DIRECT_STRIKE, 0, 1.1);
    set_out(&mut w, TACTIC_DIRECT_STRIKE, 1, -0.9);
    set_out(&mut w, TACTIC_FLANK_LEFT, 1, 1.0);
    set_out(&mut w, TACTIC_FLANK_LEFT, 2, 0.95);
    set_out(&mut w, TACTIC_FLANK_RIGHT, 1, 1.0);
    set_out(&mut w, TACTIC_FLANK_RIGHT, 2, -0.95);
    set_out(&mut w, TACTIC_PRY_LEFT, 4, 1.2);
    set_out(&mut w, TACTIC_PRY_LEFT, 2, 0.5);
    set_out(&mut w, TACTIC_PRY_RIGHT, 4, 1.2);
    set_out(&mut w, TACTIC_PRY_RIGHT, 2, -0.5);
    set_out(&mut w, TACTIC_GOALSIDE_INTERCEPT, 3, -1.2);

    w
}

fn mlp_forward<const IN: usize, const H: usize, const OUT: usize>(
    input: &[f64; IN],
    weights: &[f32],
) -> MlpForward<H, OUT> {
    let mut in32 = [0.0_f32; IN];
    for i in 0..IN {
        in32[i] = input[i] as f32;
    }

    let mut h1 = [0.0_f32; H];
    let mut offset = 0;
    for o in 0..H {
        let row = &weights[offset..offset + IN + 1];
        let mut s = row[IN];
        for i in 0..IN {
            s += in32[i] * row[i];
        }
        h1[o] = s.tanh();
        offset += IN + 1;
    }

    let mut z2 = [0.0_f32; H];
    let mut h2 = [0.0_f32; H];
    for o in 0..H {
        let row = &weights[offset..offset + H + 1];
        let mut s = row[H];
        for i in 0..H {
            s += h1[i] * row[i];
        }
        let z = s.tanh();
        z2[o] = z;
        h2[o] = (h1[o] + z) * INV_SQRT2;
        offset += H + 1;
    }

    let mut out = [0.0_f64; OUT];
    for o in 0..OUT {
        let row = &weights[offset..offset + H + 1];
        let mut s = row[H];
        for i in 0..H {
            s += h2[i] * row[i];
        }
        out[o] = s as f64;
        offset += H + 1;
    }

    MlpForward { h1, z2, h2, out }
}

fn mlp_backward<const IN: usize, const H: usize, const OUT: usize>(
    input: &[f64; IN],
    fwd: &MlpForward<H, OUT>,
    weights: &[f32],
    d_out: &[f64; OUT],
    grad: &mut [f32],
) {
    let mut in32 = [0.0_f32; IN];
    for i in 0..IN {
        in32[i] = input[i] as f32;
    }

    let off_l1 = 0;
    let off_l2 = H * (IN + 1);
    let off_l3 = off_l2 + H * (H + 1);

    let mut d_h2 = [0.0_f32; H];
    for o in 0..OUT {
        let delta = d_out[o] as f32;
        if delta == 0.0 {
            continue;
        }
        let row = off_l3 + o * (H + 1);
        let w_row = &weights[row..row + H];
        let g_row = &mut grad[row..row + H + 1];
        for i in 0..H {
            g_row[i] += delta * fwd.h2[i];
            d_h2[i] += delta * w_row[i];
        }
        g_row[H] += delta;
    }

    let mut d_h1 = [0.0_f32; H];
    for o in 0..H {
        d_h1[o] = d_h2[o] * INV_SQRT2;
    }
    for o in 0..H {
        let z = fwd.z2[o];
        let delta = (d_h2[o] * INV_SQRT2) * (1.0 - z * z);
        let row = off_l2 + o * (H + 1);
        let w_row = &weights[row..row + H];
        let g_row = &mut grad[row..row + H + 1];
        for i in 0..H {
            g_row[i] += delta * fwd.h1[i];
            d_h1[i] += delta * w_row[i];
        }
        g_row[H] += delta;
    }

    for o in 0..H {
        let act = fwd.h1[o];
        let delta = d_h1[o] * (1.0 - act * act);
        let row = off_l1 + o * (IN + 1);
        let g_row = &mut grad[row..row + IN + 1];
        for i in 0..IN {
            g_row[i] += delta * in32[i];
        }
        g_row[IN] += delta;
    }
}

fn softmax(logits: &[f64; TACTIC_DIM]) -> [f64; TACTIC_DIM] {
    let mut max_l = logits[0];
    for &v in &logits[1..] {
        if v > max_l {
            max_l = v;
        }
    }
    let mut exps = [0.0; TACTIC_DIM];
    let mut sum = 0.0;
    for i in 0..TACTIC_DIM {
        let e = (logits[i] - max_l).exp();
        exps[i] = e;
        sum += e;
    }
    for e in &mut exps {
        *e /= sum.max(1e-12);
    }
    exps
}

fn sample_tactic(probs: &[f64; TACTIC_DIM], rng: &mut Rng) -> usize {
    let r = rng.f64();
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return i;
        }
    }
    TACTIC_DIM - 1
}

fn argmax_tactic(logits: &[f64; TACTIC_DIM]) -> usize {
    let mut best_i = 0;
    let mut best_v = logits[0];
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Adam {
    fn new(size: usize) -> Self {
        Self {
            m: vec![0.0; size],
            v: vec![0.0; size],
            t: 0,
        }
    }

    fn step(&mut self, weights: &mut [f32], grad: &[f32], lr: f64, weight_decay: f64, max_grad_norm: f64) {
        self.t += 1;
        let mut norm_sq = 0.0_f64;
        for &g in grad {
            let gd = g as f64;
            norm_sq += gd * gd;
        }
        let norm = norm_sq.sqrt();
        let clip_scale = (if norm > max_grad_norm && norm > 0.0 {
            max_grad_norm / norm
        } else {
            1.0
        }) as f32;

        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let bc1 = 1.0 - b1.powi(self.t);
        let bc2 = 1.0 - b2.powi(self.t);
        let lr32 = lr as f32;
        let wd32 = weight_decay as f32;

        for i in 0..weights.len() {
            let g = grad[i] * clip_scale + wd32 * weights[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            weights[i] -= lr32 * m_hat / (v_hat.sqrt() + 1e-8);
        }
    }
}

// ======================= MACRO-TACTICAL CURRICULUM & SHAPING =======================

#[derive(Clone, Copy)]
enum OpponentKind {
    SoloAbsent,
    StationaryOrClinchBlocker,
    ActiveShadowGoalie,
    FastSe2,
    SelfLatest,
    LeagueIndex(usize),
}

fn sample_randomized_arena(rng: &mut Rng, base_cfg: &ArenaConfig, solo: bool) -> ArenaConfig {
    let canonical_near = rng.f64() < 0.48;
    let (fl, fw) = if canonical_near {
        (
            rng.range(base_cfg.field_length * 0.90, base_cfg.field_length * 1.12)
                .max(460.0),
            rng.range(base_cfg.field_width * 0.90, base_cfg.field_width * 1.12)
                .max(360.0),
        )
    } else {
        (rng.range(640.0, 1480.0), rng.range(450.0, 1050.0))
    };

    let ball_r = if canonical_near {
        base_cfg.ball_radius
    } else {
        rng.range(16.0, 25.0)
    };
    let gw = if canonical_near {
        let base_gw = base_cfg.left_goal.width;
        rng.range(base_gw * 0.90, base_gw * 1.12)
            .clamp(ball_r * 2.0 + 36.0, fw - 40.0)
    } else {
        rng.range(140.0, (fw * 0.46).min(310.0))
            .clamp(ball_r * 2.0 + 36.0, fw - 40.0)
    };

    let max_offset = if canonical_near {
        (fw * 0.5 - gw * 0.5 - 20.0).max(0.0).min(26.0)
    } else {
        (fw * 0.5 - gw * 0.5 - 24.0).max(0.0) * 0.60
    };
    let symmetric_goals = rng.f64() < 0.70;
    let off_l = rng.range(-max_offset, max_offset);
    let off_r = if symmetric_goals {
        off_l
    } else {
        rng.range(-max_offset, max_offset)
    };

    let (ball_c, ball_k, wall_rest) = if canonical_near {
        let c = rng.range(95.0, 150.0);
        let k = ball_damping_for_friction(c) * rng.range(0.88, 1.14);
        (c, k, rng.range(0.62, 0.75))
    } else {
        let f_roll = rng.f64();
        if f_roll < 0.28 {
            let c = rng.range(18.0, 58.0);
            let k = ball_damping_for_friction(c) * rng.range(0.82, 1.22);
            (c, k, rng.range(0.72, 0.86))
        } else if f_roll < 0.74 {
            let c = rng.range(80.0, 175.0);
            let k = ball_damping_for_friction(c) * rng.range(0.86, 1.18);
            (c, k, rng.range(0.58, 0.75))
        } else {
            let c = rng.range(175.0, 285.0);
            let k = ball_damping_for_friction(c) * rng.range(0.86, 1.18);
            (c, k, rng.range(0.50, 0.68))
        }
    };

    let sample_veh = |r: &mut Rng| -> VehicleConfig {
        let spd = if canonical_near {
            r.range(155.0, 210.0)
        } else {
            r.range(105.0, 255.0)
        };
        let ratio = spd / 180.0;
        let latency = match r.usize(6) {
            0..=2 => 0,
            3 | 4 => 1,
            _ => 2,
        };
        VehicleConfig {
            geometry_scale: if canonical_near { 1.0 } else { r.range(0.94, 1.06) },
            mass_kg: r.range(0.160, 0.220),
            forward_speed: spd,
            reverse_speed: spd * r.range(0.84, 0.94),
            turn_rate: (2.6 * ratio.powf(0.65) * r.range(0.88, 1.12)).clamp(1.4, 3.8),
            linear_accel: 2200.0 * ratio.sqrt() * r.range(0.85, 1.20),
            linear_decel: 2800.0 * ratio.sqrt() * r.range(0.85, 1.20),
            lateral_grip_accel: 3800.0,
            angular_accel: 36.0 * ratio.sqrt() * r.range(0.85, 1.20),
            angular_decel: 44.0 * ratio.sqrt() * r.range(0.85, 1.20),
            pivot_forward_offset: r.range(9.0, 18.0),
            command_latency_frames: latency,
        }
    };

    ArenaConfig {
        field_length: fl,
        field_width: fw,
        left_goal: GoalSpec {
            center_y: fw * 0.5 + off_l,
            width: gw,
            depth: 48.0,
        },
        right_goal: GoalSpec {
            center_y: fw * 0.5 + off_r,
            width: gw,
            depth: 48.0,
        },
        ball_radius: ball_r,
        ball_mass_kg: rng.range(0.0025, 0.0052),
        ball_damping_per_sec: ball_k,
        ball_rolling_friction: ball_c,
        wall_restitution: wall_rest,
        red_present: true,
        blue_present: !solo,
        red_vehicle: sample_veh(rng),
        blue_vehicle: sample_veh(rng),
    }
}

fn setup_curriculum_scenario(
    state: &mut GameState,
    train_team: Team,
    mode: OpponentKind,
    hist_train: &mut TankHistory,
    rng: &mut Rng,
) {
    let fl = state.config.field_length;
    let fw = state.config.field_width;
    let r_ball = state.ball.radius;
    let attack_sign = train_team.attack_sign();
    let (tg, tg_x) = target_goal_for_team(&state.config, train_team);

    if matches!(mode, OpponentKind::StationaryOrClinchBlocker) {
        let sub = rng.f64();
        let Some(t_idx) = state.tank_index(train_team) else {
            return;
        };
        let Some(o_idx) = state.tank_index(train_team.opposite()) else {
            return;
        };

        if sub < 0.38 {
            // Exact stationary human kickoff blocker (with mild Y jitter)
            state.ball.position.y = clamp(
                state.ball.position.y + rng.range(-26.0, 26.0),
                r_ball + 24.0,
                fw - r_ball - 24.0,
            );
            state.tanks[o_idx].position.y = clamp(
                state.tanks[o_idx].position.y + rng.range(-30.0, 30.0),
                75.0,
                fw - 75.0,
            );
            return;
        } else if sub < 0.68 {
            // Goal-line / penalty-box stationary goalkeeper
            let gx_margin = (fl * 0.16).min(120.0);
            let gy_margin = (fw * 0.16).min(85.0);
            let goalie_x = (tg_x - attack_sign * rng.range(50.0, 140.0)).clamp(50.0, fl - 50.0);
            let goalie_y = clamp(tg.center_y + rng.range(-50.0, 50.0), gy_margin, fw - gy_margin);
            state.tanks[o_idx].position = Vec2 {
                x: goalie_x,
                y: goalie_y,
            };
            state.tanks[o_idx].angle = if attack_sign > 0.0 {
                std::f64::consts::PI
            } else {
                0.0
            };
            state.ball.position = Vec2 {
                x: clamp(
                    goalie_x - attack_sign * rng.range(170.0, (fl * 0.42).max(220.0)),
                    gx_margin,
                    fl - gx_margin,
                ),
                y: clamp(goalie_y + rng.range(-65.0, 65.0), 62.0, fw - 62.0),
            };
            state.tanks[t_idx].position = Vec2 {
                x: clamp(state.ball.position.x - attack_sign * 145.0, 88.0, fl - 88.0),
                y: clamp(state.ball.position.y + rng.range(-55.0, 55.0), gy_margin, fw - gy_margin),
            };
            return;
        } else {
            // Deadlocked fork-to-fork sandwich clinch!
            let cy_margin = (fw * 0.20).min(105.0);
            let opp_x = (tg_x - attack_sign * rng.range(48.0, (fl * 0.24).max(160.0)))
                .clamp(48.0, fl - 48.0);
            let opp_y = clamp(tg.center_y + rng.range(-60.0, 60.0), cy_margin, fw - cy_margin);
            let opp_ang = if attack_sign > 0.0 {
                std::f64::consts::PI
            } else {
                0.0
            };
            let ball_x = opp_x - attack_sign * 73.0;
            let me_x = ball_x - attack_sign * 73.0;
            state.tanks[o_idx].position = Vec2 { x: opp_x, y: opp_y };
            state.tanks[o_idx].angle = opp_ang;
            state.ball.position = Vec2 {
                x: ball_x,
                y: opp_y + rng.range(-3.0, 3.0),
            };
            state.tanks[t_idx].position = Vec2 {
                x: clamp(me_x, 85.0, fl - 85.0),
                y: opp_y + rng.range(-4.0, 4.0),
            };
            state.tanks[t_idx].angle = if attack_sign > 0.0 {
                0.0
            } else {
                std::f64::consts::PI
            };
            hist_train.clinch_seconds = 0.45;
            return;
        }
    }

    // Standard kickoff (28%), side-wall edge (22%), 4-corner (14%), goalpost pin (12%), open-field (24%)
    let roll = rng.f64();
    if roll < 0.28 {
        state.ball.position.y += rng.range(-45.0, 45.0);
        return;
    } else if roll < 0.50 {
        let top = rng.f64() < 0.5;
        state.ball.position.x = rng.range(r_ball + 10.0, fl - r_ball - 10.0);
        state.ball.position.y = if top {
            r_ball + rng.range(1.0, 22.0)
        } else {
            fw - r_ball - rng.range(1.0, 22.0)
        };
    } else if roll < 0.64 {
        let right = rng.f64() < 0.5;
        let top = rng.f64() < 0.5;
        state.ball.position.x = if right {
            fl - r_ball - rng.range(3.0, 34.0)
        } else {
            r_ball + rng.range(3.0, 34.0)
        };
        state.ball.position.y = if top {
            r_ball + rng.range(3.0, 34.0)
        } else {
            fw - r_ball - rng.range(3.0, 34.0)
        };
    } else if roll < 0.76 {
        let right_end = rng.f64() < 0.5;
        let goal = if right_end {
            state.config.right_goal
        } else {
            state.config.left_goal
        };
        let below = rng.f64() < 0.5;
        state.ball.position.x = if right_end {
            fl - r_ball - rng.range(2.0, 32.0)
        } else {
            r_ball + rng.range(2.0, 32.0)
        };
        let py = goal.center_y
            + (if below { 1.0 } else { -1.0 }) * (goal.width * 0.5 + rng.range(6.0, 58.0));
        state.ball.position.y = clamp(py, r_ball + 6.0, fw - r_ball - 6.0);
    } else {
        state.ball.position.x = rng.range(r_ball + 50.0, fl - r_ball - 50.0);
        state.ball.position.y = rng.range(r_ball + 40.0, fw - r_ball - 40.0);
        if rng.f64() < 0.40 {
            state.ball.velocity.x = rng.range(-170.0, 170.0);
            state.ball.velocity.y = rng.range(-135.0, 135.0);
        }
    }

    for i in 0..state.tanks.len() {
        let margin = state.tanks[i].radius + 6.0;
        for _ in 0..20 {
            let px = rng.range(margin, fl - margin);
            let py = rng.range(margin, fw - margin);
            let d_ball = (px - state.ball.position.x).hypot(py - state.ball.position.y);
            if d_ball < state.tanks[i].radius + r_ball + 18.0 {
                continue;
            }
            let overlaps = (0..i).any(|j| {
                (px - state.tanks[j].position.x).hypot(py - state.tanks[j].position.y)
                    < state.tanks[i].radius + state.tanks[j].radius + 24.0
            });
            if !overlaps {
                state.tanks[i].position = Vec2 { x: px, y: py };
                state.tanks[i].angle = rng.range(-std::f64::consts::PI, std::f64::consts::PI);
                break;
            }
        }
    }
}

fn macro_shaping_potential(state: &GameState, team: Team) -> f64 {
    let cfg = &state.config;
    let ball = &state.ball;
    let arena_diag = cfg.field_length.hypot(cfg.field_width).max(1.0);
    let topo = analyze_goal_lane_topology(state, team);
    let (_, tg_x) = target_goal_for_team(cfg, team);
    let (og, og_x) = own_goal_for_team(cfg, team);

    let d_goal = (tg_x - ball.position.x).hypot(topo.best_aim_y - ball.position.y);
    let d_own = (og_x - ball.position.x).hypot(og.center_y - ball.position.y);

    // Reward open shot-ray visibility (bypassing blockers!) + ball progress + escaping true oriented fork mouth
    let lane_clear_bonus = 0.35 * clamp((topo.best_ray_clearance - 65.0) / 85.0, -0.5, 1.0);
    let fork_trap_pen = state
        .tanks
        .iter()
        .find(|t| t.team != team)
        .map(|opp| 0.50 * ball_in_opponent_fork_mouth(ball.position, ball.radius, opp))
        .unwrap_or(0.0);

    -2.85 * (d_goal / arena_diag) + 0.65 * (d_own / arena_diag).min(0.45) + lane_clear_bonus - fork_trap_pen
}

// ======================= SEMI-MDP HIERARCHICAL PPO ROLLOUTS =======================

#[derive(Clone)]
struct Transition {
    obs: [f64; OBS_DIM],
    prior_bias: [f64; TACTIC_DIM],
    action: usize,
    old_log_prob: f64,
    value: f64,
    reward: f64,
    done: bool,
    advantage: f64,
    ret: f64,
}

struct RolloutStats {
    goals_for: i32,
    goals_against: i32,
    blocker_episodes: usize,
    blocker_goals: i32,
    solo_episodes: usize,
    solo_goals: i32,
}

fn collect_worker_episodes(
    actor_w: &[f32],
    value_w: &[f32],
    league: &[Vec<f32>],
    base_cfg: ArenaConfig,
    episodes_to_run: usize,
    max_frames: usize,
    gamma: f64,
    gae_lambda: f64,
    seed: u64,
) -> (Vec<Transition>, RolloutStats) {
    let mut rng = Rng::new(seed);
    let max_macro_steps = max_frames / (FRAMES_PER_DECISION * MACRO_TICKS);
    let mut all_trans = Vec::with_capacity(episodes_to_run * max_macro_steps);
    let mut stats = RolloutStats {
        goals_for: 0,
        goals_against: 0,
        blocker_episodes: 0,
        blocker_goals: 0,
        solo_episodes: 0,
        solo_goals: 0,
    };

    let noise = ObsNoise {
        pos_mm: 1.2,
        angle_rad: 0.012,
        vel_mm_s: 4.5,
    };

    for _ in 0..episodes_to_run {
        let r_mode = rng.f64();
        let mode = if r_mode < 0.16 {
            OpponentKind::SoloAbsent
        } else if r_mode < 0.38 {
            OpponentKind::StationaryOrClinchBlocker
        } else if r_mode < 0.54 {
            OpponentKind::ActiveShadowGoalie
        } else if r_mode < 0.72 {
            OpponentKind::FastSe2
        } else if league.is_empty() || rng.f64() < 0.65 {
            OpponentKind::SelfLatest
        } else {
            OpponentKind::LeagueIndex(rng.usize(league.len()))
        };

        let is_solo = matches!(mode, OpponentKind::SoloAbsent);
        let is_blocker = matches!(
            mode,
            OpponentKind::StationaryOrClinchBlocker | OpponentKind::ActiveShadowGoalie
        );
        if is_solo {
            stats.solo_episodes += 1;
        }
        if is_blocker {
            stats.blocker_episodes += 1;
        }

        let train_team = if is_solo || rng.f64() < 0.5 {
            Team::Red
        } else {
            Team::Blue
        };

        let mut cfg = sample_randomized_arena(&mut rng, &base_cfg, is_solo);
        if is_solo && train_team == Team::Blue {
            cfg.red_present = false;
            cfg.blue_present = true;
        }

        let mut state = GameState::new(cfg);
        let mut hist_train = TankHistory::default();
        let mut hist_opp = TankHistory::default();
        let mut mem_train = MpcMemory::default();
        let mut mem_opp = MpcMemory::default();

        setup_curriculum_scenario(&mut state, train_team, mode, &mut hist_train, &mut rng);

        let start_idx = all_trans.len();

        for macro_idx in 0..max_macro_steps {
            let Some(t_idx) = state.tank_index(train_team) else {
                break;
            };
            let rem_ratio = ((max_macro_steps - macro_idx) as f64) / (max_macro_steps as f64);

            hist_train.update_sensors(&state, train_team, t_idx);
            let topo_train = analyze_goal_lane_topology(&state, train_team);
            let obs = extract_observation(
                &state,
                train_team,
                t_idx,
                &hist_train,
                &topo_train,
                noise,
                &mut rng,
            );
            let val = mlp_forward::<OBS_DIM, VALUE_H, 1>(&obs, value_w).out[0];
            let raw_out = mlp_forward::<OBS_DIM, ACTOR_H, TACTIC_DIM>(&obs, actor_w).out;
            let eff_logits = apply_tactical_priors(
                &state,
                train_team,
                t_idx,
                &topo_train,
                &raw_out,
                &hist_train,
                &mem_train,
            );
            let mut prior_bias = [0.0; TACTIC_DIM];
            for k in 0..TACTIC_DIM {
                prior_bias[k] = eff_logits[k] - raw_out[k];
            }

            let probs = softmax(&eff_logits);
            let chosen_tactic = sample_tactic(&probs, &mut rng);
            let log_p = probs[chosen_tactic].max(1e-12).ln();
            record_tactic_commitment(chosen_tactic, &mut mem_train);

            // Opponent chooses its macro-tactic once per macro-window as well
            let opp_team = train_team.opposite();
            let mut opp_tactic = TACTIC_DIRECT_STRIKE;
            if let Some(o_idx) = state.tank_index(opp_team) {
                hist_opp.update_sensors(&state, opp_team, o_idx);
                if matches!(mode, OpponentKind::SelfLatest | OpponentKind::LeagueIndex(_)) {
                    let topo_opp = analyze_goal_lane_topology(&state, opp_team);
                    let o_obs = extract_observation(
                        &state,
                        opp_team,
                        o_idx,
                        &hist_opp,
                        &topo_opp,
                        noise,
                        &mut rng,
                    );
                    let w_ref: &[f32] = match mode {
                        OpponentKind::LeagueIndex(li) => &league[li],
                        _ => actor_w,
                    };
                    let o_raw = mlp_forward::<OBS_DIM, ACTOR_H, TACTIC_DIM>(&o_obs, w_ref).out;
                    let o_eff = apply_tactical_priors(
                        &state,
                        opp_team,
                        o_idx,
                        &topo_opp,
                        &o_raw,
                        &hist_opp,
                        &mem_opp,
                    );
                    opp_tactic = sample_tactic(&softmax(&o_eff), &mut rng);
                    record_tactic_commitment(opp_tactic, &mut mem_opp);
                }
            }

            let phi_before = macro_shaping_potential(&state, train_team);
            let prev_tel = state.tanks[t_idx].telemetry;
            let mut macro_goal: Option<Team> = None;
            let mut macro_reward = 0.0;

            for sub_tick in 0..MACRO_TICKS {
                let Some(ti) = state.tank_index(train_team) else {
                    break;
                };
                if sub_tick > 0 {
                    hist_train.update_sensors(&state, train_team, ti);
                }
                let cur_topo = analyze_goal_lane_topology(&state, train_team);
                let eff_f = hist_train.effective_friction(&state);
                let motor_train = execute_tactical_mpc(
                    &state,
                    train_team,
                    ti,
                    chosen_tactic,
                    &cur_topo,
                    eff_f,
                    &mut mem_train,
                );

                let mut motor_opp = ACT_STOP;
                if let Some(oi) = state.tank_index(opp_team) {
                    if sub_tick > 0 {
                        hist_opp.update_sensors(&state, opp_team, oi);
                    }
                    motor_opp = match mode {
                        OpponentKind::SoloAbsent | OpponentKind::StationaryOrClinchBlocker => ACT_STOP,
                        OpponentKind::ActiveShadowGoalie => {
                            active_shadow_goalie_opponent(&state, opp_team, oi)
                        }
                        OpponentKind::FastSe2 => {
                            fast_se2_opponent(&state, opp_team, oi, mem_opp.last_action)
                        }
                        OpponentKind::SelfLatest | OpponentKind::LeagueIndex(_) => {
                            let o_topo = analyze_goal_lane_topology(&state, opp_team);
                            let o_eff_f = hist_opp.effective_friction(&state);
                            execute_tactical_mpc(
                                &state,
                                opp_team,
                                oi,
                                opp_tactic,
                                &o_topo,
                                o_eff_f,
                                &mut mem_opp,
                            )
                        }
                    };
                    mem_opp.last_action = motor_opp;
                }

                let prev_tp = state.tanks[ti].position;
                let prev_ta = state.tanks[ti].angle;
                let prev_op = state
                    .tank_index(opp_team)
                    .map(|oi| (state.tanks[oi].position, state.tanks[oi].angle));

                let cmd_train = action_to_cmd(motor_train);
                let cmd_opp = action_to_cmd(motor_opp);
                let (rc, bc) = match train_team {
                    Team::Red => (cmd_train, cmd_opp),
                    Team::Blue => (cmd_opp, cmd_train),
                };

                for _ in 0..FRAMES_PER_DECISION {
                    step_game(&mut state, rc, bc, FIXED_DT);
                    if state.last_goal.is_some() {
                        macro_goal = state.last_goal;
                        break;
                    }
                }

                if macro_goal.is_some() {
                    break;
                }

                hist_train.advance(&state, prev_tp, prev_ta, motor_train);
                if let Some((op, oa)) = prev_op {
                    hist_opp.advance(&state, op, oa, motor_opp);
                }
            }

            let next_ti = state.tank_index(train_team).unwrap_or(0);
            let cur_tel = state.tanks[next_ti].telemetry;
            let goal_scored = macro_goal.is_some();

            if let Some(scorer) = macro_goal {
                if scorer == train_team {
                    macro_reward += 14.0 + 2.2 * rem_ratio;
                    stats.goals_for += 1;
                    if is_solo {
                        stats.solo_goals += 1;
                    }
                    if is_blocker {
                        stats.blocker_goals += 1;
                    }
                } else {
                    macro_reward -= 14.0;
                    stats.goals_against += 1;
                }
            } else {
                let phi_after = macro_shaping_potential(&state, train_team);
                macro_reward += gamma * phi_after - phi_before;
            }

            // Mild efficiency & fault-collision discipline
            let active_dt = cur_tel.active_motor_seconds - prev_tel.active_motor_seconds;
            macro_reward -= 0.015 * active_dt;
            let stall_dt = cur_tel.wall_stall_seconds - prev_tel.wall_stall_seconds;
            if stall_dt > 0.02 {
                macro_reward -= 0.12 * stall_dt;
            }
            let slip_dt = cur_tel.track_slip_seconds - prev_tel.track_slip_seconds;
            if slip_dt > 0.02 {
                macro_reward -= 0.16 * slip_dt;
            }
            let new_cols = cur_tel.opponent_collisions - prev_tel.opponent_collisions;
            if new_cols > 0 {
                let fault = cur_tel.fault_collision_impulse - prev_tel.fault_collision_impulse;
                macro_reward -= 0.04 + 0.0012 * fault;
            }

            let is_last = macro_idx + 1 == max_macro_steps;
            let done = goal_scored || is_last;

            all_trans.push(Transition {
                obs,
                prior_bias,
                action: chosen_tactic,
                old_log_prob: log_p,
                value: val,
                reward: macro_reward,
                done,
                advantage: 0.0,
                ret: 0.0,
            });

            if goal_scored {
                hist_train.reset_after_kickoff();
                hist_opp.reset_after_kickoff();
                mem_train = MpcMemory::default();
                mem_opp = MpcMemory::default();
                if is_solo || is_blocker {
                    break;
                }
            }
        }

        let end_idx = all_trans.len();
        if end_idx > start_idx {
            let mut next_value = 0.0;
            if state.last_goal.is_none() {
                if let Some(ti) = state.tank_index(train_team) {
                    hist_train.update_sensors(&state, train_team, ti);
                    let b_topo = analyze_goal_lane_topology(&state, train_team);
                    let boot_obs = extract_observation(
                        &state,
                        train_team,
                        ti,
                        &hist_train,
                        &b_topo,
                        noise,
                        &mut rng,
                    );
                    next_value = mlp_forward::<OBS_DIM, VALUE_H, 1>(&boot_obs, value_w).out[0];
                }
            }

            let mut gae = 0.0;
            for idx in (start_idx..end_idx).rev() {
                let non_terminal = if idx + 1 == end_idx {
                    if state.last_goal.is_some() { 0.0 } else { 1.0 }
                } else if all_trans[idx].done {
                    0.0
                } else {
                    1.0
                };
                let v_next = if idx + 1 == end_idx {
                    next_value
                } else {
                    all_trans[idx + 1].value
                };
                let delta =
                    all_trans[idx].reward + gamma * v_next * non_terminal - all_trans[idx].value;
                gae = delta + gamma * gae_lambda * non_terminal * gae;
                all_trans[idx].advantage = gae;
                all_trans[idx].ret = gae + all_trans[idx].value;
            }
        }
    }

    (all_trans, stats)
}

// ======================= EVALUATION & BUNDLE EXPORT =======================

#[derive(Clone, Copy, Debug)]
struct EvalSummary {
    blocker_clinch_rate: f64,
    canon_win_rate: f64,
    canon_goals_for: i32,
    canon_goals_against: i32,
    ood_win_rate: f64,
    ood_goals_for: i32,
    ood_goals_against: i32,
    solo_conversion_rate: f64,
    motor_duty_pct: f64,
    collisions_per_match: f64,
    composite_score: f64,
}

#[derive(Clone, Copy)]
enum EvalController<'a> {
    Hierarchical(&'a [f32]),
    ShadowGoalie,
    FastChaser,
    Idle,
}

fn play_eval_match(
    cfg: ArenaConfig,
    init_ball: Option<Vec2>,
    init_red: Option<(Vec2, f64)>,
    init_blue: Option<(Vec2, f64)>,
    red_ctrl: EvalController<'_>,
    blue_ctrl: EvalController<'_>,
    frames: usize,
) -> GameState {
    let mut state = GameState::new(cfg);
    if let Some(bp) = init_ball {
        state.ball.position = bp;
    }
    if let Some((rp, ra)) = init_red {
        if let Some(ri) = state.tank_index(Team::Red) {
            state.tanks[ri].position = rp;
            state.tanks[ri].angle = ra;
        }
    }
    if let Some((bp, ba)) = init_blue {
        if let Some(bi) = state.tank_index(Team::Blue) {
            state.tanks[bi].position = bp;
            state.tanks[bi].angle = ba;
        }
    }

    let mut hist_r = TankHistory::default();
    let mut hist_b = TankHistory::default();
    let mut mem_r = MpcMemory::default();
    let mut mem_b = MpcMemory::default();
    let mut cmd_r = CMD_STOP;
    let mut cmd_b = CMD_STOP;
    let mut dummy_rng = Rng::new(1);

    for f in 0..frames {
        if f % FRAMES_PER_DECISION == 0 {
            let prev_rp = state
                .tank_index(Team::Red)
                .map(|i| (state.tanks[i].position, state.tanks[i].angle));
            let prev_bp = state
                .tank_index(Team::Blue)
                .map(|i| (state.tanks[i].position, state.tanks[i].angle));

            let act_r = if let Some(ri) = state.tank_index(Team::Red) {
                hist_r.update_sensors(&state, Team::Red, ri);
                match red_ctrl {
                    EvalController::Idle => ACT_STOP,
                    EvalController::ShadowGoalie => {
                        active_shadow_goalie_opponent(&state, Team::Red, ri)
                    }
                    EvalController::FastChaser => {
                        fast_se2_opponent(&state, Team::Red, ri, mem_r.last_action)
                    }
                    EvalController::Hierarchical(w) => {
                        let topo = analyze_goal_lane_topology(&state, Team::Red);
                        let obs = extract_observation(
                            &state,
                            Team::Red,
                            ri,
                            &hist_r,
                            &topo,
                            ObsNoise::ZERO,
                            &mut dummy_rng,
                        );
                        let raw = mlp_forward::<OBS_DIM, ACTOR_H, TACTIC_DIM>(&obs, w).out;
                        let eff = apply_tactical_priors(
                            &state,
                            Team::Red,
                            ri,
                            &topo,
                            &raw,
                            &hist_r,
                            &mem_r,
                        );
                        let tac = argmax_tactic(&eff);
                        record_tactic_commitment(tac, &mut mem_r);
                        let fric = hist_r.effective_friction(&state);
                        execute_tactical_mpc(&state, Team::Red, ri, tac, &topo, fric, &mut mem_r)
                    }
                }
            } else {
                ACT_STOP
            };

            let act_b = if let Some(bi) = state.tank_index(Team::Blue) {
                hist_b.update_sensors(&state, Team::Blue, bi);
                match blue_ctrl {
                    EvalController::Idle => ACT_STOP,
                    EvalController::ShadowGoalie => {
                        active_shadow_goalie_opponent(&state, Team::Blue, bi)
                    }
                    EvalController::FastChaser => {
                        fast_se2_opponent(&state, Team::Blue, bi, mem_b.last_action)
                    }
                    EvalController::Hierarchical(w) => {
                        let topo = analyze_goal_lane_topology(&state, Team::Blue);
                        let obs = extract_observation(
                            &state,
                            Team::Blue,
                            bi,
                            &hist_b,
                            &topo,
                            ObsNoise::ZERO,
                            &mut dummy_rng,
                        );
                        let raw = mlp_forward::<OBS_DIM, ACTOR_H, TACTIC_DIM>(&obs, w).out;
                        let eff = apply_tactical_priors(
                            &state,
                            Team::Blue,
                            bi,
                            &topo,
                            &raw,
                            &hist_b,
                            &mem_b,
                        );
                        let tac = argmax_tactic(&eff);
                        record_tactic_commitment(tac, &mut mem_b);
                        let fric = hist_b.effective_friction(&state);
                        execute_tactical_mpc(&state, Team::Blue, bi, tac, &topo, fric, &mut mem_b)
                    }
                }
            } else {
                ACT_STOP
            };

            mem_r.last_action = act_r;
            mem_b.last_action = act_b;
            cmd_r = action_to_cmd(act_r);
            cmd_b = action_to_cmd(act_b);

            if let Some((rp, ra)) = prev_rp {
                hist_r.advance(&state, rp, ra, act_r);
            }
            if let Some((bp, ba)) = prev_bp {
                hist_b.advance(&state, bp, ba, act_b);
            }
        }

        step_game(&mut state, cmd_r, cmd_b, FIXED_DT);
        if state.last_goal.is_some() {
            hist_r.reset_after_kickoff();
            hist_b.reset_after_kickoff();
            mem_r = MpcMemory::default();
            mem_b = MpcMemory::default();
        }
    }
    state
}

fn evaluate_actor(actor_w: &[f32], base_cfg: ArenaConfig, threads: usize) -> EvalSummary {
    let blocker_scenarios = 20usize;
    let canon_scenarios = 16usize;
    let ood_scenarios = 16usize;
    let solo_scenarios = 24usize;
    let match_frames = PHYSICS_HZ * 20;

    let actor_arc = actor_w.to_vec();
    let total_jobs = blocker_scenarios + canon_scenarios + ood_scenarios + solo_scenarios;
    let chunk = (total_jobs + threads - 1) / threads;
    let mut handles = Vec::new();

    for tid in 0..threads {
        let start = tid * chunk;
        let end = ((tid + 1) * chunk).min(total_jobs);
        if start >= end {
            continue;
        }
        let w = actor_arc.clone();
        handles.push(thread::spawn(move || {
            let mut b_conv = 0usize;
            let mut c_pts = 0.0;
            let mut c_gf = 0;
            let mut c_ga = 0;
            let mut o_pts = 0.0;
            let mut o_gf = 0;
            let mut o_ga = 0;
            let mut s_conv = 0usize;
            let mut duty_sum = 0.0;
            let mut duty_cnt = 0usize;
            let mut col_sum = 0u32;
            let mut match_cnt = 0usize;

            for job in start..end {
                if job < blocker_scenarios {
                    // Fully parameterized stationary kickoff, goal-line goalie & fork-clinch benchmark!
                    let cfg = base_cfg;
                    let fl = cfg.field_length;
                    let fw = cfg.field_width;
                    let cy_l = cfg.left_goal.center_y;
                    let cy_r = cfg.right_goal.center_y;
                    let is_blue = job % 2 == 1;
                    let kind = (job / 2) % 5;
                    let opp_ctrl = if kind == 4 {
                        EvalController::ShadowGoalie
                    } else {
                        EvalController::Idle
                    };
                    let eval_secs = if kind == 4 { 20 } else { 16 };
                    let (ball, r_pose, b_pose) = match (is_blue, kind) {
                        (true, 0) | (false, 0) | (true, 4) | (false, 4) => (None, None, None),
                        (true, 1) => (
                            Some(Vec2 { x: fl * 0.48, y: cy_l }),
                            Some((Vec2 { x: 52.0, y: cy_l }, 0.0)),
                            None,
                        ),
                        (false, 1) => (
                            Some(Vec2 { x: fl * 0.52, y: cy_r }),
                            None,
                            Some((Vec2 { x: fl - 52.0, y: cy_r }, std::f64::consts::PI)),
                        ),
                        (true, 2) => (
                            // Deadlocked fork-to-fork sandwich clinch
                            Some(Vec2 { x: 118.0, y: cy_l - 5.0 }),
                            Some((Vec2 { x: 44.0, y: cy_l - 4.0 }, 0.0)),
                            Some((Vec2 { x: 190.0, y: cy_l - 3.0 }, std::f64::consts::PI)),
                        ),
                        (false, 2) => (
                            Some(Vec2 { x: fl - 118.0, y: cy_r + 5.0 }),
                            Some((Vec2 { x: fl - 190.0, y: cy_r + 3.0 }, 0.0)),
                            Some((Vec2 { x: fl - 44.0, y: cy_r + 4.0 }, std::f64::consts::PI)),
                        ),
                        (true, _) => (
                            Some(Vec2 { x: fl * 0.46, y: cy_l - fw * 0.06 }),
                            Some((Vec2 { x: fl * 0.19, y: cy_l - fw * 0.03 }, 0.0)),
                            None,
                        ),
                        (false, _) => (
                            Some(Vec2 { x: fl * 0.54, y: cy_r + fw * 0.06 }),
                            None,
                            Some((Vec2 { x: fl * 0.81, y: cy_r + fw * 0.03 }, std::f64::consts::PI)),
                        ),
                    };
                    let res = if is_blue {
                        play_eval_match(
                            cfg,
                            ball,
                            r_pose,
                            b_pose,
                            opp_ctrl,
                            EvalController::Hierarchical(&w),
                            PHYSICS_HZ * eval_secs,
                        )
                    } else {
                        play_eval_match(
                            cfg,
                            ball,
                            r_pose,
                            b_pose,
                            EvalController::Hierarchical(&w),
                            opp_ctrl,
                            PHYSICS_HZ * eval_secs,
                        )
                    };
                    let scored = if is_blue { res.score_blue } else { res.score_red };
                    if scored >= 1 {
                        b_conv += 1;
                    }
                } else if job < blocker_scenarios + canon_scenarios {
                    let idx = job - blocker_scenarios;
                    let mut rng = Rng::new(100_000 + idx as u64 * 131);
                    let cfg = base_cfg;
                    let fl = cfg.field_length;
                    let fw = cfg.field_width;
                    let ball = Vec2 {
                        x: fl * 0.5 + rng.range(-fl * 0.15, fl * 0.15),
                        y: fw * 0.5 + rng.range(-fw * 0.36, fw * 0.36),
                    };
                    let res_a = play_eval_match(
                        cfg,
                        Some(ball),
                        None,
                        None,
                        EvalController::Hierarchical(&w),
                        EvalController::FastChaser,
                        match_frames,
                    );
                    c_gf += res_a.score_red;
                    c_ga += res_a.score_blue;
                    c_pts += if res_a.score_red > res_a.score_blue {
                        1.0
                    } else if res_a.score_red == res_a.score_blue {
                        0.5
                    } else {
                        0.0
                    };
                    duty_sum += res_a.tanks[0].telemetry.active_motor_seconds / res_a.time.max(0.1);
                    duty_cnt += 1;
                    col_sum += res_a.tanks[0].telemetry.opponent_collisions;
                    match_cnt += 1;

                    let m_ball = Vec2 {
                        x: cfg.field_length - ball.x,
                        y: cfg.field_width - ball.y,
                    };
                    let res_b = play_eval_match(
                        cfg,
                        Some(m_ball),
                        None,
                        None,
                        EvalController::FastChaser,
                        EvalController::Hierarchical(&w),
                        match_frames,
                    );
                    c_gf += res_b.score_blue;
                    c_ga += res_b.score_red;
                    c_pts += if res_b.score_blue > res_b.score_red {
                        1.0
                    } else if res_b.score_blue == res_b.score_red {
                        0.5
                    } else {
                        0.0
                    };
                    duty_sum += res_b.tanks[1].telemetry.active_motor_seconds / res_b.time.max(0.1);
                    duty_cnt += 1;
                    col_sum += res_b.tanks[1].telemetry.opponent_collisions;
                    match_cnt += 1;
                } else if job < blocker_scenarios + canon_scenarios + ood_scenarios {
                    let idx = job - blocker_scenarios - canon_scenarios;
                    let mut rng = Rng::new(500_000 + idx as u64 * 257);
                    let cfg = sample_randomized_arena(&mut rng, &base_cfg, false);
                    let res_a = play_eval_match(
                        cfg,
                        None,
                        None,
                        None,
                        EvalController::Hierarchical(&w),
                        EvalController::FastChaser,
                        match_frames,
                    );
                    o_gf += res_a.score_red;
                    o_ga += res_a.score_blue;
                    o_pts += if res_a.score_red > res_a.score_blue {
                        1.0
                    } else if res_a.score_red == res_a.score_blue {
                        0.5
                    } else {
                        0.0
                    };
                    duty_sum += res_a.tanks[0].telemetry.active_motor_seconds / res_a.time.max(0.1);
                    duty_cnt += 1;
                    col_sum += res_a.tanks[0].telemetry.opponent_collisions;
                    match_cnt += 1;

                    let res_b = play_eval_match(
                        cfg,
                        None,
                        None,
                        None,
                        EvalController::FastChaser,
                        EvalController::Hierarchical(&w),
                        match_frames,
                    );
                    o_gf += res_b.score_blue;
                    o_ga += res_b.score_red;
                    o_pts += if res_b.score_blue > res_b.score_red {
                        1.0
                    } else if res_b.score_blue == res_b.score_red {
                        0.5
                    } else {
                        0.0
                    };
                    duty_sum += res_b.tanks[1].telemetry.active_motor_seconds / res_b.time.max(0.1);
                    duty_cnt += 1;
                    col_sum += res_b.tanks[1].telemetry.opponent_collisions;
                    match_cnt += 1;
                } else {
                    let idx = job - blocker_scenarios - canon_scenarios - ood_scenarios;
                    let mut rng = Rng::new(900_000 + idx as u64 * 389);
                    let cfg = sample_randomized_arena(&mut rng, &base_cfg, true);
                    let mut state = GameState::new(cfg);
                    let mut dummy_hist = TankHistory::default();
                    setup_curriculum_scenario(
                        &mut state,
                        Team::Red,
                        OpponentKind::SoloAbsent,
                        &mut dummy_hist,
                        &mut rng,
                    );
                    let b_pos = state.ball.position;
                    let r_pose = (state.tanks[0].position, state.tanks[0].angle);
                    let res = play_eval_match(
                        cfg,
                        Some(b_pos),
                        Some(r_pose),
                        None,
                        EvalController::Hierarchical(&w),
                        EvalController::Idle,
                        PHYSICS_HZ * 18,
                    );
                    if res.score_red >= 1 {
                        s_conv += 1;
                    }
                }
            }
            (
                b_conv, c_pts, c_gf, c_ga, o_pts, o_gf, o_ga, s_conv, duty_sum, duty_cnt, col_sum,
                match_cnt,
            )
        }));
    }

    let mut b_conv = 0usize;
    let mut c_pts = 0.0;
    let mut c_gf = 0;
    let mut c_ga = 0;
    let mut o_pts = 0.0;
    let mut o_gf = 0;
    let mut o_ga = 0;
    let mut s_conv = 0usize;
    let mut duty_sum = 0.0;
    let mut duty_cnt = 0usize;
    let mut col_sum = 0u32;
    let mut match_cnt = 0usize;

    for h in handles {
        let r = h.join().unwrap();
        b_conv += r.0;
        c_pts += r.1;
        c_gf += r.2;
        c_ga += r.3;
        o_pts += r.4;
        o_gf += r.5;
        o_ga += r.6;
        s_conv += r.7;
        duty_sum += r.8;
        duty_cnt += r.9;
        col_sum += r.10;
        match_cnt += r.11;
    }

    let blocker_rate = (b_conv as f64) / (blocker_scenarios as f64);
    let canon_win = c_pts / ((canon_scenarios * 2) as f64);
    let ood_win = o_pts / ((ood_scenarios * 2) as f64);
    let solo_rate = (s_conv as f64) / (solo_scenarios as f64);
    let duty_pct = (duty_sum / (duty_cnt.max(1) as f64)) * 100.0;
    let cols_per_match = (col_sum as f64) / (match_cnt.max(1) as f64);
    let goal_diff_bonus = ((c_gf - c_ga + o_gf - o_ga) as f64) * 0.0018;
    let collision_pen = (cols_per_match * 0.0010).min(0.08);
    let composite = 0.28 * blocker_rate
        + 0.30 * canon_win
        + 0.24 * ood_win
        + 0.18 * solo_rate
        + goal_diff_bonus
        - collision_pen;

    EvalSummary {
        blocker_clinch_rate: blocker_rate,
        canon_win_rate: canon_win,
        canon_goals_for: c_gf,
        canon_goals_against: c_ga,
        ood_win_rate: ood_win,
        ood_goals_for: o_gf,
        ood_goals_against: o_ga,
        solo_conversion_rate: solo_rate,
        motor_duty_pct: duty_pct,
        collisions_per_match: cols_per_match,
        composite_score: composite,
    }
}

fn write_bundled_ts(
    path: &Path,
    actor_weights: &[f32],
    base_cfg: &ArenaConfig,
    summary: &EvalSummary,
    iterations: usize,
) {
    let mut s = String::with_capacity(actor_weights.len() * 10 + 1200);
    s.push_str("/**\n");
    s.push_str(
        " * Auto-generated Tier-1 Macro-Tactical Residual Policy Weights (64 -> 128 -> 128 (+skip) -> 6).\n",
    );
    s.push_str(
        " * Trained via Semi-MDP Hierarchical PPO over Geodesic Flanking + SE(2) Physics-Rollout MPC.\n",
    );
    s.push_str(" */\n");
    s.push_str("export const BUNDLED_POLICY_META = {\n");
    s.push_str(&format!("  version: 'hierarchical-tactical-mpc-ppo-iter-{}',\n", iterations));
    s.push_str("  actorArchitecture: [64, 128, 128, 6] as const,\n");
    s.push_str(&format!(
        "  canonicalArenaMm: [{}, {}] as const,\n",
        base_cfg.field_length.round() as i32,
        base_cfg.field_width.round() as i32
    ));
    s.push_str(&format!(
        "  canonicalGoalWidthMm: {},\n",
        base_cfg.left_goal.width.round() as i32
    ));
    s.push_str(&format!(
        "  blockerAndClinchConversionRate: {:.4},\n",
        summary.blocker_clinch_rate
    ));
    s.push_str(&format!("  plush1v1WinRate: {:.4},\n", summary.canon_win_rate));
    s.push_str(&format!("  multiFriction1v1WinRate: {:.4},\n", summary.ood_win_rate));
    s.push_str(&format!("  soloConversionRate: {:.4}\n", summary.solo_conversion_rate));
    s.push_str("};\n\n");

    s.push_str("export const BUNDLED_NEURAL_WEIGHTS: readonly number[] = [\n  ");
    for (i, &w) in actor_weights.iter().enumerate() {
        if i > 0 {
            if i % 10 == 0 {
                s.push_str(",\n  ");
            } else {
                s.push_str(", ");
            }
        }
        s.push_str(&format!("{:.6}", w));
    }
    s.push_str("\n];\n");

    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(path, s).expect("failed to write bundledWeights.ts");
}

fn write_report_json(
    path: &Path,
    base_cfg: &ArenaConfig,
    summary: &EvalSummary,
    iterations: usize,
    elapsed_s: f64,
) {
    let json = format!(
        "{{\n  \"architecture\": \"3-tier-hierarchical-tactical-rl-geodesic-se2-mpc\",\n  \"actorLayers\": [64, 128, 128, 6],\n  \"canonicalArenaMm\": [{}, {}],\n  \"canonicalGoalWidthMm\": {},\n  \"iterations\": {},\n  \"elapsedSeconds\": {:.2},\n  \"blockerAndClinchConversionRate\": {:.4},\n  \"plush1v1WinRate\": {:.4},\n  \"plush1v1Goals\": [{}, {}],\n  \"multiFriction1v1WinRate\": {:.4},\n  \"multiFriction1v1Goals\": [{}, {}],\n  \"soloConversionRate\": {:.4},\n  \"motorDutyPct\": {:.2},\n  \"collisionsPerMatch\": {:.2},\n  \"compositeScore\": {:.4}\n}}\n",
        base_cfg.field_length.round() as i32,
        base_cfg.field_width.round() as i32,
        base_cfg.left_goal.width.round() as i32,
        iterations,
        elapsed_s,
        summary.blocker_clinch_rate,
        summary.canon_win_rate,
        summary.canon_goals_for,
        summary.canon_goals_against,
        summary.ood_win_rate,
        summary.ood_goals_for,
        summary.ood_goals_against,
        summary.solo_conversion_rate,
        summary.motor_duty_pct,
        summary.collisions_per_match,
        summary.composite_score
    );
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(path, json).expect("failed to write report json");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut base_cfg = ArenaConfig::default();
    let mut iterations = 54usize;
    let mut episodes_per_iter = 72usize;
    let mut max_frames = PHYSICS_HZ * 22;
    let ppo_epochs = 4usize;
    let batch_size = 512usize;
    let mut actor_lr = 3.5e-4_f64;
    let value_lr = 9.0e-4_f64;
    let entropy_coef = 0.015_f64;
    let mut seed = 20261229u64;
    let mut out_ts = String::from("src/ai/bundledWeights.ts");
    let mut out_report = String::from("training-runs/ppo-report.json");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--field-length" => {
                base_cfg.field_length = args[i + 1].parse::<f64>().unwrap().clamp(360.0, 3000.0);
                i += 2;
            }
            "--field-width" => {
                let fw = args[i + 1].parse::<f64>().unwrap().clamp(260.0, 2200.0);
                base_cfg.field_width = fw;
                base_cfg.left_goal.center_y = fw * 0.5;
                base_cfg.right_goal.center_y = fw * 0.5;
                i += 2;
            }
            "--goal-width" => {
                let gw = args[i + 1]
                    .parse::<f64>()
                    .unwrap()
                    .clamp(64.0, base_cfg.field_width - 30.0);
                base_cfg.left_goal.width = gw;
                base_cfg.right_goal.width = gw;
                i += 2;
            }
            "--iterations" => {
                iterations = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--episodes" => {
                episodes_per_iter = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--frames" => {
                max_frames = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--actor-lr" => {
                actor_lr = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--seed" => {
                seed = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--out-ts" => {
                out_ts = args[i + 1].clone();
                i += 2;
            }
            "--out-report" => {
                out_report = args[i + 1].clone();
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    base_cfg.left_goal.width = base_cfg.left_goal.width.clamp(64.0, base_cfg.field_width - 30.0);
    base_cfg.right_goal.width = base_cfg.right_goal.width.clamp(64.0, base_cfg.field_width - 30.0);
    base_cfg.left_goal.center_y = base_cfg.field_width * 0.5;
    base_cfg.right_goal.center_y = base_cfg.field_width * 0.5;

    let threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let started = Instant::now();
    println!(
        "=== 3-Tier Hierarchical Macro-Tactical PPO Trainer ({}x{} mm, goal {} mm | {} threads, {} iters, {} eps/iter) ===",
        base_cfg.field_length.round() as i32,
        base_cfg.field_width.round() as i32,
        base_cfg.left_goal.width.round() as i32,
        threads,
        iterations,
        episodes_per_iter
    );
    let _ = io::stdout().flush();

    let mut rng = Rng::new(seed);
    let mut actor_w = seed_tactical_actor(&mut rng);
    let mut value_w = mlp_init(OBS_DIM, VALUE_H, 1, &mut rng, 0.05);
    let seed_anchor_w = actor_w.clone();

    let mut best_actor_w = actor_w.clone();
    let mut best_eval = evaluate_actor(&actor_w, base_cfg, threads);
    let mut best_iter = 0usize;
    write_bundled_ts(
        Path::new(&out_ts),
        &best_actor_w,
        &base_cfg,
        &best_eval,
        best_iter,
    );
    println!(
        "[Eval iter   0] Blocker/Clinch: {:5.1}% | Plush 1v1: {:5.1}% ({:2}-{:2}) | MultiFric: {:5.1}% ({:2}-{:2}) | Solo: {:5.1}% | Score: {:.4}",
        best_eval.blocker_clinch_rate * 100.0,
        best_eval.canon_win_rate * 100.0,
        best_eval.canon_goals_for,
        best_eval.canon_goals_against,
        best_eval.ood_win_rate * 100.0,
        best_eval.ood_goals_for,
        best_eval.ood_goals_against,
        best_eval.solo_conversion_rate * 100.0,
        best_eval.composite_score
    );
    let _ = io::stdout().flush();

    let mut league: Vec<Vec<f32>> = vec![actor_w.clone()];
    let mut actor_adam = Adam::new(ACTOR_WEIGHT_COUNT);
    let mut value_adam = Adam::new(VALUE_WEIGHT_COUNT);

    let gamma = 0.985;
    let gae_lambda = 0.95;
    let ppo_clip = 0.20;
    let value_warmup_iters = 4usize;

    for iter in 1..=iterations {
        let eps_per_thread = (episodes_per_iter + threads - 1) / threads;
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let aw = actor_w.clone();
            let vw = value_w.clone();
            let lg = league.clone();
            let b_cfg = base_cfg;
            let w_seed = seed
                .wrapping_add((iter as u64) * 1_000_003)
                .wrapping_add((tid as u64) * 97_531);
            handles.push(thread::spawn(move || {
                collect_worker_episodes(
                    &aw,
                    &vw,
                    &lg,
                    b_cfg,
                    eps_per_thread,
                    max_frames,
                    gamma,
                    gae_lambda,
                    w_seed,
                )
            }));
        }

        let mut batch = Vec::new();
        let mut tot_gf = 0;
        let mut tot_ga = 0;
        let mut blk_ep = 0;
        let mut blk_g = 0;
        let mut solo_ep = 0;
        let mut solo_g = 0;

        for h in handles {
            let (tr, st) = h.join().unwrap();
            batch.extend(tr);
            tot_gf += st.goals_for;
            tot_ga += st.goals_against;
            blk_ep += st.blocker_episodes;
            blk_g += st.blocker_goals;
            solo_ep += st.solo_episodes;
            solo_g += st.solo_goals;
        }

        let n_samples = batch.len().max(1) as f64;
        let mean_adv = batch.iter().map(|t| t.advantage).sum::<f64>() / n_samples;
        let var_adv = batch
            .iter()
            .map(|t| {
                let d = t.advantage - mean_adv;
                d * d
            })
            .sum::<f64>()
            / n_samples;
        let std_adv = var_adv.sqrt().max(1e-6);
        for t in &mut batch {
            t.advantage = clamp((t.advantage - mean_adv) / std_adv, -4.0, 4.0);
        }

        let progress = (iter as f64) / (iterations as f64);
        let cur_actor_lr = if iter <= value_warmup_iters {
            0.0
        } else {
            actor_lr * (1.0 - 0.65 * progress)
        };
        let cur_value_lr = value_lr * (1.0 - 0.50 * progress);
        let cur_ent = entropy_coef * (1.0 - 0.55 * progress);

        let mut order: Vec<usize> = (0..batch.len()).collect();
        let epochs = if iter <= value_warmup_iters { 6 } else { ppo_epochs };

        for _ in 0..epochs {
            for k in (1..order.len()).rev() {
                let j = rng.usize(k + 1);
                order.swap(k, j);
            }

            for mb in order.chunks(batch_size) {
                let inv_mb = 1.0 / (mb.len() as f64);
                let sub_len = (mb.len() + threads - 1) / threads;
                let aw_ref: &[f32] = &actor_w;
                let vw_ref: &[f32] = &value_w;
                let batch_ref = &batch;

                let partials: Vec<(Vec<f32>, Vec<f32>, f64)> = thread::scope(|s| {
                    let mut hs = Vec::new();
                    for sub in mb.chunks(sub_len.max(1)) {
                        hs.push(s.spawn(move || {
                            let mut ag = vec![0.0_f32; ACTOR_WEIGHT_COUNT];
                            let mut vg = vec![0.0_f32; VALUE_WEIGHT_COUNT];
                            let mut kl = 0.0;

                            for &idx in sub {
                                let tr = &batch_ref[idx];
                                let v_fwd = mlp_forward::<OBS_DIM, VALUE_H, 1>(&tr.obs, vw_ref);
                                let v_err = v_fwd.out[0] - tr.ret;
                                let d_v = clamp(v_err, -5.0, 5.0) * inv_mb;
                                mlp_backward::<OBS_DIM, VALUE_H, 1>(
                                    &tr.obs,
                                    &v_fwd,
                                    vw_ref,
                                    &[d_v],
                                    &mut vg,
                                );

                                if cur_actor_lr > 0.0 {
                                    let a_fwd =
                                        mlp_forward::<OBS_DIM, ACTOR_H, TACTIC_DIM>(&tr.obs, aw_ref);
                                    let mut eff_logits = [0.0; TACTIC_DIM];
                                    for k in 0..TACTIC_DIM {
                                        eff_logits[k] = a_fwd.out[k] + tr.prior_bias[k];
                                    }
                                    let probs = softmax(&eff_logits);
                                    let log_p = probs[tr.action].max(1e-12).ln();
                                    let ratio = (log_p - tr.old_log_prob).exp();
                                    kl += (tr.old_log_prob - log_p) * inv_mb;

                                    let adv = tr.advantage;
                                    let is_clipped = (adv > 0.0 && ratio > 1.0 + ppo_clip)
                                        || (adv < 0.0 && ratio < 1.0 - ppo_clip);

                                    let mut d_logits = [0.0; TACTIC_DIM];
                                    if !is_clipped {
                                        let coeff = -ratio * adv * inv_mb;
                                        for k in 0..TACTIC_DIM {
                                            let ind = if k == tr.action { 1.0 } else { 0.0 };
                                            d_logits[k] += coeff * (ind - probs[k]);
                                        }
                                    }

                                    let mut ent = 0.0;
                                    let mut log_probs = [0.0; TACTIC_DIM];
                                    for k in 0..TACTIC_DIM {
                                        let lp = probs[k].max(1e-12).ln();
                                        log_probs[k] = lp;
                                        ent -= probs[k] * lp;
                                    }
                                    for k in 0..TACTIC_DIM {
                                        d_logits[k] +=
                                            cur_ent * inv_mb * probs[k] * (log_probs[k] + ent);
                                    }

                                    mlp_backward::<OBS_DIM, ACTOR_H, TACTIC_DIM>(
                                        &tr.obs,
                                        &a_fwd,
                                        aw_ref,
                                        &d_logits,
                                        &mut ag,
                                    );
                                }
                            }
                            (ag, vg, kl)
                        }));
                    }
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });

                let mut a_grad = vec![0.0_f32; ACTOR_WEIGHT_COUNT];
                let mut v_grad = vec![0.0_f32; VALUE_WEIGHT_COUNT];
                let mut approx_kl = 0.0;
                for (ag, vg, kl) in partials {
                    approx_kl += kl;
                    for k in 0..VALUE_WEIGHT_COUNT {
                        v_grad[k] += vg[k];
                    }
                    if cur_actor_lr > 0.0 {
                        for k in 0..ACTOR_WEIGHT_COUNT {
                            a_grad[k] += ag[k];
                        }
                    }
                }

                value_adam.step(&mut value_w, &v_grad, cur_value_lr, 1e-5, 0.8);
                if cur_actor_lr > 0.0 {
                    let anchor_pull = 1.5e-5_f32;
                    for k in 0..ACTOR_WEIGHT_COUNT {
                        a_grad[k] += anchor_pull * (actor_w[k] - seed_anchor_w[k]);
                    }
                    actor_adam.step(&mut actor_w, &a_grad, cur_actor_lr, 1e-5, 0.5);
                    if approx_kl > 0.035 {
                        break;
                    }
                }
            }
        }

        if iter % 9 == 0 || iter == iterations {
            let ev = evaluate_actor(&actor_w, base_cfg, threads);
            let improved = ev.composite_score > best_eval.composite_score + 0.0005;
            if improved {
                best_eval = ev;
                best_actor_w = actor_w.clone();
                best_iter = iter;
                league.push(actor_w.clone());
                if league.len() > 8 {
                    league.remove(1);
                }
                write_bundled_ts(
                    Path::new(&out_ts),
                    &best_actor_w,
                    &base_cfg,
                    &best_eval,
                    best_iter,
                );
                write_report_json(
                    Path::new(&out_report),
                    &base_cfg,
                    &best_eval,
                    best_iter,
                    started.elapsed().as_secs_f64(),
                );
            }
            println!(
                "[Eval iter {:3}] Blk/Clinch: {:5.1}% | Plush 1v1: {:5.1}% ({:2}-{:2}) | MultiFric: {:5.1}% ({:2}-{:2}) | Solo: {:5.1}% | Score: {:.4}{} | Roll GF-GA {}-{}, Blk {}/{}, Solo {}/{}",
                iter,
                ev.blocker_clinch_rate * 100.0,
                ev.canon_win_rate * 100.0,
                ev.canon_goals_for,
                ev.canon_goals_against,
                ev.ood_win_rate * 100.0,
                ev.ood_goals_for,
                ev.ood_goals_against,
                ev.solo_conversion_rate * 100.0,
                ev.composite_score,
                if improved { " ★" } else { "" },
                tot_gf,
                tot_ga,
                blk_g,
                blk_ep,
                solo_g,
                solo_ep
            );
            let _ = io::stdout().flush();
        }
    }

    let elapsed = started.elapsed().as_secs_f64();
    write_bundled_ts(
        Path::new(&out_ts),
        &best_actor_w,
        &base_cfg,
        &best_eval,
        best_iter,
    );
    write_report_json(Path::new(&out_report), &base_cfg, &best_eval, best_iter, elapsed);
    println!(
        "\n=== Hierarchical Macro-Tactical PPO Training Complete in {:.1}s (Best iter {}) ===",
        elapsed, best_iter
    );
}
