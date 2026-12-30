export const TEAM_SIZE = 1;

export type Team = 'red' | 'blue';

export type Vec2 = {
  x: number;
  y: number;
};

export type GoalSpec = {
  /** Center Y coordinate in mm from the top wall (0..fieldWidth). */
  centerY: number;
  /** Opening width between goalposts in mm. */
  width: number;
  /** Visual pocket depth outside the goal line in mm. */
  depth: number;
};

/**
 * Exact 2D top-down millimeter dimensions extracted from
 * `E:\tank\model\claw\soccer_fork_assembly.blend` (and linked `E:\tank\model\坦克.blend`).
 *
 * Local frame convention (`angle = 0` faces `+X` in world coordinates):
 * - `+localX`: forward toward the green parabolic soccer fork (`足球叉`)
 * - `+localY`: rightward toward the right track (`履带_右`), `-localY` toward left track (`履带_左`)
 * - `(0, 0)`: chassis & track axle midpoint (`车身` center, wheel axles at `localX = ±26.0 mm`)
 */
export const REFERENCE_TANK_GEOMETRY = {
  bodyRearX: -43.719,
  bodyFrontX: 42.484,
  bodyHalfWidth: 41.577,
  lidRearX: -43.719,
  lidFrontX: 39.435,
  lidHalfWidth: 41.577,
  markerCenterX: -2.142,
  markerEdge: 50.0,
  trackRearX: -42.484,
  trackFrontX: 42.484,
  trackInnerY: 34.415,
  trackOuterY: 41.577,
  trackGauge: 75.992,
  bracketRearX: 35.021,
  bracketFrontX: 46.8,
  bracketHalfWidth: 28.73,
  forkBaseRearX: 40.8,
  forkBaseHalfWidth: 25.0,
  forkPocketCenterX: 51.6,
  forkParabolaA: 0.01496,
  forkTipFrontX: 73.6,
  forkTipCrestY: 39.225,
  forkTipOuterX: 71.8,
  forkHalfWidth: 41.0,
  /** Main chassis + deck/tracks envelope length (mm): 42.484 - (-43.719) = 86.203 */
  chassisLength: 86.203,
  /** Main chassis + deck/tracks width (mm): 2 * 41.577 = 83.154 */
  chassisWidth: 83.154,
  /** Overall length including soccer fork tips (mm): 73.600 - (-43.719) = 117.319 */
  totalLength: 117.319,
  /** Bounding circle radius from origin (0, 0) to fork tip crest (mm): hypot(73.6, 39.225) */
  boundingRadius: Math.hypot(73.6, 39.225)
} as const;

/**
 * Ten strictly-convex polygons decomposing the 3D tank + front bracket + parabolic crescent
 * soccer fork (`足球叉`) in local coordinates (mm).
 *
 * Winding invariant: consecutive edges turn positively (`e_i.x * e_{i+1}.y - e_i.y * e_{i+1}.x > 0`),
 * so `(edgeY, -edgeX)` is always the outward-pointing normal required by the SAT solver.
 */
export const REFERENCE_TANK_CONVEX_PARTS: readonly (readonly Vec2[])[] = [
  // 0: Main chassis + roof deck/lid + tracks envelope (86.203 x 83.154 mm)
  [
    { x: -43.719, y: -41.577 },
    { x: 42.484, y: -41.577 },
    { x: 42.484, y: 41.577 },
    { x: -43.719, y: 41.577 }
  ],
  // 1: Front mounting bracket shoulders (前支架)
  [
    { x: 42.484, y: -28.73 },
    { x: 46.8, y: -28.73 },
    { x: 46.8, y: 28.73 },
    { x: 42.484, y: 28.73 }
  ],
  // 2: Soccer fork solid base left-inner (y in [-13, 0], front face on parabola 51.6 + 0.01496*y^2)
  [
    { x: 42.484, y: -13.0 },
    { x: 54.128, y: -13.0 },
    { x: 51.6, y: 0.0 },
    { x: 42.484, y: 0.0 }
  ],
  // 3: Soccer fork solid base right-inner (y in [0, 13])
  [
    { x: 42.484, y: 0.0 },
    { x: 51.6, y: 0.0 },
    { x: 54.128, y: 13.0 },
    { x: 42.484, y: 13.0 }
  ],
  // 4: Soccer fork solid shoulder left (y in [-25, -13])
  [
    { x: 42.484, y: -25.0 },
    { x: 60.95, y: -25.0 },
    { x: 54.128, y: -13.0 },
    { x: 42.484, y: -13.0 }
  ],
  // 5: Soccer fork solid shoulder right (y in [13, 25])
  [
    { x: 42.484, y: 13.0 },
    { x: 54.128, y: 13.0 },
    { x: 60.95, y: 25.0 },
    { x: 42.484, y: 25.0 }
  ],
  // 6: Crescent wing mid-blade left (y in [-33, -25])
  [
    { x: 56.2, y: -25.0 },
    { x: 62.95, y: -33.0 },
    { x: 67.9, y: -33.0 },
    { x: 60.95, y: -25.0 }
  ],
  // 7: Crescent wing mid-blade right (y in [25, 33])
  [
    { x: 56.2, y: 25.0 },
    { x: 60.95, y: 25.0 },
    { x: 67.9, y: 33.0 },
    { x: 62.95, y: 33.0 }
  ],
  // 8: Crescent wing outer blade & R1.8 rounded tip left (y in [-41, -33])
  [
    { x: 62.95, y: -33.0 },
    { x: 68.95, y: -39.04 },
    { x: 71.8, y: -41.0 },
    { x: 73.6, y: -39.225 },
    { x: 67.9, y: -33.0 }
  ],
  // 9: Crescent wing outer blade & R1.8 rounded tip right (y in [33, 41])
  [
    { x: 62.95, y: 33.0 },
    { x: 67.9, y: 33.0 },
    { x: 73.6, y: 39.225 },
    { x: 71.8, y: 41.0 },
    { x: 68.95, y: 39.04 }
  ]
] as const;

/** Outer convex hull of `REFERENCE_TANK_CONVEX_PARTS` for fast arena wall containment. */
export const REFERENCE_TANK_OUTER_HULL: readonly Vec2[] = [
  { x: -43.719, y: -41.577 },
  { x: 42.484, y: -41.577 },
  { x: 71.8, y: -41.0 },
  { x: 73.6, y: -39.225 },
  { x: 73.6, y: 39.225 },
  { x: 71.8, y: 41.0 },
  { x: 42.484, y: 41.577 },
  { x: -43.719, y: 41.577 }
] as const;

/**
 * Physical kinematics & dynamics calibrated from `E:\PetTank` (`TankMotionModel.kt` +
 * `diagnostics.json` at default `PWM = 230`, ESP32-C3 + DRV8833 + dual N20 + 18650).
 */
export type VehicleConfig = {
  /** Uniform scale multiplier on the 3D reference geometry (1.0 = exact 83.154 mm model). */
  geometryScale: number;
  /** Total vehicle mass in kg (~185 g assembled with 18650 battery). */
  massKg: number;
  /** Steady-state forward translation speed in mm/s (PetTank calibrated @ PWM 230: ~58 mm/s). */
  forwardSpeed: number;
  /** Steady-state reverse translation speed in mm/s (PetTank calibrated @ PWM 230: ~52 mm/s). */
  reverseSpeed: number;
  /** Steady-state in-place pivot angular speed in rad/s (PetTank calibrated @ PWM 230: ~0.93 rad/s = 53.3 deg/s). */
  turnRate: number;
  /** Powered linear acceleration in mm/s^2 (models firmware RAMP_STEP=2/10ms soft-start). */
  linearAcceleration: number;
  /** Unpowered coasting deceleration in mm/s^2 (models PetTank ~50 ms coastMs). */
  linearDeceleration: number;
  /** Lateral track skid resistance in mm/s^2. */
  lateralGripAcceleration: number;
  /** Powered angular acceleration in rad/s^2. */
  angularAcceleration: number;
  /** Unpowered angular braking deceleration in rad/s^2. */
  angularDeceleration: number;
  /**
   * Forward offset (mm) of the effective skid-steer rotation center relative to origin (0, 0).
   * PetTank measured +15.97 mm ahead of the ArUco marker (-2.14 mm), i.e. +13.83 mm in chassis frame.
   */
  pivotForwardOffset: number;
  /** Simulated communication + vision pipeline delay in physics frames (0 for deterministic UI, randomized in RL). */
  commandLatencyFrames: number;
};

export type ArenaConfig = {
  /** Field length along X axis in mm. */
  fieldLength: number;
  /** Field width along Y axis in mm. */
  fieldWidth: number;
  /** Left goal (defended by Red, attacked by Blue) at x = 0. */
  leftGoal: GoalSpec;
  /** Right goal (defended by Blue, attacked by Red) at x = fieldLength. */
  rightGoal: GoalSpec;
  /** Soccer ball radius in mm (e.g. 20 mm = standard 40 mm table-tennis / mini ball). */
  ballRadius: number;
  /** Soccer ball mass in kg. */
  ballMassKg: number;
  /** Exponential + Coulomb rolling damping per second for the ball. */
  ballDampingPerSecond: number;
  /** Ball rolling stiction deceleration in mm/s^2 so slow balls come to a real stop. */
  ballRollingFriction: number;
  /** Ball-to-wall coefficient of restitution. */
  wallRestitution: number;
  /** Whether Red vehicle is present on the field (set false for Blue 1v0 solo). */
  redPresent: boolean;
  /** Whether Blue vehicle is present on the field (set false for Red 1v0 solo). */
  bluePresent: boolean;
  /** Red vehicle physical parameters. */
  redVehicle: VehicleConfig;
  /** Blue vehicle physical parameters. */
  blueVehicle: VehicleConfig;
};

export const DEFAULT_VEHICLE_CONFIG: VehicleConfig = {
  geometryScale: 1.0,
  massKg: 0.185,
  forwardSpeed: 180.0,
  reverseSpeed: 155.0,
  turnRate: 2.6,
  linearAcceleration: 2200.0,
  linearDeceleration: 2800.0,
  lateralGripAcceleration: 3800.0,
  angularAcceleration: 36.0,
  angularDeceleration: 44.0,
  pivotForwardOffset: 13.8,
  commandLatencyFrames: 0
};

export const DEFAULT_ARENA_CONFIG: ArenaConfig = {
  fieldLength: 900,
  fieldWidth: 600,
  leftGoal: {
    centerY: 300,
    width: 200,
    depth: 48
  },
  rightGoal: {
    centerY: 300,
    width: 200,
    depth: 48
  },
  ballRadius: 20,
  ballMassKg: 0.0027,
  ballDampingPerSecond: 1.45,
  ballRollingFriction: 115.0,
  wallRestitution: 0.68,
  redPresent: true,
  bluePresent: true,
  redVehicle: { ...DEFAULT_VEHICLE_CONFIG },
  blueVehicle: { ...DEFAULT_VEHICLE_CONFIG }
};

export type Ball = {
  position: Vec2;
  velocity: Vec2;
  radius: number;
  mass: number;
};

export type TankTelemetry = {
  /** Cumulative seconds with either motor energized. */
  activeMotorSeconds: number;
  /** Cumulative normalized motor effort-seconds: 0.5 * (|left| + |right|) * dt. */
  trackEffortSeconds: number;
  /** Number of non-trivial motor direction/action switches (penalized in RL to protect H-bridge & battery). */
  commandSwitches: number;
  /** Time spent energizing motors while stalled against a wall. */
  wallStallSeconds: number;
  /** Time spent energizing tracks while slipping against an anchored opponent or obstacle. */
  trackSlipSeconds: number;
  /** Count of frames with tank-to-tank contact (penalized in RL to prevent opponent ramming). */
  opponentCollisions: number;
  /** Cumulative relative normal speed (mm/s) across tank-to-tank impacts. */
  opponentCollisionImpulse: number;
};

export type QueuedTrackCommand = {
  leftTrack: -1 | 0 | 1;
  rightTrack: -1 | 0 | 1;
};

export type Tank = {
  id: string;
  team: Team;
  index: number;
  position: Vec2;
  velocity: Vec2;
  angle: number;
  angularVelocity: number;
  /** Main chassis length (mm), scaled by `spec.geometryScale`. */
  chassisLength: number;
  /** Main chassis width (mm), scaled by `spec.geometryScale`. */
  chassisWidth: number;
  /** Forward reach from origin (0, 0) to fork tip crest (mm). */
  forkReach: number;
  /** Rear reach from origin (0, 0) to lid rear edge (mm, positive magnitude). */
  rearReach: number;
  /** Bounding radius around origin (0, 0) covering all body & fork vertices (mm). */
  radius: number;
  /** Center-to-center track gauge (mm). */
  trackWidth: number;
  spec: VehicleConfig;
  lastAppliedCommand: QueuedTrackCommand;
  commandQueue: QueuedTrackCommand[];
  telemetry: TankTelemetry;
};

export type Score = Record<Team, number>;

export type GoalEvent = {
  team: Team;
  frame: number;
  time: number;
};

export type ArenaConfigPatch = Partial<Omit<ArenaConfig, 'leftGoal' | 'rightGoal' | 'redVehicle' | 'blueVehicle'>> & {
  leftGoal?: Partial<GoalSpec>;
  rightGoal?: Partial<GoalSpec>;
  redVehicle?: Partial<VehicleConfig>;
  blueVehicle?: Partial<VehicleConfig>;
};

export type GameState = {
  config: ArenaConfig;
  frame: number;
  time: number;
  tanks: Tank[];
  ball: Ball;
  score: Score;
  lastGoal: GoalEvent | null;
};

export function resolveArenaConfig(patch?: ArenaConfigPatch): ArenaConfig {
  const fieldLength = clampRange(patch?.fieldLength ?? DEFAULT_ARENA_CONFIG.fieldLength, 360, 3000);
  const fieldWidth = clampRange(patch?.fieldWidth ?? DEFAULT_ARENA_CONFIG.fieldWidth, 260, 2200);
  const ballRadius = clampRange(patch?.ballRadius ?? DEFAULT_ARENA_CONFIG.ballRadius, 10, 60);

  const defaultGoalCenter = fieldWidth / 2;
  const leftWidth = clampRange(
    patch?.leftGoal?.width ?? DEFAULT_ARENA_CONFIG.leftGoal.width,
    ballRadius * 2 + 24,
    fieldWidth - 30
  );
  const rightWidth = clampRange(
    patch?.rightGoal?.width ?? DEFAULT_ARENA_CONFIG.rightGoal.width,
    ballRadius * 2 + 24,
    fieldWidth - 30
  );
  const leftCenterY = clampRange(
    patch?.leftGoal?.centerY ?? defaultGoalCenter,
    leftWidth / 2 + 10,
    fieldWidth - leftWidth / 2 - 10
  );
  const rightCenterY = clampRange(
    patch?.rightGoal?.centerY ?? defaultGoalCenter,
    rightWidth / 2 + 10,
    fieldWidth - rightWidth / 2 - 10
  );

  return {
    fieldLength,
    fieldWidth,
    leftGoal: {
      centerY: leftCenterY,
      width: leftWidth,
      depth: clampRange(patch?.leftGoal?.depth ?? DEFAULT_ARENA_CONFIG.leftGoal.depth, 20, 120)
    },
    rightGoal: {
      centerY: rightCenterY,
      width: rightWidth,
      depth: clampRange(patch?.rightGoal?.depth ?? DEFAULT_ARENA_CONFIG.rightGoal.depth, 20, 120)
    },
    ballRadius,
    ballMassKg: clampRange(patch?.ballMassKg ?? DEFAULT_ARENA_CONFIG.ballMassKg, 0.001, 0.5),
    ballDampingPerSecond: clampRange(
      patch?.ballDampingPerSecond ?? DEFAULT_ARENA_CONFIG.ballDampingPerSecond,
      0.05,
      5.0
    ),
    ballRollingFriction: clampRange(
      patch?.ballRollingFriction ?? DEFAULT_ARENA_CONFIG.ballRollingFriction,
      0,
      450
    ),
    wallRestitution: clampRange(
      patch?.wallRestitution ?? DEFAULT_ARENA_CONFIG.wallRestitution,
      0.1,
      0.98
    ),
    redPresent: patch?.redPresent ?? DEFAULT_ARENA_CONFIG.redPresent,
    bluePresent: patch?.bluePresent ?? DEFAULT_ARENA_CONFIG.bluePresent,
    redVehicle: resolveVehicleConfig(patch?.redVehicle),
    blueVehicle: resolveVehicleConfig(patch?.blueVehicle)
  };
}

export function resolveVehicleConfig(patch?: Partial<VehicleConfig>): VehicleConfig {
  const base = DEFAULT_VEHICLE_CONFIG;
  return {
    geometryScale: clampRange(patch?.geometryScale ?? base.geometryScale, 0.6, 1.8),
    massKg: clampRange(patch?.massKg ?? base.massKg, 0.05, 2.0),
    forwardSpeed: clampRange(patch?.forwardSpeed ?? base.forwardSpeed, 15, 450),
    reverseSpeed: clampRange(patch?.reverseSpeed ?? base.reverseSpeed, 15, 450),
    turnRate: clampRange(patch?.turnRate ?? base.turnRate, 0.25, 6.0),
    linearAcceleration: clampRange(patch?.linearAcceleration ?? base.linearAcceleration, 100, 5000),
    linearDeceleration: clampRange(patch?.linearDeceleration ?? base.linearDeceleration, 100, 5000),
    lateralGripAcceleration: clampRange(
      patch?.lateralGripAcceleration ?? base.lateralGripAcceleration,
      200,
      8000
    ),
    angularAcceleration: clampRange(patch?.angularAcceleration ?? base.angularAcceleration, 2, 120),
    angularDeceleration: clampRange(patch?.angularDeceleration ?? base.angularDeceleration, 2, 120),
    pivotForwardOffset: clampRange(patch?.pivotForwardOffset ?? base.pivotForwardOffset, -25, 35),
    commandLatencyFrames: Math.round(
      clampRange(patch?.commandLatencyFrames ?? base.commandLatencyFrames, 0, 10)
    )
  };
}

export function cloneArenaConfig(config: Readonly<ArenaConfig>): ArenaConfig {
  return {
    ...config,
    leftGoal: { ...config.leftGoal },
    rightGoal: { ...config.rightGoal },
    redVehicle: { ...config.redVehicle },
    blueVehicle: { ...config.blueVehicle }
  };
}

export function createInitialState(configPatch?: ArenaConfigPatch): GameState {
  const config = resolveArenaConfig(configPatch);
  const kickoffMargin = Math.min(
    config.fieldLength * 0.22,
    Math.max(135, REFERENCE_TANK_GEOMETRY.boundingRadius * 1.65)
  );

  const tanks: Tank[] = [];
  if (config.redPresent) {
    tanks.push(createTank('red', 0, kickoffMargin, config.leftGoal.centerY, 0, config.redVehicle));
  }
  if (config.bluePresent) {
    tanks.push(
      createTank(
        'blue',
        0,
        config.fieldLength - kickoffMargin,
        config.rightGoal.centerY,
        Math.PI,
        config.blueVehicle
      )
    );
  }

  return {
    config,
    frame: 0,
    time: 0,
    tanks,
    ball: {
      position: { x: config.fieldLength / 2, y: config.fieldWidth / 2 },
      velocity: { x: 0, y: 0 },
      radius: config.ballRadius,
      mass: config.ballMassKg
    },
    score: { red: 0, blue: 0 },
    lastGoal: null
  };
}

export function resetForKickoff(state: GameState): void {
  const fresh = createInitialState(state.config);
  for (const nextTank of fresh.tanks) {
    const previous = state.tanks.find((candidate) => candidate.id === nextTank.id);
    if (previous) {
      nextTank.telemetry = { ...previous.telemetry };
    }
  }
  state.tanks = fresh.tanks;
  state.ball = fresh.ball;
}

export function cloneState(state: Readonly<GameState>): GameState {
  return {
    config: cloneArenaConfig(state.config),
    frame: state.frame,
    time: state.time,
    score: { ...state.score },
    lastGoal: state.lastGoal ? { ...state.lastGoal } : null,
    ball: {
      radius: state.ball.radius,
      mass: state.ball.mass,
      position: { ...state.ball.position },
      velocity: { ...state.ball.velocity }
    },
    tanks: state.tanks.map((tank) => ({
      ...tank,
      position: { ...tank.position },
      velocity: { ...tank.velocity },
      spec: { ...tank.spec },
      lastAppliedCommand: { ...tank.lastAppliedCommand },
      commandQueue: tank.commandQueue.map((cmd) => ({ ...cmd })),
      telemetry: { ...tank.telemetry }
    }))
  };
}

export function goalTeamForSide(side: 'left' | 'right'): Team {
  return side === 'left' ? 'blue' : 'red';
}

export function targetGoalForTeam(config: Readonly<ArenaConfig>, team: Team): GoalSpec & { x: number } {
  return team === 'red'
    ? { ...config.rightGoal, x: config.fieldLength }
    : { ...config.leftGoal, x: 0 };
}

export function ownGoalForTeam(config: Readonly<ArenaConfig>, team: Team): GoalSpec & { x: number } {
  return team === 'red'
    ? { ...config.leftGoal, x: 0 }
    : { ...config.rightGoal, x: config.fieldLength };
}

export function isInsideGoalMouth(y: number, goal: Readonly<GoalSpec>): boolean {
  const halfMouth = goal.width / 2;
  return y >= goal.centerY - halfMouth && y <= goal.centerY + halfMouth;
}

export function createEmptyTelemetry(): TankTelemetry {
  return {
    activeMotorSeconds: 0,
    trackEffortSeconds: 0,
    commandSwitches: 0,
    wallStallSeconds: 0,
    trackSlipSeconds: 0,
    opponentCollisions: 0,
    opponentCollisionImpulse: 0
  };
}

export function createTank(
  team: Team,
  index: number,
  x: number,
  y: number,
  angle: number,
  vehicleSpec: Readonly<VehicleConfig>
): Tank {
  const scale = vehicleSpec.geometryScale;
  return {
    id: `${team}-${index}`,
    team,
    index,
    position: { x, y },
    velocity: { x: 0, y: 0 },
    angle,
    angularVelocity: 0,
    chassisLength: REFERENCE_TANK_GEOMETRY.chassisLength * scale,
    chassisWidth: REFERENCE_TANK_GEOMETRY.chassisWidth * scale,
    forkReach: REFERENCE_TANK_GEOMETRY.forkTipFrontX * scale,
    rearReach: Math.abs(REFERENCE_TANK_GEOMETRY.bodyRearX) * scale,
    radius: REFERENCE_TANK_GEOMETRY.boundingRadius * scale,
    trackWidth: REFERENCE_TANK_GEOMETRY.trackGauge * scale,
    spec: { ...vehicleSpec },
    lastAppliedCommand: { leftTrack: 0, rightTrack: 0 },
    commandQueue: [],
    telemetry: createEmptyTelemetry()
  };
}

export function ballDampingForFriction(rollingFriction: number): number {
  return clampRange(0.2 + rollingFriction * 0.0108, 0.12, 4.8);
}

/**
 * Exact analytical stopping distance (mm) under combined linear damping (`dv/dt = -k*v - c`):
 * `d(v) = v / k - (c / k^2) * ln(1 + k * v / c)`.
 */
export function estimateBallStopDistance(
  speed: number,
  rollingFriction: number,
  dampingPerSecond = ballDampingForFriction(rollingFriction)
): number {
  if (!Number.isFinite(speed) || speed <= 0.5) {
    return 0;
  }
  const c = Math.max(4, rollingFriction);
  const k = Math.max(0.05, dampingPerSecond);
  return Math.max(0, speed / k - (c / (k * k)) * Math.log(1 + (k * speed) / c));
}

function clampRange(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.max(min, Math.min(max, value));
}
