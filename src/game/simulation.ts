import {
  REFERENCE_TANK_CONVEX_PARTS,
  REFERENCE_TANK_OUTER_HULL,
  type ArenaConfig,
  type Ball,
  type GameState,
  type GoalSpec,
  type Tank,
  type Vec2,
  goalTeamForSide,
  isInsideGoalMouth,
  resetForKickoff
} from './model';
import { type CommandMap, type TankCommand, sanitizeCommand } from './strategy';

const EPSILON = 0.0001;
const COLLISION_ITERATIONS = 14;
const POSITION_SLOP = 0.005;
const TANK_TANK_RESTITUTION = 0.05;
const TANK_BALL_RESTITUTION = 0.32;
const TANK_WALL_RESTITUTION = 0.05;
const BOUNDS_REJECT_GUARD = 1e-6;

const TANK_PART_COUNT = REFERENCE_TANK_CONVEX_PARTS.length;
const TANK_PART_START: number[] = [];
const TANK_PART_SIZE: number[] = [];
let totalPartVertices = 0;
for (const part of REFERENCE_TANK_CONVEX_PARTS) {
  TANK_PART_START.push(totalPartVertices);
  TANK_PART_SIZE.push(part.length);
  totalPartVertices += part.length;
}
const TANK_VERTEX_COUNT = totalPartVertices;
const TANK_HULL_POINT_COUNT = REFERENCE_TANK_OUTER_HULL.length;

const FLAT_LOCAL_PART_COORDS = new Float64Array(TANK_VERTEX_COUNT * 2);
{
  let cursor = 0;
  for (const part of REFERENCE_TANK_CONVEX_PARTS) {
    for (const vertex of part) {
      FLAT_LOCAL_PART_COORDS[cursor * 2] = vertex.x;
      FLAT_LOCAL_PART_COORDS[cursor * 2 + 1] = vertex.y;
      cursor += 1;
    }
  }
}

const FLAT_LOCAL_HULL_COORDS = new Float64Array(TANK_HULL_POINT_COUNT * 2);
for (let index = 0; index < TANK_HULL_POINT_COUNT; index += 1) {
  FLAT_LOCAL_HULL_COORDS[index * 2] = REFERENCE_TANK_OUTER_HULL[index].x;
  FLAT_LOCAL_HULL_COORDS[index * 2 + 1] = REFERENCE_TANK_OUTER_HULL[index].y;
}

const tankVerticesA = new Float64Array(TANK_VERTEX_COUNT * 2);
const tankVerticesB = new Float64Array(TANK_VERTEX_COUNT * 2);
const tankPartBoundsA = new Float64Array(TANK_PART_COUNT * 4);
const tankPartBoundsB = new Float64Array(TANK_PART_COUNT * 4);

let hitNormalX = 0;
let hitNormalY = 0;
let hitPenetration = 0;

let hullMinX = 0;
let hullMaxX = 0;
let hullMinY = 0;
let hullMaxY = 0;

let trigAngle0 = Number.NaN;
let trigCos0 = Number.NaN;
let trigSin0 = Number.NaN;
let trigAngle1 = Number.NaN;
let trigCos1 = Number.NaN;
let trigSin1 = Number.NaN;
let trigCos = 0;
let trigSin = 0;

function loadTrig(angle: number): void {
  if (Object.is(angle, trigAngle0)) {
    trigCos = trigCos0;
    trigSin = trigSin0;
    return;
  }
  if (Object.is(angle, trigAngle1)) {
    trigCos = trigCos1;
    trigSin = trigSin1;
    return;
  }

  trigAngle1 = trigAngle0;
  trigCos1 = trigCos0;
  trigSin1 = trigSin0;
  trigAngle0 = angle;
  trigCos0 = Math.cos(angle);
  trigSin0 = Math.sin(angle);
  trigCos = trigCos0;
  trigSin = trigSin0;
}

export function stepGame(
  state: GameState,
  commands: CommandMap,
  dt: number,
  collisionIterations = COLLISION_ITERATIONS
): void {
  state.lastGoal = null;

  for (const tank of state.tanks) {
    const requested = sanitizeCommand(commands[tank.id]);
    const effective = dequeueEffectiveCommand(tank, requested);
    recordCommandTelemetry(tank, effective, dt);
    integrateTank(tank, effective, dt);
  }

  integrateBall(state.ball, state.config, dt);
  if (enforceBallBounds(state, true)) {
    finishStep(state, dt);
    return;
  }

  let tankCollidedPair = false;
  let pairCollisionImpulse = 0;

  for (let iteration = 0; iteration < collisionIterations; iteration += 1) {
    for (const tank of state.tanks) {
      const clampedWall = enforceTankBounds(tank, state.config);
      if (
        iteration === 0 &&
        clampedWall &&
        (tank.lastAppliedCommand.leftTrack !== 0 || tank.lastAppliedCommand.rightTrack !== 0) &&
        Math.hypot(tank.velocity.x, tank.velocity.y) < tank.spec.forwardSpeed * 0.25 &&
        Math.abs(tank.angularVelocity) < tank.spec.turnRate * 0.25
      ) {
        tank.telemetry.wallStallSeconds += dt;
      }
    }
    const tankImpact = resolveTankTankCollisions(state.tanks);
    if (tankImpact.collided) {
      tankCollidedPair = true;
      pairCollisionImpulse = Math.max(pairCollisionImpulse, tankImpact.maxNormalSpeed);
    }
    resolveTankBallCollisions(state);
    if (enforceBallBounds(state, true)) {
      break;
    }
  }

  if (tankCollidedPair) {
    for (const tank of state.tanks) {
      tank.telemetry.opponentCollisions += 1;
      tank.telemetry.opponentCollisionImpulse += pairCollisionImpulse;
    }
  }

  finishStep(state, dt);
}

function finishStep(state: GameState, dt: number): void {
  state.time += dt;
  state.frame += 1;
}

function dequeueEffectiveCommand(tank: Tank, requested: TankCommand): TankCommand {
  const latency = Math.max(0, tank.spec.commandLatencyFrames);
  if (latency === 0) {
    return requested;
  }

  while (tank.commandQueue.length < latency) {
    tank.commandQueue.push({ ...tank.lastAppliedCommand });
  }
  tank.commandQueue.push({
    leftTrack: requested.leftTrack,
    rightTrack: requested.rightTrack
  });
  return tank.commandQueue.shift() ?? requested;
}

function recordCommandTelemetry(tank: Tank, command: TankCommand, dt: number): void {
  const prev = tank.lastAppliedCommand;
  const activeMagnitude = Math.abs(command.leftTrack) + Math.abs(command.rightTrack);

  if (activeMagnitude > 0) {
    tank.telemetry.activeMotorSeconds += dt;
    tank.telemetry.trackEffortSeconds += 0.5 * activeMagnitude * dt;
  }

  const changed = command.leftTrack !== prev.leftTrack || command.rightTrack !== prev.rightTrack;
  if (changed && activeMagnitude > 0) {
    const reversedMotor =
      prev.leftTrack * command.leftTrack < 0 || prev.rightTrack * command.rightTrack < 0;
    tank.telemetry.commandSwitches += reversedMotor ? 2 : 1;
  }

  tank.lastAppliedCommand = {
    leftTrack: command.leftTrack,
    rightTrack: command.rightTrack
  };
}

function integrateTank(tank: Tank, command: TankCommand, dt: number): void {
  const spec = tank.spec;
  const activeTracks = Math.abs(command.leftTrack) + Math.abs(command.rightTrack);

  loadTrig(tank.angle);
  const forwardX = trigCos;
  const forwardY = trigSin;
  const lateralX = -forwardY;
  const lateralY = forwardX;

  const currentForwardSpeed = tank.velocity.x * forwardX + tank.velocity.y * forwardY;
  const currentLateralSpeed = tank.velocity.x * lateralX + tank.velocity.y * lateralY;

  if (activeTracks > 0) {
    const longitudinalInput = (command.leftTrack + command.rightTrack) * 0.5;
    const turnInput = (command.leftTrack - command.rightTrack) * 0.5;

    const targetLinearSpeed =
      longitudinalInput >= 0
        ? longitudinalInput * spec.forwardSpeed
        : longitudinalInput * spec.reverseSpeed;
    const targetAngularVelocity = turnInput * spec.turnRate;

    const linearAccelRate =
      Math.abs(targetLinearSpeed) >= Math.abs(currentForwardSpeed) &&
      targetLinearSpeed * currentForwardSpeed >= 0
        ? spec.linearAcceleration
        : spec.linearDeceleration;
    const angularAccelRate =
      Math.abs(targetAngularVelocity) >= Math.abs(tank.angularVelocity) &&
      targetAngularVelocity * tank.angularVelocity >= 0
        ? spec.angularAcceleration
        : spec.angularDeceleration;

    const nextAngularVelocity = moveToward(
      tank.angularVelocity,
      targetAngularVelocity,
      angularAccelRate * dt
    );
    const nextForwardSpeed = moveToward(
      currentForwardSpeed,
      targetLinearSpeed,
      linearAccelRate * dt
    );
    // Skid-steer pivot offset: rotating at omega around (+pivotForwardOffset, 0) sweeps
    // the chassis origin (0, 0) laterally by -omega * pivotForwardOffset * geometryScale.
    const pivotOffset = spec.pivotForwardOffset * spec.geometryScale;
    const targetLateralSpeed = -nextAngularVelocity * pivotOffset;
    const nextLateralSpeed = moveToward(
      currentLateralSpeed,
      targetLateralSpeed,
      spec.lateralGripAcceleration * dt
    );

    tank.angularVelocity = nextAngularVelocity;
    tank.velocity.x = forwardX * nextForwardSpeed + lateralX * nextLateralSpeed;
    tank.velocity.y = forwardY * nextForwardSpeed + lateralY * nextLateralSpeed;
  } else {
    tank.angularVelocity = moveToward(tank.angularVelocity, 0, spec.angularDeceleration * dt);
    const nextForwardSpeed = moveToward(currentForwardSpeed, 0, spec.linearDeceleration * dt);
    const pivotOffset = spec.pivotForwardOffset * spec.geometryScale;
    const coastLateralTarget = -tank.angularVelocity * pivotOffset;
    const nextLateralSpeed = moveToward(
      currentLateralSpeed,
      coastLateralTarget,
      spec.lateralGripAcceleration * dt
    );
    tank.velocity.x = forwardX * nextForwardSpeed + lateralX * nextLateralSpeed;
    tank.velocity.y = forwardY * nextForwardSpeed + lateralY * nextLateralSpeed;
  }

  limitTankVelocity(tank);

  const midAngle = tank.angle + tank.angularVelocity * dt * 0.5;
  tank.angle = normalizeAngle(tank.angle + tank.angularVelocity * dt);
  if (Math.abs(tank.angularVelocity) > 1e-5) {
    // Midpoint integration preserves circular arc geometry during pivot turns.
    const dAngle = tank.angularVelocity * dt;
    const c = Math.cos(dAngle * 0.5);
    const s = Math.sin(dAngle * 0.5);
    const vx = tank.velocity.x * c - tank.velocity.y * s;
    const vy = tank.velocity.x * s + tank.velocity.y * c;
    void midAngle;
    tank.position.x += vx * dt;
    tank.position.y += vy * dt;
  } else {
    tank.position.x += tank.velocity.x * dt;
    tank.position.y += tank.velocity.y * dt;
  }
}

function limitTankVelocity(tank: Tank): void {
  const maxLinear =
    Math.max(tank.spec.forwardSpeed, tank.spec.reverseSpeed) +
    Math.abs(tank.spec.pivotForwardOffset * tank.spec.geometryScale) * tank.spec.turnRate;
  const speed = Math.hypot(tank.velocity.x, tank.velocity.y);
  if (speed > maxLinear && maxLinear > 0) {
    const scale = maxLinear / speed;
    tank.velocity.x *= scale;
    tank.velocity.y *= scale;
  }

  tank.angularVelocity = clamp(tank.angularVelocity, -tank.spec.turnRate, tank.spec.turnRate);
}

function integrateBall(ball: Ball, config: Readonly<ArenaConfig>, dt: number): void {
  ball.position.x += ball.velocity.x * dt;
  ball.position.y += ball.velocity.y * dt;

  const exponentialDamping = Math.exp(-config.ballDampingPerSecond * dt);
  ball.velocity.x *= exponentialDamping;
  ball.velocity.y *= exponentialDamping;

  const speed = Math.hypot(ball.velocity.x, ball.velocity.y);
  const coulombDrop = config.ballRollingFriction * dt;
  if (speed <= coulombDrop) {
    ball.velocity.x = 0;
    ball.velocity.y = 0;
  } else if (coulombDrop > 0) {
    const ratio = (speed - coulombDrop) / speed;
    ball.velocity.x *= ratio;
    ball.velocity.y *= ratio;
  }
}

function enforceTankBounds(tank: Tank, config: Readonly<ArenaConfig>): boolean {
  loadTankHullBounds(tank);
  let clamped = false;

  if (hullMinX < 0) {
    tank.position.x -= hullMinX;
    tank.velocity.x = Math.max(0, -tank.velocity.x * TANK_WALL_RESTITUTION);
    clamped = true;
  } else if (hullMaxX > config.fieldLength) {
    tank.position.x -= hullMaxX - config.fieldLength;
    tank.velocity.x = Math.min(0, -tank.velocity.x * TANK_WALL_RESTITUTION);
    clamped = true;
  }

  if (hullMinY < 0) {
    tank.position.y -= hullMinY;
    tank.velocity.y = Math.max(0, -tank.velocity.y * TANK_WALL_RESTITUTION);
    clamped = true;
  } else if (hullMaxY > config.fieldWidth) {
    tank.position.y -= hullMaxY - config.fieldWidth;
    tank.velocity.y = Math.min(0, -tank.velocity.y * TANK_WALL_RESTITUTION);
    clamped = true;
  }

  return clamped;
}

function loadTankHullBounds(tank: Tank): void {
  const scale = tank.spec.geometryScale;
  loadTrig(tank.angle);
  const cos = trigCos;
  const sin = trigSin;
  const originX = tank.position.x;
  const originY = tank.position.y;

  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;

  for (let index = 0; index < TANK_HULL_POINT_COUNT; index += 1) {
    const localX = FLAT_LOCAL_HULL_COORDS[index * 2] * scale;
    const localY = FLAT_LOCAL_HULL_COORDS[index * 2 + 1] * scale;
    const worldX = originX + cos * localX - sin * localY;
    const worldY = originY + sin * localX + cos * localY;
    minX = Math.min(minX, worldX);
    maxX = Math.max(maxX, worldX);
    minY = Math.min(minY, worldY);
    maxY = Math.max(maxY, worldY);
  }

  hullMinX = minX;
  hullMaxX = maxX;
  hullMinY = minY;
  hullMaxY = maxY;
}

function enforceBallBounds(state: GameState, allowScore: boolean): boolean {
  const { ball, config } = state;
  const restitution = config.wallRestitution;

  // Top & bottom side walls
  if (ball.position.y < ball.radius) {
    ball.position.y = ball.radius;
    ball.velocity.y = Math.abs(ball.velocity.y) * restitution;
  } else if (ball.position.y > config.fieldWidth - ball.radius) {
    ball.position.y = config.fieldWidth - ball.radius;
    ball.velocity.y = -Math.abs(ball.velocity.y) * restitution;
  }

  // Left goal & end wall (x = 0)
  if (ball.position.x < ball.radius) {
    if (resolveEndWallOrGoal(state, 'left', config.leftGoal, 0, 1, allowScore)) {
      return true;
    }
  }

  // Right goal & end wall (x = fieldLength)
  if (ball.position.x > config.fieldLength - ball.radius) {
    if (resolveEndWallOrGoal(state, 'right', config.rightGoal, config.fieldLength, -1, allowScore)) {
      return true;
    }
  }

  return false;
}

function resolveEndWallOrGoal(
  state: GameState,
  side: 'left' | 'right',
  goal: Readonly<GoalSpec>,
  wallX: number,
  inwardNormalX: 1 | -1,
  allowScore: boolean
): boolean {
  const { ball, config } = state;
  const halfMouth = goal.width / 2;
  const topPostY = goal.centerY - halfMouth;
  const bottomPostY = goal.centerY + halfMouth;

  // Flat wall outside the goal mouth
  if (ball.position.y <= topPostY || ball.position.y >= bottomPostY) {
    ball.position.x = wallX + inwardNormalX * ball.radius;
    ball.velocity.x = inwardNormalX * Math.abs(ball.velocity.x) * config.wallRestitution;
    return false;
  }

  // Inside the goal mouth span: check circular bounce against the two physical goalposts first
  collideBallWithPost(ball, wallX, topPostY, config.wallRestitution);
  collideBallWithPost(ball, wallX, bottomPostY, config.wallRestitution);

  if (!allowScore) {
    // During tank-ball separation substeps, prevent pushing the ball out through non-goal walls,
    // while allowing it into the open goal mouth.
    return false;
  }

  // Goal counts when the ball center crosses the goal line between the posts
  const crossedGoalLine = side === 'left' ? ball.position.x <= 0 : ball.position.x >= wallX;
  if (crossedGoalLine && isInsideGoalMouth(ball.position.y, goal)) {
    scoreGoal(state, goalTeamForSide(side));
    return true;
  }

  return false;
}

function collideBallWithPost(ball: Ball, postX: number, postY: number, restitution: number): void {
  const dx = ball.position.x - postX;
  const dy = ball.position.y - postY;
  const distance = Math.hypot(dx, dy);
  if (distance >= ball.radius || distance <= EPSILON) {
    return;
  }

  const nx = dx / distance;
  const ny = dy / distance;
  const overlap = ball.radius - distance;
  ball.position.x += nx * overlap;
  ball.position.y += ny * overlap;

  const vn = ball.velocity.x * nx + ball.velocity.y * ny;
  if (vn < 0) {
    ball.velocity.x -= (1 + restitution) * vn * nx;
    ball.velocity.y -= (1 + restitution) * vn * ny;
  }
}

function resolveTankTankCollisions(tanks: Tank[]): { collided: boolean; maxNormalSpeed: number } {
  let collided = false;
  let maxNormalSpeed = 0;

  for (let i = 0; i < tanks.length; i += 1) {
    for (let j = i + 1; j < tanks.length; j += 1) {
      const a = tanks[i];
      const b = tanks[j];

      const centerDx = b.position.x - a.position.x;
      const centerDy = b.position.y - a.position.y;
      const maxReach = a.radius + b.radius + BOUNDS_REJECT_GUARD;
      if (centerDx * centerDx + centerDy * centerDy > maxReach * maxReach) {
        continue;
      }

      writeTankGeometry(a, tankVerticesA, tankPartBoundsA);
      writeTankGeometry(b, tankVerticesB, tankPartBoundsB);

      const invMassA = 1 / a.spec.massKg;
      const invMassB = 1 / b.spec.massKg;
      const invMassSum = invMassA + invMassB;

      for (let partA = 0; partA < TANK_PART_COUNT; partA += 1) {
        for (let partB = 0; partB < TANK_PART_COUNT; partB += 1) {
          if (partBoundsSeparated(tankPartBoundsA, partA, tankPartBoundsB, partB)) {
            continue;
          }
          if (
            !satPartCollision(
              tankVerticesA,
              TANK_PART_START[partA],
              TANK_PART_SIZE[partA],
              tankVerticesB,
              TANK_PART_START[partB],
              TANK_PART_SIZE[partB]
            )
          ) {
            continue;
          }

          collided = true;
          const normalX = hitNormalX;
          const normalY = hitNormalY;
          const relVx = b.velocity.x - a.velocity.x;
          const relVy = b.velocity.y - a.velocity.y;
          const closingSpeed = Math.max(0, -(relVx * normalX + relVy * normalY));
          if (closingSpeed > maxNormalSpeed) {
            maxNormalSpeed = closingSpeed;
          }

          const correction = Math.max(0, hitPenetration - POSITION_SLOP) / invMassSum;
          a.position.x -= normalX * correction * invMassA;
          a.position.y -= normalY * correction * invMassA;
          b.position.x += normalX * correction * invMassB;
          b.position.y += normalY * correction * invMassB;

          applyImpulse(
            a.velocity,
            b.velocity,
            normalX,
            normalY,
            invMassA,
            invMassB,
            TANK_TANK_RESTITUTION
          );
        }
      }
    }
  }

  return { collided, maxNormalSpeed };
}

function resolveTankBallCollisions(state: GameState): void {
  const ball = state.ball;

  for (const tank of state.tanks) {
    const dx = ball.position.x - tank.position.x;
    const dy = ball.position.y - tank.position.y;
    const maxReach = tank.radius + ball.radius + BOUNDS_REJECT_GUARD;
    if (dx * dx + dy * dy > maxReach * maxReach) {
      continue;
    }

    if (!tankBallCollision(tank, ball.position.x, ball.position.y, ball.radius)) {
      continue;
    }

    const normalX = hitNormalX;
    const normalY = hitNormalY;
    const penetration = hitPenetration;

    separateTankAndBall(state, tank, normalX, normalY, penetration);
    const corrected = tankBallCollision(tank, ball.position.x, ball.position.y, ball.radius);
    const impulseNormalX = corrected ? hitNormalX : normalX;
    const impulseNormalY = corrected ? hitNormalY : normalY;

    // Include rotational lever-arm velocity of the contact point so pivoting the fork
    // genuinely flicks/sweeps the ball just like the physical crescent fork!
    const contactOffsetX = ball.position.x - impulseNormalX * ball.radius - tank.position.x;
    const contactOffsetY = ball.position.y - impulseNormalY * ball.radius - tank.position.y;
    const tankPointVelocity: Vec2 = {
      x: tank.velocity.x - tank.angularVelocity * contactOffsetY,
      y: tank.velocity.y + tank.angularVelocity * contactOffsetX
    };

    const prevTankPointVx = tankPointVelocity.x;
    const prevTankPointVy = tankPointVelocity.y;
    applyImpulse(
      tankPointVelocity,
      ball.velocity,
      impulseNormalX,
      impulseNormalY,
      1 / tank.spec.massKg,
      1 / ball.mass,
      TANK_BALL_RESTITUTION
    );
    tank.velocity.x += tankPointVelocity.x - prevTankPointVx;
    tank.velocity.y += tankPointVelocity.y - prevTankPointVy;
  }
}

function separateTankAndBall(
  state: GameState,
  tank: Tank,
  normalX: number,
  normalY: number,
  overlap: number
): void {
  const ball = state.ball;
  const invTank = 1 / tank.spec.massKg;
  const invBall = 1 / ball.mass;
  const invSum = invTank + invBall;
  const correction = Math.max(0, overlap - POSITION_SLOP) / invSum;

  tank.position.x -= normalX * correction * invTank;
  tank.position.y -= normalY * correction * invTank;
  ball.position.x += normalX * correction * invBall;
  ball.position.y += normalY * correction * invBall;
  enforceTankBounds(tank, state.config);
  enforceBallBounds(state, false);

  if (
    tankBallCollision(tank, ball.position.x, ball.position.y, ball.radius) &&
    hitPenetration > POSITION_SLOP
  ) {
    ball.position.x += hitNormalX * hitPenetration;
    ball.position.y += hitNormalY * hitPenetration;
    enforceBallBounds(state, false);
  }

  if (
    tankBallCollision(tank, ball.position.x, ball.position.y, ball.radius) &&
    hitPenetration > POSITION_SLOP
  ) {
    tank.position.x -= hitNormalX * hitPenetration;
    tank.position.y -= hitNormalY * hitPenetration;
    enforceTankBounds(tank, state.config);
  }
}

function applyImpulse(
  velocityA: Vec2,
  velocityB: Vec2,
  normalX: number,
  normalY: number,
  invMassA: number,
  invMassB: number,
  restitution: number
): void {
  const relativeVelocityX = velocityB.x - velocityA.x;
  const relativeVelocityY = velocityB.y - velocityA.y;
  const speedAlongNormal = relativeVelocityX * normalX + relativeVelocityY * normalY;

  if (speedAlongNormal > 0) {
    return;
  }

  const impulseMagnitude = (-(1 + restitution) * speedAlongNormal) / (invMassA + invMassB);
  const impulseX = impulseMagnitude * normalX;
  const impulseY = impulseMagnitude * normalY;

  velocityA.x -= impulseX * invMassA;
  velocityA.y -= impulseY * invMassA;
  velocityB.x += impulseX * invMassB;
  velocityB.y += impulseY * invMassB;
}

export function writeTankGeometry(
  tank: Readonly<Tank>,
  vertices: Float64Array,
  partBounds: Float64Array
): void {
  const scale = tank.spec.geometryScale;
  loadTrig(tank.angle);
  const cos = trigCos;
  const sin = trigSin;
  const originX = tank.position.x;
  const originY = tank.position.y;

  for (let index = 0; index < TANK_VERTEX_COUNT; index += 1) {
    const localX = FLAT_LOCAL_PART_COORDS[index * 2] * scale;
    const localY = FLAT_LOCAL_PART_COORDS[index * 2 + 1] * scale;
    vertices[index * 2] = originX + cos * localX - sin * localY;
    vertices[index * 2 + 1] = originY + sin * localX + cos * localY;
  }

  for (let part = 0; part < TANK_PART_COUNT; part += 1) {
    const start = TANK_PART_START[part];
    const size = TANK_PART_SIZE[part];
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (let index = 0; index < size; index += 1) {
      const x = vertices[(start + index) * 2];
      const y = vertices[(start + index) * 2 + 1];
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
    }
    partBounds[part * 4] = minX;
    partBounds[part * 4 + 1] = minY;
    partBounds[part * 4 + 2] = maxX;
    partBounds[part * 4 + 3] = maxY;
  }
}

function partBoundsSeparated(
  boundsA: Float64Array,
  partA: number,
  boundsB: Float64Array,
  partB: number
): boolean {
  const a = partA * 4;
  const b = partB * 4;
  return (
    boundsA[a + 2] + BOUNDS_REJECT_GUARD < boundsB[b] ||
    boundsB[b + 2] + BOUNDS_REJECT_GUARD < boundsA[a] ||
    boundsA[a + 3] + BOUNDS_REJECT_GUARD < boundsB[b + 1] ||
    boundsB[b + 3] + BOUNDS_REJECT_GUARD < boundsA[a + 1]
  );
}

function satPartCollision(
  verticesA: Float64Array,
  startA: number,
  countA: number,
  verticesB: Float64Array,
  startB: number,
  countB: number
): boolean {
  let bestAxisX = 0;
  let bestAxisY = 0;
  let hasBestAxis = false;
  let bestOverlap = Number.POSITIVE_INFINITY;

  let centerSumAX = 0;
  let centerSumAY = 0;
  for (let index = 0; index < countA; index += 1) {
    centerSumAX += verticesA[(startA + index) * 2];
    centerSumAY += verticesA[(startA + index) * 2 + 1];
  }
  let centerSumBX = 0;
  let centerSumBY = 0;
  for (let index = 0; index < countB; index += 1) {
    centerSumBX += verticesB[(startB + index) * 2];
    centerSumBY += verticesB[(startB + index) * 2 + 1];
  }
  const centerDeltaX = centerSumBX / countB - centerSumAX / countA;
  const centerDeltaY = centerSumBY / countB - centerSumAY / countA;

  const axisCount = countA + countB;
  for (let axisIndex = 0; axisIndex < axisCount; axisIndex += 1) {
    const fromA = axisIndex < countA;
    const source = fromA ? verticesA : verticesB;
    const sourceStart = fromA ? startA : startB;
    const sourceCount = fromA ? countA : countB;
    const edgeIndex = fromA ? axisIndex : axisIndex - countA;
    const edgeStart = (sourceStart + edgeIndex) * 2;
    const edgeEnd = (sourceStart + ((edgeIndex + 1) % sourceCount)) * 2;
    const edgeX = source[edgeEnd] - source[edgeStart];
    const edgeY = source[edgeEnd + 1] - source[edgeStart + 1];
    const edgeLength = Math.hypot(edgeX, edgeY) || 1;
    const axisX = edgeY / edgeLength;
    const axisY = -edgeX / edgeLength;

    let minA = Number.POSITIVE_INFINITY;
    let maxA = Number.NEGATIVE_INFINITY;
    for (let index = 0; index < countA; index += 1) {
      const value =
        verticesA[(startA + index) * 2] * axisX + verticesA[(startA + index) * 2 + 1] * axisY;
      minA = Math.min(minA, value);
      maxA = Math.max(maxA, value);
    }
    let minB = Number.POSITIVE_INFINITY;
    let maxB = Number.NEGATIVE_INFINITY;
    for (let index = 0; index < countB; index += 1) {
      const value =
        verticesB[(startB + index) * 2] * axisX + verticesB[(startB + index) * 2 + 1] * axisY;
      minB = Math.min(minB, value);
      maxB = Math.max(maxB, value);
    }

    const overlap = Math.min(maxA, maxB) - Math.max(minA, minB);
    if (overlap <= 0) {
      return false;
    }

    if (overlap < bestOverlap) {
      const direction = centerDeltaX * axisX + centerDeltaY * axisY >= 0 ? 1 : -1;
      bestAxisX = axisX * direction;
      bestAxisY = axisY * direction;
      hasBestAxis = true;
      bestOverlap = overlap;
    }
  }

  if (!hasBestAxis) {
    return false;
  }

  hitNormalX = bestAxisX;
  hitNormalY = bestAxisY;
  hitPenetration = bestOverlap;
  return true;
}

function tankBallCollision(
  tank: Tank,
  ballX: number,
  ballY: number,
  ballRadius: number
): boolean {
  writeTankGeometry(tank, tankVerticesA, tankPartBoundsA);

  let found = false;
  let bestNormalX = 0;
  let bestNormalY = 0;
  let bestPenetration = 0;

  for (let part = 0; part < TANK_PART_COUNT; part += 1) {
    if (circleBoundsSeparated(tankPartBoundsA, part, ballX, ballY, ballRadius)) {
      continue;
    }
    if (
      !circlePartCollision(
        tankVerticesA,
        TANK_PART_START[part],
        TANK_PART_SIZE[part],
        ballX,
        ballY,
        ballRadius
      )
    ) {
      continue;
    }
    if (!found || hitPenetration > bestPenetration) {
      found = true;
      bestNormalX = hitNormalX;
      bestNormalY = hitNormalY;
      bestPenetration = hitPenetration;
    }
  }

  if (!found) {
    return false;
  }

  hitNormalX = bestNormalX;
  hitNormalY = bestNormalY;
  hitPenetration = bestPenetration;
  return true;
}

function circleBoundsSeparated(
  partBounds: Float64Array,
  part: number,
  centerX: number,
  centerY: number,
  radius: number
): boolean {
  const base = part * 4;
  return (
    centerX - radius > partBounds[base + 2] + BOUNDS_REJECT_GUARD ||
    centerX + radius < partBounds[base] - BOUNDS_REJECT_GUARD ||
    centerY - radius > partBounds[base + 3] + BOUNDS_REJECT_GUARD ||
    centerY + radius < partBounds[base + 1] - BOUNDS_REJECT_GUARD
  );
}

function circlePartCollision(
  vertices: Float64Array,
  start: number,
  count: number,
  centerX: number,
  centerY: number,
  radius: number
): boolean {
  let closestPointX = vertices[start * 2];
  let closestPointY = vertices[start * 2 + 1];
  let closestDistance = Number.POSITIVE_INFINITY;
  let closestEdgeNormalX = 1;
  let closestEdgeNormalY = 0;
  let closestInsideDistance = Number.POSITIVE_INFINITY;
  let closestInsideNormalX = 1;
  let closestInsideNormalY = 0;
  let inside = true;

  for (let index = 0; index < count; index += 1) {
    const edgeStart = (start + index) * 2;
    const edgeEnd = (start + ((index + 1) % count)) * 2;
    const startX = vertices[edgeStart];
    const startY = vertices[edgeStart + 1];
    const edgeX = vertices[edgeEnd] - startX;
    const edgeY = vertices[edgeEnd + 1] - startY;
    const edgeLength = Math.hypot(edgeX, edgeY) || 1;
    const outwardX = edgeY / edgeLength;
    const outwardY = -edgeX / edgeLength;
    const signedDistance = (centerX - startX) * outwardX + (centerY - startY) * outwardY;

    if (signedDistance > 0) {
      inside = false;
    }

    const insideDistance = Math.abs(signedDistance);
    if (insideDistance < closestInsideDistance) {
      closestInsideDistance = insideDistance;
      closestInsideNormalX = outwardX;
      closestInsideNormalY = outwardY;
    }

    const lengthSquared = edgeX * edgeX + edgeY * edgeY || 1;
    const t = clamp(
      ((centerX - startX) * edgeX + (centerY - startY) * edgeY) / lengthSquared,
      0,
      1
    );
    const pointX = startX + edgeX * t;
    const pointY = startY + edgeY * t;
    const pointDistance = Math.hypot(centerX - pointX, centerY - pointY);
    if (pointDistance < closestDistance) {
      closestDistance = pointDistance;
      closestPointX = pointX;
      closestPointY = pointY;
      closestEdgeNormalX = outwardX;
      closestEdgeNormalY = outwardY;
    }
  }

  if (inside) {
    hitNormalX = closestInsideNormalX;
    hitNormalY = closestInsideNormalY;
    hitPenetration = radius + closestInsideDistance;
    return true;
  }

  if (closestDistance >= radius) {
    return false;
  }

  if (closestDistance <= EPSILON) {
    hitNormalX = closestEdgeNormalX;
    hitNormalY = closestEdgeNormalY;
    hitPenetration = radius;
    return true;
  }

  hitNormalX = (centerX - closestPointX) / closestDistance;
  hitNormalY = (centerY - closestPointY) / closestDistance;
  hitPenetration = radius - closestDistance;
  return true;
}

function scoreGoal(state: GameState, team: 'red' | 'blue'): void {
  state.score[team] += 1;
  state.lastGoal = {
    team,
    frame: state.frame + 1,
    time: state.time
  };
  resetForKickoff(state);
}

function moveToward(current: number, target: number, maxDelta: number): number {
  if (Math.abs(target - current) <= maxDelta) {
    return target;
  }
  return current + Math.sign(target - current) * maxDelta;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function normalizeAngle(angle: number): number {
  let normalized = angle;
  while (normalized <= -Math.PI) {
    normalized += Math.PI * 2;
  }
  while (normalized > Math.PI) {
    normalized -= Math.PI * 2;
  }
  return normalized;
}
