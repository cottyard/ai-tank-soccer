import {
  ballDampingForFriction,
  estimateBallStopDistance,
  ownGoalForTeam,
  targetGoalForTeam,
  type GameState,
  type Tank,
  type Team,
  type Vec2
} from '../game/model';
import { normalizeAngle } from '../game/simulation';
import { computeOpenGoalAimY } from './observation';
import {
  ACTION_FORWARD,
  ACTION_REVERSE,
  ACTION_STOP,
  ACTION_TURN_LEFT,
  ACTION_TURN_RIGHT
} from './policyActions';

export type HybridMode =
  | 'COAST_GOAL'
  | 'UNSTICK'
  | 'OWN_ENDWALL_CLEAR'
  | 'WRONG_SIDE_BYPASS'
  | 'WALL_SCOOP'
  | 'NEURAL_TACTICAL';

export type HybridFsmMemory = {
  mode: HybridMode;
  recentActions: number[];
  anchorPos: Vec2 | null;
  anchorAngle: number;
  ticksSinceAnchor: number;
  unstickTicks: number;
  unstickDriveAction: number;
  unstickTurnAction: number;
  lockedSide: -1 | 0 | 1;
  lastAction: number;
};

export function createHybridFsmMemory(): HybridFsmMemory {
  return {
    mode: 'NEURAL_TACTICAL',
    recentActions: [],
    anchorPos: null,
    anchorAngle: 0,
    ticksSinceAnchor: 0,
    unstickTicks: 0,
    unstickDriveAction: ACTION_REVERSE,
    unstickTurnAction: ACTION_TURN_RIGHT,
    lockedSide: 0,
    lastAction: ACTION_STOP
  };
}

export type FsmOverrideResult = {
  handled: boolean;
  mode: HybridMode;
  actionIndex: number;
};

/**
 * Evaluates the deterministic/hysteretic Tactical State Machine layers first.
 * When `handled === false`, control is delegated to the trained Residual Neural Policy
 * (whose output is then filtered through `applyTacticalSafetyAndDitherShield`).
 */
export function evaluateFsmOverride(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>,
  memory: HybridFsmMemory,
  rollingFrictionEst = state.config.ballRollingFriction
): FsmOverrideResult {
  const { config, ball } = state;
  const attackSign = team === 'red' ? 1 : -1;
  const targetGoal = targetGoalForTeam(config, team);
  const ownGoal = ownGoalForTeam(config, team);
  const opponent = state.tanks.find((cand) => cand.team !== team);

  // 1. COAST_GOAL: Save battery/motors only when shot has enough speed to overcome turf friction!
  if (isBallGuaranteedToScore(state, team, targetGoal, opponent, rollingFrictionEst)) {
    memory.mode = 'COAST_GOAL';
    memory.lockedSide = 0;
    return commitFsm(memory, 'COAST_GOAL', ACTION_STOP, tank);
  }

  // 2. UNSTICK: Break any flip-flop oscillation (LEFT<->RIGHT / FWD<->REV) or wall/body stall
  if (memory.unstickTicks > 0) {
    memory.unstickTicks -= 1;
    const act = memory.unstickTicks >= 3 ? memory.unstickDriveAction : memory.unstickTurnAction;
    return commitFsm(memory, 'UNSTICK', act, tank);
  }
  if (detectStallOrOscillation(tank, memory)) {
    planUnstickEscape(state, tank, opponent, memory);
    memory.unstickTicks -= 1;
    return commitFsm(memory, 'UNSTICK', memory.unstickDriveAction, tank);
  }

  // 3. OWN_ENDWALL_CLEAR: Ball near own end wall / goalpost (where getting "behind" x<0 or x>L is impossible!)
  const distOwnX = (ball.position.x - ownGoal.x) * attackSign;
  const ownWallEnter = tank.forkReach + ball.radius + 34;
  const ownWallExit = ownWallEnter + 22;
  const inOwnWallZone =
    memory.mode === 'OWN_ENDWALL_CLEAR' ? distOwnX < ownWallExit : distOwnX < ownWallEnter;

  if (inOwnWallZone) {
    const act = decideOwnEndwallClearance(state, team, tank, ownGoal, opponent, memory);
    return commitFsm(memory, 'OWN_ENDWALL_CLEAR', act, tank);
  }

  // 4. WRONG_SIDE_BYPASS: Tank is on the attacking side of the ball -> hysteretic locked detour around ball
  const aheadDelta = (tank.position.x - ball.position.x) * attackSign;
  const pocketReach = 51.6 * tank.spec.geometryScale;
  const wrongSideEnter = ball.radius + 14;
  const wrongSideExit = -(pocketReach * 0.65 + ball.radius);
  const inWrongSide =
    memory.mode === 'WRONG_SIDE_BYPASS' ? aheadDelta > wrongSideExit : aheadDelta > wrongSideEnter;

  if (inWrongSide) {
    const act = decideWrongSideBypass(state, tank, opponent, attackSign, memory);
    return commitFsm(memory, 'WRONG_SIDE_BYPASS', act, tank);
  }
  memory.lockedSide = 0;

  // 5. WALL_SCOOP: Ball resting/slow against top/bottom side walls or attacking endwall/corner
  const ballSpeed = Math.hypot(ball.velocity.x, ball.velocity.y);
  const sideWallMargin = ball.radius + 24;
  const nearTopOrBottom =
    ball.position.y < sideWallMargin || ball.position.y > config.fieldWidth - sideWallMargin;
  const nearAttackWall =
    (targetGoal.x - ball.position.x) * attackSign < ball.radius + 36 &&
    Math.abs(ball.position.y - targetGoal.centerY) > targetGoal.width * 0.48;

  if (ballSpeed < 85 && (nearTopOrBottom || nearAttackWall)) {
    const act = decideWallScoop(state, team, tank, targetGoal, opponent, attackSign, memory);
    return commitFsm(memory, 'WALL_SCOOP', act, tank);
  }

  // 6. Delegate open-field offense, angled dribbling, ball contests, and defense to Neural Policy
  memory.mode = 'NEURAL_TACTICAL';
  return {
    handled: false,
    mode: 'NEURAL_TACTICAL',
    actionIndex: ACTION_STOP
  };
}

/**
 * Post-processes the Neural Policy's logits with:
 * 1) Anti-dither turn hysteresis (prevents 1-tick LEFT <-> RIGHT oscillation),
 * 2) Non-timid anti-ramming shield (prevents T-boning opponent off-ball while allowing close ball contests!).
 */
export function applyTacticalSafetyAndDitherShield(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>,
  logits: readonly number[],
  rawAction: number,
  memory: HybridFsmMemory
): number {
  let action = rawAction;

  // If STOP narrowly won a 5-way argmax simply because FORWARD and TURN split the active vote
  // (e.g. P(STOP)=0.32, P(FWD)=0.31, P(LEFT)=0.30 while far from ball), pick the best active move!
  if (action === ACTION_STOP) {
    let bestActive = ACTION_FORWARD;
    let bestActiveLogit = Number.NEGATIVE_INFINITY;
    for (let a = 1; a < logits.length; a += 1) {
      if (logits[a] > bestActiveLogit) {
        bestActiveLogit = logits[a];
        bestActive = a;
      }
    }
    const distBall = Math.hypot(
      state.ball.position.x - tank.position.x,
      state.ball.position.y - tank.position.y
    );
    if (distBall > 90 && bestActiveLogit > logits[ACTION_STOP] - 0.35) {
      action = bestActive;
    }
  }

  // 1. Anti-dither turn commitment: suppress instant LEFT <-> RIGHT flip-flop
  const prev = memory.lastAction;
  const isOppositeTurn =
    (prev === ACTION_TURN_LEFT && action === ACTION_TURN_RIGHT) ||
    (prev === ACTION_TURN_RIGHT && action === ACTION_TURN_LEFT);

  if (isOppositeTurn) {
    const margin = logits[action] - logits[prev];
    if (margin < 0.38) {
      const toBallAngle = Math.atan2(
        state.ball.position.y - tank.position.y,
        state.ball.position.x - tank.position.x
      );
      const errToBall = Math.abs(normalizeAngle(toBallAngle - tank.angle));
      action = errToBall < 0.30 ? ACTION_FORWARD : prev;
    }
  }

  // 2. Non-timid off-ball anti-ramming shield
  const opponent = state.tanks.find((cand) => cand.team !== team);
  if (opponent && (action === ACTION_FORWARD || action === ACTION_REVERSE)) {
    action = filterOffBallRamming(tank, opponent, state.ball.position, action, memory.lastAction);
  }

  // 3. Fork-dribble goal-cone steering refinement:
  // When the ball is already captured inside the parabolic fork pocket and we are driving FORWARD
  // toward the opponent end wall, ensure our heading ray actually points inside the target goal cone
  // (critical for shifted/narrow goals or long-range dribbles where 10-15 deg error misses the posts!).
  if (action === ACTION_FORWARD) {
    const targetGoal = targetGoalForTeam(state.config, team);
    const cosA = Math.cos(tank.angle);
    const sinA = Math.sin(tank.angle);
    const dxB = state.ball.position.x - tank.position.x;
    const dyB = state.ball.position.y - tank.position.y;
    const pocketX = dxB * cosA + dyB * sinA - 51.6 * tank.spec.geometryScale;
    const pocketY = -dxB * sinA + dyB * cosA;

    if (
      pocketX >= -6 &&
      pocketX <= state.ball.radius + 18 &&
      Math.abs(pocketY) <= 30 * tank.spec.geometryScale
    ) {
      const aimY = computeOpenGoalAimY(state, team, targetGoal);
      const goalDx = targetGoal.x - state.ball.position.x;
      const goalDy = aimY - state.ball.position.y;
      const goalDist = Math.hypot(goalDx, goalDy);
      if (goalDist > 55) {
        const aimErr = normalizeAngle(Math.atan2(goalDy, goalDx) - tank.angle);
        const safeHalf = Math.max(24, targetGoal.width * 0.32 - state.ball.radius);
        const coneTol = Math.min(0.16, Math.max(0.055, Math.atan2(safeHalf, goalDist)));
        if (Math.abs(aimErr) > coneTol && Math.abs(aimErr) < 0.75) {
          action = aimErr > 0 ? ACTION_TURN_RIGHT : ACTION_TURN_LEFT;
        }
      }
    }
  }

  recordMemoryTick(memory, action, tank);
  return action;
}

/**
 * Full geometric controller used both as the standalone `Traditional AI` opponent
 * and as the Stage-0 expert demonstration policy for open-field states.
 */
export function geometricTacticalAction(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>,
  memory: HybridFsmMemory,
  rollingFrictionEst = state.config.ballRollingFriction
): number {
  const override = evaluateFsmOverride(state, team, tank, memory, rollingFrictionEst);
  if (override.handled) {
    return override.actionIndex;
  }

  return geometricOpenFieldAction(state, team, tank, memory);
}

export function geometricOpenFieldAction(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>,
  memory: HybridFsmMemory
): number {
  const { config, ball } = state;
  const attackSign = team === 'red' ? 1 : -1;
  const targetGoal = targetGoalForTeam(config, team);
  const ownGoal = ownGoalForTeam(config, team);
  const opponent = state.tanks.find((cand) => cand.team !== team);

  // Urgent defensive intercept when fast shot threatens own goal
  const incomingSpeed = -ball.velocity.x * attackSign;
  const distOwnX = (ball.position.x - ownGoal.x) * attackSign;
  let desired: Vec2;
  let pushingGoal = false;

  if (
    incomingSpeed > 85 &&
    distOwnX < config.fieldLength * 0.46 &&
    Math.abs(ball.position.y - ownGoal.centerY) < ownGoal.width * 0.95
  ) {
    const guardX = ownGoal.x + attackSign * Math.max(105, tank.rearReach + 60);
    const tInt = clamp(((ball.position.x - guardX) * attackSign) / incomingSpeed, 0, 0.75);
    const intY = clamp(
      ball.position.y + ball.velocity.y * tInt,
      ownGoal.centerY - ownGoal.width * 0.46,
      ownGoal.centerY + ownGoal.width * 0.46
    );
    desired = clampPoint({ x: guardX, y: intY }, config, tank, false);
  } else {
    const aimY = computeOpenGoalAimY(state, team, targetGoal);
    const goalAim: Vec2 = { x: targetGoal.x, y: aimY };
    const shotVec = unitVec(ball.position, goalAim, attackSign);
    const pocketReach = 51.6 * tank.spec.geometryScale;
    const setupDist = pocketReach + ball.radius + 22;

    const toBx = ball.position.x - tank.position.x;
    const toBy = ball.position.y - tank.position.y;
    const fwdAlongShot = toBx * shotVec.x + toBy * shotVec.y;
    const latFromShot = Math.abs(-toBx * shotVec.y + toBy * shotVec.x);
    const shotHeadingErr = Math.abs(
      normalizeAngle(Math.atan2(shotVec.y, shotVec.x) - tank.angle)
    );

    if (
      fwdAlongShot > pocketReach * 0.4 &&
      latFromShot < tank.chassisWidth * 0.4 + ball.radius * 0.5 &&
      shotHeadingErr < 0.36
    ) {
      desired = goalAim;
      pushingGoal = true;
    } else {
      desired = {
        x: ball.position.x - shotVec.x * setupDist,
        y: ball.position.y - shotVec.y * setupDist
      };
      if (opponent && !pushingGoal) {
        desired = detourAroundOpponent(tank, opponent, desired, ball.position, config);
      }
      desired = clampPoint(desired, config, tank, false);
    }
  }

  let act = driveTowardPoint(tank, desired, ball.position, pushingGoal, memory.lastAction);
  if (opponent && (act === ACTION_FORWARD || act === ACTION_REVERSE)) {
    act = filterOffBallRamming(tank, opponent, ball.position, act, memory.lastAction);
  }
  recordMemoryTick(memory, act, tank);
  return act;
}

// ======================= INTERNAL FSM HELPERS =======================

function commitFsm(
  memory: HybridFsmMemory,
  mode: HybridMode,
  actionIndex: number,
  tank: Readonly<Tank>
): FsmOverrideResult {
  memory.mode = mode;
  recordMemoryTick(memory, actionIndex, tank);
  return {
    handled: true,
    mode,
    actionIndex
  };
}

function recordMemoryTick(memory: HybridFsmMemory, action: number, tank: Readonly<Tank>): void {
  memory.lastAction = action;
  memory.recentActions.push(action);
  if (memory.recentActions.length > 10) {
    memory.recentActions.shift();
  }
  if (!memory.anchorPos) {
    memory.anchorPos = { ...tank.position };
    memory.anchorAngle = tank.angle;
    memory.ticksSinceAnchor = 0;
  } else {
    memory.ticksSinceAnchor += 1;
    if (memory.ticksSinceAnchor >= 8) {
      memory.anchorPos = { ...tank.position };
      memory.anchorAngle = tank.angle;
      memory.ticksSinceAnchor = 0;
    }
  }
}

function detectStallOrOscillation(tank: Readonly<Tank>, memory: HybridFsmMemory): boolean {
  const recent = memory.recentActions;
  if (recent.length < 7 || !memory.anchorPos) {
    return false;
  }

  const movedDist = Math.hypot(
    tank.position.x - memory.anchorPos.x,
    tank.position.y - memory.anchorPos.y
  );

  // 1) Flip-flop oscillation (e.g. LEFT -> RIGHT -> LEFT -> RIGHT with tiny displacement)
  let turnFlips = 0;
  let driveFlips = 0;
  let lastTurn = 0;
  let lastDrive = 0;
  for (let i = Math.max(0, recent.length - 8); i < recent.length; i += 1) {
    const a = recent[i];
    if (a === ACTION_TURN_LEFT || a === ACTION_TURN_RIGHT) {
      if (lastTurn !== 0 && lastTurn !== a) {
        turnFlips += 1;
      }
      lastTurn = a;
    } else if (a === ACTION_FORWARD || a === ACTION_REVERSE) {
      if (lastDrive !== 0 && lastDrive !== a) {
        driveFlips += 1;
      }
      lastDrive = a;
    }
  }
  if ((turnFlips >= 3 || driveFlips >= 3) && movedDist < 38) {
    return true;
  }

  // 2) Physical wall/clinch stall (motors active for >= 6 of last 7 ticks, barely moved or turned)
  if (memory.ticksSinceAnchor >= 6) {
    const activeCount = recent.slice(-7).filter((a) => a !== ACTION_STOP).length;
    const turned = Math.abs(normalizeAngle(tank.angle - memory.anchorAngle));
    if (activeCount >= 6 && movedDist < 18 && turned < 0.24) {
      return true;
    }
  }

  return false;
}

function planUnstickEscape(
  state: Readonly<GameState>,
  tank: Readonly<Tank>,
  opponent: Readonly<Tank> | undefined,
  memory: HybridFsmMemory
): void {
  const { config, ball } = state;
  const cosA = Math.cos(tank.angle);
  const sinA = Math.sin(tank.angle);
  const probeDist = 52;

  const frontPt = { x: tank.position.x + cosA * probeDist, y: tank.position.y + sinA * probeDist };
  const rearPt = { x: tank.position.x - cosA * probeDist, y: tank.position.y - sinA * probeDist };

  const clearanceScore = (pt: Vec2): number => {
    const wallMargin = Math.min(pt.x, config.fieldLength - pt.x, pt.y, config.fieldWidth - pt.y);
    const oppMargin = opponent
      ? Math.hypot(pt.x - opponent.position.x, pt.y - opponent.position.y) - opponent.radius
      : 200;
    return Math.min(wallMargin, oppMargin * 0.85);
  };

  memory.unstickDriveAction =
    clearanceScore(frontPt) >= clearanceScore(rearPt) + 6 ? ACTION_FORWARD : ACTION_REVERSE;

  const ballBearing = normalizeAngle(
    Math.atan2(ball.position.y - tank.position.y, ball.position.x - tank.position.x) - tank.angle
  );
  memory.unstickTurnAction = ballBearing >= 0 ? ACTION_TURN_RIGHT : ACTION_TURN_LEFT;
  memory.unstickTicks = 6;
  memory.recentActions.length = 0;
  memory.anchorPos = { ...tank.position };
  memory.anchorAngle = tank.angle;
  memory.ticksSinceAnchor = 0;
}

function decideOwnEndwallClearance(
  state: Readonly<GameState>,
  _team: Team,
  tank: Readonly<Tank>,
  ownGoal: { x: number; centerY: number; width: number },
  opponent: Readonly<Tank> | undefined,
  memory: HybridFsmMemory
): number {
  const { config, ball } = state;
  const attackSign = ownGoal.x === 0 ? 1 : -1;

  // Choose outward Y direction away from own goal mouth, with hysteresis near goal center
  const offsetFromGoalY = ball.position.y - ownGoal.centerY;
  let outwardY: -1 | 1;
  if (Math.abs(offsetFromGoalY) > 16 || memory.lockedSide === 0) {
    outwardY = offsetFromGoalY >= 0 ? 1 : -1;
    memory.lockedSide = outwardY;
  } else {
    outwardY = memory.lockedSide;
  }

  const pocketOffset = 51.6 * tank.spec.geometryScale;
  const pocketWorldX = tank.position.x + Math.cos(tank.angle) * pocketOffset;
  const pocketWorldY = tank.position.y + Math.sin(tank.angle) * pocketOffset;
  const pocketToBallDist = Math.hypot(
    ball.position.x - pocketWorldX,
    ball.position.y - pocketWorldY
  );

  // Check whether a straight push along (tank -> ball) intersects our open goal mouth!
  const ux = ball.position.x - tank.position.x;
  const uy = ball.position.y - tank.position.y;
  let pushesIntoOwnGoal = false;
  if (ux * -attackSign > 2) {
    const tGoal = (ownGoal.x - ball.position.x) / ux;
    if (tGoal >= -0.2 && tGoal <= 8) {
      const impactY = ball.position.y + uy * Math.max(0, tGoal);
      if (Math.abs(impactY - ownGoal.centerY) < ownGoal.width * 0.5 + ball.radius * 0.85) {
        pushesIntoOwnGoal = true;
      }
    }
  }

  let target: Vec2;
  if (pocketToBallDist <= ball.radius + 22 && !pushesIntoOwnGoal) {
    // Phase 2 (Scoop & Counter-Attack): Fork already engaged ball against own endwall!
    // Pivot & drive outward into the open field so the crescent blade pries the ball off the wall!
    target = {
      x: clamp(ownGoal.x + attackSign * 280, 70, config.fieldLength - 70),
      y: clamp(ball.position.y + outwardY * 95, 58, config.fieldWidth - 58)
    };
  } else if (pushesIntoOwnGoal) {
    // Dangerous angle toward own goal mouth -> flank laterally without crossing ball into goal!
    const ballCloserToGoalLine = (tank.position.x - ball.position.x) * attackSign > -14;
    if (ballCloserToGoalLine) {
      const stageSide = tank.position.y <= ball.position.y ? -1 : 1;
      target = {
        x: clamp(ball.position.x - attackSign * 24, 50, config.fieldLength - 50),
        y: clamp(
          ball.position.y + stageSide * (tank.chassisWidth * 0.75 + ball.radius + 22),
          52,
          config.fieldWidth - 52
        )
      };
    } else {
      target = {
        x: clamp(ball.position.x + attackSign * 70, 50, config.fieldLength - 50),
        y: clamp(ball.position.y + outwardY * 90, 48, config.fieldWidth - 48)
      };
    }
  } else {
    // Phase 1 (Safe Goal-Side Approach): Ray misses own goal mouth -> drive decisively into ball!
    const onGoalMouthSide = (ball.position.y - tank.position.y) * outwardY > -16;
    if (!onGoalMouthSide) {
      target = {
        x: ownGoal.x + attackSign * Math.max(88, tank.chassisWidth * 0.95),
        y: clamp(ball.position.y - outwardY * 74, 54, config.fieldWidth - 54)
      };
    } else {
      target = {
        x: clamp(ball.position.x + attackSign * 18, 32, config.fieldLength - 32),
        y: clamp(ball.position.y + outwardY * 22, 38, config.fieldWidth - 38)
      };
    }
  }

  let act = driveTowardPoint(tank, target, ball.position, true, memory.lastAction);
  if (opponent && (act === ACTION_FORWARD || act === ACTION_REVERSE)) {
    act = filterOffBallRamming(tank, opponent, ball.position, act, memory.lastAction);
  }
  return act;
}

function decideWrongSideBypass(
  state: Readonly<GameState>,
  tank: Readonly<Tank>,
  opponent: Readonly<Tank> | undefined,
  attackSign: 1 | -1,
  memory: HybridFsmMemory
): number {
  const { config, ball } = state;

  if (memory.lockedSide === 0) {
    // Pick top (-1) vs bottom (+1) bypass lane with maximum room away from walls and opponent
    const topSpace = ball.position.y - 55;
    const botSpace = config.fieldWidth - 55 - ball.position.y;
    const tankPref = tank.position.y <= ball.position.y ? -50 : 50;
    const oppBias =
      opponent && Math.abs(opponent.position.x - ball.position.x) < 160
        ? opponent.position.y <= ball.position.y
          ? 70
          : -70
        : 0;
    const scoreBot = botSpace - topSpace + tankPref + oppBias;
    memory.lockedSide = scoreBot >= 0 ? 1 : -1;
  }

  const clearanceY = tank.chassisWidth * 0.82 + ball.radius + 26;
  const pocketReach = 51.6 * tank.spec.geometryScale;
  const behindX = clamp(
    ball.position.x - attackSign * (pocketReach + ball.radius + 32),
    58,
    config.fieldLength - 58
  );
  const bypassY = clamp(
    ball.position.y + memory.lockedSide * clearanceY,
    54,
    config.fieldWidth - 54
  );

  // Two-waypoint smooth arc: first clear Y if laterally overlapping ball, then drive back to behindX
  const stillOverlappingY =
    Math.abs(tank.position.y - ball.position.y) < tank.chassisWidth * 0.58 + ball.radius;
  const target: Vec2 = stillOverlappingY
    ? {
        x: clamp(tank.position.x - attackSign * 45, 58, config.fieldLength - 58),
        y: bypassY
      }
    : { x: behindX, y: bypassY };

  let act = driveTowardPoint(tank, target, ball.position, false, memory.lastAction);
  if (opponent && (act === ACTION_FORWARD || act === ACTION_REVERSE)) {
    act = filterOffBallRamming(tank, opponent, ball.position, act, memory.lastAction);
  }
  return act;
}

function decideWallScoop(
  state: Readonly<GameState>,
  _team: Team,
  tank: Readonly<Tank>,
  targetGoal: { x: number; centerY: number; width: number },
  opponent: Readonly<Tank> | undefined,
  attackSign: 1 | -1,
  memory: HybridFsmMemory
): number {
  const { config, ball } = state;
  const pocketReach = 51.6 * tank.spec.geometryScale;
  const pocketX = tank.position.x + Math.cos(tank.angle) * pocketReach;
  const pocketY = tank.position.y + Math.sin(tank.angle) * pocketReach;
  const pocketDist = Math.hypot(ball.position.x - pocketX, ball.position.y - pocketY);

  const nearAttackEndwall =
    (targetGoal.x - ball.position.x) * attackSign < ball.radius + 36 &&
    Math.abs(ball.position.y - targetGoal.centerY) > targetGoal.width * 0.48;

  let target: Vec2;
  let engaged = false;

  if (nearAttackEndwall) {
    // Ball is against the opponent's end wall outside the goalposts:
    // Sweep inward along/slightly off the end wall toward the front of the goal mouth!
    const towardGoalY = ball.position.y > targetGoal.centerY ? -1 : 1;
    const outerRoom =
      towardGoalY < 0 ? config.fieldWidth - ball.position.y : ball.position.y;

    if (pocketDist <= ball.radius + 22) {
      engaged = true;
      target = {
        x: clamp(targetGoal.x - attackSign * 78, 60, config.fieldLength - 60),
        y: targetGoal.centerY
      };
    } else if (outerRoom > tank.forkReach + 34) {
      // Approach from the outer side of the ball along the end wall so driving inward centering passes to goal mouth!
      const onOuterSide = (ball.position.y - tank.position.y) * towardGoalY > -10;
      target = onOuterSide
        ? {
            x: clamp(targetGoal.x - attackSign * 54, 52, config.fieldLength - 52),
            y: clamp(ball.position.y + towardGoalY * 45, 45, config.fieldWidth - 45)
          }
        : {
            x: clamp(targetGoal.x - attackSign * 72, 56, config.fieldLength - 56),
            y: clamp(ball.position.y - towardGoalY * 72, 48, config.fieldWidth - 48)
          };
    } else {
      // Tight corner: touch ball with fork from field side, then pocketDist branch pivots it out!
      engaged = true;
      target = {
        x: clamp(ball.position.x - attackSign * 16, 44, config.fieldLength - 44),
        y: clamp(ball.position.y + towardGoalY * 18, 44, config.fieldWidth - 44)
      };
    }
  } else {
    // Ball against top or bottom side wall: first clear to safe rotation Y (>= 86mm) if facing
    // into the wall, then glide parallel to the wall so the outer fork blade scoops the ball!
    const parallelErr = Math.abs(
      normalizeAngle((attackSign > 0 ? 0 : Math.PI) - tank.angle)
    );
    const safeApproachY = parallelErr > 0.55 ? 88 : 54;
    if (
      pocketDist < ball.radius + 28 &&
      (ball.position.x - tank.position.x) * attackSign > -6 &&
      parallelErr < 0.75
    ) {
      engaged = true;
      target = {
        x: targetGoal.x,
        y: clamp(targetGoal.centerY, 70, config.fieldWidth - 70)
      };
    } else {
      target = clampPoint(
        {
          x: ball.position.x - attackSign * (pocketReach + ball.radius + 32),
          y: ball.position.y < config.fieldWidth / 2 ? safeApproachY : config.fieldWidth - safeApproachY
        },
        config,
        tank,
        false
      );
    }
  }

  let act = driveTowardPoint(tank, target, ball.position, engaged, memory.lastAction);
  if (opponent && (act === ACTION_FORWARD || act === ACTION_REVERSE)) {
    act = filterOffBallRamming(tank, opponent, ball.position, act, memory.lastAction);
  }
  return act;
}

function isBallGuaranteedToScore(
  state: Readonly<GameState>,
  team: Team,
  targetGoal: { x: number; centerY: number; width: number },
  opponent: Readonly<Tank> | undefined,
  rollingFrictionEst: number
): boolean {
  const { ball } = state;
  const attackSign = team === 'red' ? 1 : -1;
  const vxTowardGoal = ball.velocity.x * attackSign;
  if (vxTowardGoal < 75) {
    return false;
  }

  const distX = (targetGoal.x - ball.position.x) * attackSign;
  const effFriction = Math.max(8, rollingFrictionEst);
  const effDamping = ballDampingForFriction(effFriction);
  const guaranteedRollDist = estimateBallStopDistance(vxTowardGoal, effFriction, effDamping);
  if (distX <= 0 || distX > Math.min(220, guaranteedRollDist * 0.72)) {
    return false;
  }

  // Do not coast early if an opponent goalkeeper is nearby and could still block it
  if (opponent) {
    const oppDistToGoalLine = (targetGoal.x - opponent.position.x) * attackSign;
    if (
      oppDistToGoalLine < distX + 60 &&
      Math.abs(opponent.position.y - targetGoal.centerY) < targetGoal.width * 0.75
    ) {
      return false;
    }
  }

  const projectedY = ball.position.y + ball.velocity.y * (distX / vxTowardGoal);
  const safeHalfMouth = Math.max(0, targetGoal.width * 0.36 - ball.radius * 0.5);
  return Math.abs(projectedY - targetGoal.centerY) <= safeHalfMouth;
}

function filterOffBallRamming(
  tank: Readonly<Tank>,
  opponent: Readonly<Tank>,
  ballPos: Vec2,
  proposedAction: number,
  lastAction: number
): number {
  const dxOpp = opponent.position.x - tank.position.x;
  const dyOpp = opponent.position.y - tank.position.y;
  const distOpp = Math.hypot(dxOpp, dyOpp);
  if (distOpp > tank.radius + opponent.radius + 22) {
    return proposedAction;
  }

  const cosA = Math.cos(tank.angle);
  const sinA = Math.sin(tank.angle);
  const oppLocalX = dxOpp * cosA + dyOpp * sinA;
  const oppLocalY = -dxOpp * sinA + dyOpp * cosA;

  const dxBall = ballPos.x - tank.position.x;
  const dyBall = ballPos.y - tank.position.y;
  const ballLocalX = dxBall * cosA + dyBall * sinA;
  const ballLocalY = -dxBall * sinA + dyBall * cosA;

  const corridorHalfW = (tank.chassisWidth + opponent.chassisWidth) * 0.48;

  // CRITICAL DISTINCTION: If the ball is in our forward fork lane AND the opponent is NOT
  // physically blocking between our fork and the ball, contesting the ball is legal & fearless!
  const ballInForkLane =
    ballLocalX > 8 &&
    ballLocalX < tank.forkReach + 115 &&
    Math.abs(ballLocalY) < tank.chassisWidth * 0.68;
  const oppBlockingBeforeBall =
    oppLocalX > 10 &&
    oppLocalX < ballLocalX + 12 &&
    Math.abs(oppLocalY) < corridorHalfW * 0.88;

  if (proposedAction === ACTION_FORWARD && ballInForkLane && !oppBlockingBeforeBall) {
    return ACTION_FORWARD;
  }

  if (
    proposedAction === ACTION_FORWARD &&
    oppLocalX > 0 &&
    Math.abs(oppLocalY) < corridorHalfW &&
    oppLocalX < tank.forkReach + opponent.chassisWidth * 0.58 + 16
  ) {
    if (lastAction === ACTION_TURN_LEFT || lastAction === ACTION_TURN_RIGHT) {
      return lastAction;
    }
    const turnRight = Math.abs(oppLocalY) > 8 ? oppLocalY < 0 : ballLocalY >= 0;
    return turnRight ? ACTION_TURN_RIGHT : ACTION_TURN_LEFT;
  }

  if (
    proposedAction === ACTION_REVERSE &&
    oppLocalX < 0 &&
    Math.abs(oppLocalY) < corridorHalfW * 0.95 &&
    -oppLocalX < tank.rearReach + opponent.chassisWidth * 0.58 + 16
  ) {
    if (lastAction === ACTION_TURN_LEFT || lastAction === ACTION_TURN_RIGHT) {
      return lastAction;
    }
    return oppLocalY >= 0 ? ACTION_TURN_LEFT : ACTION_TURN_RIGHT;
  }

  return proposedAction;
}

function detourAroundOpponent(
  tank: Readonly<Tank>,
  opponent: Readonly<Tank>,
  target: Vec2,
  ballPos: Vec2,
  config: Readonly<GameState['config']>
): Vec2 {
  // Never detour away from the ball if we are already closer to the ball than to the opponent
  const dBall = Math.hypot(ballPos.x - tank.position.x, ballPos.y - tank.position.y);
  const dOpp = Math.hypot(opponent.position.x - tank.position.x, opponent.position.y - tank.position.y);
  if (dBall < dOpp * 0.85) {
    return target;
  }

  const segX = target.x - tank.position.x;
  const segY = target.y - tank.position.y;
  const segLen = Math.hypot(segX, segY);
  if (segLen < 25) {
    return target;
  }

  const ux = segX / segLen;
  const uy = segY / segLen;
  const rx = opponent.position.x - tank.position.x;
  const ry = opponent.position.y - tank.position.y;
  const proj = rx * ux + ry * uy;
  if (proj <= 0 || proj >= segLen) {
    return target;
  }

  const perp = -rx * uy + ry * ux;
  const avoidR = tank.radius + opponent.radius + 22;
  if (Math.abs(perp) >= avoidR) {
    return target;
  }

  const pushSide = perp >= 0 ? -1 : 1;
  const mag = avoidR - Math.abs(perp) + 16;
  return {
    x: target.x - uy * pushSide * mag,
    y: clamp(
      target.y + ux * pushSide * mag,
      tank.chassisWidth * 0.58,
      config.fieldWidth - tank.chassisWidth * 0.58
    )
  };
}

function driveTowardPoint(
  tank: Readonly<Tank>,
  target: Vec2,
  ballPos: Vec2,
  engagedStrike: boolean,
  lastAction: number
): number {
  const dx = target.x - tank.position.x;
  const dy = target.y - tank.position.y;
  const dist = Math.hypot(dx, dy);

  if (!engagedStrike && dist < 12) {
    const faceErr = normalizeAngle(
      Math.atan2(ballPos.y - tank.position.y, ballPos.x - tank.position.x) - tank.angle
    );
    if (Math.abs(faceErr) < 0.14) {
      return ACTION_STOP;
    }
    return faceErr > 0 ? ACTION_TURN_RIGHT : ACTION_TURN_LEFT;
  }

  const desiredAngle = Math.atan2(dy, dx);
  const fwdErr = normalizeAngle(desiredAngle - tank.angle);
  const revErr = normalizeAngle(desiredAngle + Math.PI - tank.angle);

  if (
    !engagedStrike &&
    dist < tank.radius * 1.45 &&
    Math.abs(revErr) < 0.2 &&
    Math.abs(fwdErr) > Math.PI * 0.72
  ) {
    return ACTION_REVERSE;
  }

  // Hysteretic heading band: tighten angular tolerance proportionally to distance when shooting at goal!
  const baseTol = engagedStrike
    ? Math.min(0.15, Math.max(0.055, Math.atan2(48, Math.max(60, dist))))
    : dist > 180
      ? 0.24
      : 0.18;
  const tol = lastAction === ACTION_FORWARD ? baseTol + (engagedStrike ? 0.025 : 0.06) : baseTol;
  if (Math.abs(fwdErr) <= tol) {
    return ACTION_FORWARD;
  }

  return fwdErr > 0 ? ACTION_TURN_RIGHT : ACTION_TURN_LEFT;
}

function clampPoint(
  point: Vec2,
  config: Readonly<GameState['config']>,
  tank: Readonly<Tank>,
  allowGoalLine: boolean
): Vec2 {
  const mx = allowGoalLine ? 0 : Math.max(46, tank.rearReach + 6);
  const my = Math.max(45, tank.chassisWidth * 0.55);
  return {
    x: clamp(point.x, mx, config.fieldLength - mx),
    y: clamp(point.y, my, config.fieldWidth - my)
  };
}

function unitVec(from: Vec2, to: Vec2, fallbackX: 1 | -1): Vec2 {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const len = Math.hypot(dx, dy);
  if (len <= 1e-6) {
    return { x: fallbackX, y: 0 };
  }
  return { x: dx / len, y: dy / len };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}
