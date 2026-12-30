import {
  DEFAULT_ARENA_CONFIG,
  estimateBallStopDistance,
  ownGoalForTeam,
  targetGoalForTeam,
  type GameState,
  type Tank,
  type Team,
  type Vec2
} from '../game/model';
import { normalizeAngle } from '../game/simulation';
import type { TankCommand } from '../game/strategy';

/**
 * 64-dimensional arena-invariant, friction-adaptive & macro-tactical observation vector:
 * - 0..47:  Physical relative poses, velocities, wall clearances, 2-post goal cone & 2-step history
 * - 48..55: Shot-line alignment, fork-pocket capture indicator, wall proximity & turn streak
 * - 56..57: Online empirical ball rolling friction & predicted coast stopping distance
 * - 58..63: Macro Tactical Vision (goal-ray blocker clearance, best open goal corner,
 *           left-vs-right flank space, time-to-ball possession advantage, clinch stall timer,
 *           and topological opponent-in-corridor indicator)
 */
export const OBSERVATION_INPUT_COUNT = 64;

export type TankHistoryState = {
  prevCommand: TankCommand;
  prev2Command: TankCommand;
  prevPosition: Vec2 | null;
  prevAngle: number | null;
  turnStreak: number;
  prevTime: number | null;
  prevBallPos: Vec2 | null;
  prevBallSpeed: number | null;
  rollingFrictionEst: number;
  frictionSampleCount: number;
  /** Seconds spent in a low-velocity ball clinch / sandwich against opponent or wall. */
  clinchSeconds: number;
};

export function createInitialHistoryState(): TankHistoryState {
  return {
    prevCommand: { leftTrack: 0, rightTrack: 0 },
    prev2Command: { leftTrack: 0, rightTrack: 0 },
    prevPosition: null,
    prevAngle: null,
    turnStreak: 0,
    prevTime: null,
    prevBallPos: null,
    prevBallSpeed: null,
    rollingFrictionEst: DEFAULT_ARENA_CONFIG.ballRollingFriction,
    frictionSampleCount: 0,
    clinchSeconds: 0
  };
}

export type GoalLaneTopology = {
  /** Best minimum clearance (mm) from opponent chassis & fork across goal-mouth rays (999 if 1v0). */
  bestRayClearance: number;
  /** Goal-line Y coordinate of the best open ray. */
  bestAimY: number;
  /** True when opponent blocks all direct dribble/shot rays. */
  directLaneBlocked: boolean;
  /** Effective ray clearance threshold (mm) required for an unblocked shot. */
  blockThreshold: number;
  /** Velocity-predicted ray clearance (mm) to the top (-Y) vs bottom (+Y) safe goal corners. */
  topCornerClearance: number;
  bottomCornerClearance: number;
  /** Available bypass room (mm) on Attacking-Left (-attackSign * Y) vs Attacking-Right (+attackSign * Y). */
  leftFlankRoom: number;
  rightFlankRoom: number;
  /** World-Y sign (-1 = top, +1 = bottom) of the more open flanking corridor. */
  preferredFlankWorldY: -1 | 1;
  /** True when opponent lies longitudinally between ball and target goal. */
  oppInGoalCorridor: boolean;
};

const GOAL_RAY_OFFSETS = [-0.94, -0.71, -0.47, -0.24, 0, 0.24, 0.47, 0.71, 0.94] as const;

/**
 * Analyzes whole-field 2D shot-cone visibility & flanking corridors around the opponent's
 * instantaneous AND velocity-predicted chassis + front parabolic soccer fork.
 */
export function analyzeGoalLaneTopology(
  state: Readonly<GameState>,
  team: Team
): GoalLaneTopology {
  const { config, ball } = state;
  const attackSign = team === 'red' ? 1 : -1;
  const targetGoal = targetGoalForTeam(config, team);
  const opponent = state.tanks.find((cand) => cand.team !== team);
  const safeHalf = Math.max(18, targetGoal.width * 0.5 - ball.radius - 6);

  if (!opponent) {
    const halfW = config.fieldWidth * 0.5;
    return {
      bestRayClearance: 999,
      bestAimY: targetGoal.centerY,
      directLaneBlocked: false,
      blockThreshold: 64,
      topCornerClearance: 999,
      bottomCornerClearance: 999,
      leftFlankRoom: halfW,
      rightFlankRoom: halfW,
      preferredFlankWorldY: ball.position.y <= halfW ? 1 : -1,
      oppInGoalCorridor: false
    };
  }

  const oppGoalieZone = Math.max(76, opponent.chassisLength * 0.95 + 6);
  const oppDistGoalX = (targetGoal.x - opponent.position.x) * attackSign;
  const oppOnGoalLine = oppDistGoalX < oppGoalieZone;
  const forkOffset = 52 * opponent.spec.geometryScale;
  const cosO = Math.cos(opponent.angle);
  const sinO = Math.sin(opponent.angle);
  const oppForkCenter: Vec2 = {
    x: opponent.position.x + cosO * forkOffset,
    y: opponent.position.y + sinO * forkOffset
  };

  // Lead-predict moving opponent / goalkeeper over shot time-of-flight so sliding keepers
  // expose the far-post diagonal lane before finishing their lateral shift.
  const oppSpeed = Math.hypot(opponent.velocity.x, opponent.velocity.y);
  const ballGoalDist = Math.hypot(
    targetGoal.x - ball.position.x,
    targetGoal.centerY - ball.position.y
  );
  const predLeadSec = oppSpeed >= 12 ? clamp((ballGoalDist / 250) * 0.75, 0, 0.36) : 0;
  const oppPredPos: Vec2 =
    predLeadSec > 0
      ? {
          x: clamp(
            opponent.position.x + opponent.velocity.x * predLeadSec,
            36,
            config.fieldLength - 36
          ),
          y: clamp(
            opponent.position.y + opponent.velocity.y * predLeadSec,
            36,
            config.fieldWidth - 36
          )
        }
      : opponent.position;
  const oppPredFork: Vec2 =
    predLeadSec > 0
      ? {
          x: oppPredPos.x + cosO * forkOffset,
          y: oppPredPos.y + sinO * forkOffset
        }
      : oppForkCenter;

  // Outfield blockers have room behind them to flank wide outside fork tips; scale corridor margin
  // to both field width and goal width so narrow goals/compact tables open wing shots smoothly.
  const outfieldMargin = clamp(
    Math.min(config.fieldWidth * 0.145, targetGoal.width * 0.36) -
      opponent.chassisWidth * 0.5 -
      ball.radius +
      14,
    12,
    23
  );
  const blockThreshold =
    opponent.chassisWidth * 0.5 + ball.radius + (oppOnGoalLine ? 4 : outfieldMargin);

  const evalRayClearance = (aimY: number): number => {
    const goalPt = { x: targetGoal.x, y: aimY };
    const cNow = Math.min(
      segmentPointClearance(ball.position, goalPt, opponent.position),
      segmentPointClearance(ball.position, goalPt, oppForkCenter)
    );
    if (predLeadSec <= 0) {
      return cNow;
    }
    const cPred = Math.min(
      segmentPointClearance(ball.position, goalPt, oppPredPos),
      segmentPointClearance(ball.position, goalPt, oppPredFork)
    );
    return Math.min(cNow, 0.3 * cNow + 0.7 * cPred);
  };

  let bestClearance = -1;
  let bestScore = Number.NEGATIVE_INFINITY;
  let bestAimY = targetGoal.centerY;
  let topCornerClearance = 0;
  let bottomCornerClearance = 0;

  for (let i = 0; i < GOAL_RAY_OFFSETS.length; i += 1) {
    const frac = GOAL_RAY_OFFSETS[i];
    // Iterate in team-symmetric order (-attackSign -> +attackSign) so ties remain 100% mirror-symmetric!
    const aimY = targetGoal.centerY + frac * attackSign * safeHalf;
    const clearance = evalRayClearance(aimY);
    if (i === 0) {
      if (attackSign > 0) {
        topCornerClearance = clearance;
      } else {
        bottomCornerClearance = clearance;
      }
    } else if (i === GOAL_RAY_OFFSETS.length - 1) {
      if (attackSign > 0) {
        bottomCornerClearance = clearance;
      } else {
        topCornerClearance = clearance;
      }
    }
    // Prefer clearly unblocked rays; once > 110 mm clear, gently prefer closer to goal center
    const cappedClear = Math.min(clearance, 130);
    const centerBonus = (1 - Math.abs(frac)) * 12;
    const rayScore = cappedClear + (clearance >= blockThreshold ? centerBonus : 0);

    if (rayScore > bestScore) {
      bestScore = rayScore;
      bestClearance = clearance;
      bestAimY = aimY;
    }
  }

  const ballDistGoalX = (targetGoal.x - ball.position.x) * attackSign;
  const oppBetweenX = oppDistGoalX > -25 && oppDistGoalX < ballDistGoalX + 45;
  const oppInGoalCorridor =
    oppBetweenX &&
    Math.abs(opponent.position.y - ball.position.y) <
      Math.max(opponent.chassisWidth * 1.75, targetGoal.width * 0.68);

  const wallMargin = Math.max(44, opponent.chassisWidth * 0.55 + 12);
  const effMinOppY = Math.min(opponent.position.y, oppForkCenter.y, oppPredPos.y);
  const effMaxOppY = Math.max(opponent.position.y, oppForkCenter.y, oppPredPos.y);
  const topRoom = Math.max(0, effMinOppY - wallMargin);
  const botRoom = Math.max(0, config.fieldWidth - wallMargin - effMaxOppY);

  // Team-symmetric flank rooms: Attacking-Left is -attackSign in world Y
  const leftFlankRoom = attackSign > 0 ? topRoom : botRoom;
  const rightFlankRoom = attackSign > 0 ? botRoom : topRoom;

  // Prefer wing with more space around opponent, biased slightly toward ball's current side (100% 180-deg symmetric)
  const ballBiasLeft = (config.fieldWidth * 0.5 - ball.position.y) * attackSign * 0.18;
  const preferAttackLeft = leftFlankRoom + ballBiasLeft >= rightFlankRoom;
  const preferredFlankWorldY: -1 | 1 = (preferAttackLeft ? -attackSign : attackSign) as -1 | 1;

  return {
    bestRayClearance: bestClearance,
    bestAimY,
    directLaneBlocked: oppBetweenX && bestClearance < blockThreshold,
    blockThreshold,
    topCornerClearance,
    bottomCornerClearance,
    leftFlankRoom,
    rightFlankRoom,
    preferredFlankWorldY,
    oppInGoalCorridor
  };
}

function segmentPointClearance(a: Vec2, b: Vec2, p: Vec2): number {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const len = Math.hypot(abx, aby);
  if (len <= 1e-6) {
    return Math.hypot(p.x - a.x, p.y - a.y);
  }
  const ux = abx / len;
  const uy = aby / len;
  const apx = p.x - a.x;
  const apy = p.y - a.y;
  const proj = apx * ux + apy * uy;
  if (proj < -24 || proj > len + 20) {
    return 999;
  }
  const clampedProj = clamp(proj, 0, len);
  const cx = a.x + ux * clampedProj;
  const cy = a.y + uy * clampedProj;
  return Math.hypot(p.x - cx, p.y - cy);
}

/**
 * Updates online rolling-friction estimate and head-on clinch timer from observable kinematics.
 */
export function updateRollingFrictionEstimate(
  state: Readonly<GameState>,
  history: Readonly<TankHistoryState>
): { est: number; samples: number } {
  if (
    history.prevTime === null ||
    history.prevBallPos === null ||
    history.prevBallSpeed === null
  ) {
    return { est: history.rollingFrictionEst, samples: history.frictionSampleCount };
  }
  const dt = state.time - history.prevTime;
  if (dt < 0.025 || dt > 0.45) {
    return { est: history.rollingFrictionEst, samples: history.frictionSampleCount };
  }

  const { ball, config, tanks } = state;
  const curSpeed = Math.hypot(ball.velocity.x, ball.velocity.y);
  const prevSpeed = history.prevBallSpeed;
  if (prevSpeed <= 28 || curSpeed <= 3 || curSpeed >= prevSpeed - 1) {
    return { est: history.rollingFrictionEst, samples: history.frictionSampleCount };
  }

  const margin = ball.radius + 10;
  const awayNow =
    ball.position.x > margin &&
    ball.position.x < config.fieldLength - margin &&
    ball.position.y > margin &&
    ball.position.y < config.fieldWidth - margin;
  const awayPrev =
    history.prevBallPos.x > margin &&
    history.prevBallPos.x < config.fieldLength - margin &&
    history.prevBallPos.y > margin &&
    history.prevBallPos.y < config.fieldWidth - margin;
  if (!awayNow || !awayPrev) {
    return { est: history.rollingFrictionEst, samples: history.frictionSampleCount };
  }

  for (const tank of tanks) {
    const dist = Math.hypot(ball.position.x - tank.position.x, ball.position.y - tank.position.y);
    if (dist <= tank.radius + ball.radius + 14) {
      return { est: history.rollingFrictionEst, samples: history.frictionSampleCount };
    }
  }

  const meanV = 0.5 * (prevSpeed + curSpeed);
  const decel = (prevSpeed - curSpeed) / dt;
  const sampleC = clamp((decel - 0.2 * meanV) / (1 + 0.0108 * meanV), 12, 360);
  const alpha = history.frictionSampleCount === 0 ? 0.75 : 0.45;
  return {
    est: (1 - alpha) * history.rollingFrictionEst + alpha * sampleC,
    samples: history.frictionSampleCount + 1
  };
}

export function updateClinchTimer(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>,
  history: Readonly<TankHistoryState>
): number {
  const dt =
    history.prevTime !== null ? clamp(state.time - history.prevTime, 0, 0.35) : 0.1;
  if (history.prevTime === null) {
    return 0;
  }
  const ballSpeed = Math.hypot(state.ball.velocity.x, state.ball.velocity.y);
  const myPocketOffset = 51.6 * tank.spec.geometryScale;
  const myPocketX = tank.position.x + Math.cos(tank.angle) * myPocketOffset;
  const myPocketY = tank.position.y + Math.sin(tank.angle) * myPocketOffset;
  const dMePocket = Math.hypot(
    state.ball.position.x - myPocketX,
    state.ball.position.y - myPocketY
  );

  const opponent = state.tanks.find((cand) => cand.team !== team);
  let dOppPocket = 999;
  if (opponent) {
    const oppPocketOffset = 51.6 * opponent.spec.geometryScale;
    const oppPocketX = opponent.position.x + Math.cos(opponent.angle) * oppPocketOffset;
    const oppPocketY = opponent.position.y + Math.sin(opponent.angle) * oppPocketOffset;
    dOppPocket = Math.hypot(
      state.ball.position.x - oppPocketX,
      state.ball.position.y - oppPocketY
    );
  }

  const inSandwichClinch =
    ballSpeed < 28 &&
    dMePocket < state.ball.radius + 44 &&
    dOppPocket < state.ball.radius + 48;

  if (inSandwichClinch) {
    return Math.min(2.0, history.clinchSeconds + dt);
  }
  return Math.max(0, history.clinchSeconds - dt * 1.8);
}

export function computeOpenGoalAimY(state: Readonly<GameState>, team: Team): number {
  return analyzeGoalLaneTopology(state, team).bestAimY;
}

export function extractObservation(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>,
  history: Readonly<TankHistoryState> = createInitialHistoryState()
): number[] {
  const { config, ball } = state;
  const attackSign = team === 'red' ? 1 : -1;
  const arenaDiag = Math.hypot(config.fieldLength, config.fieldWidth) || 1000;
  const closeScale = Math.max(40, tank.forkReach + ball.radius);
  const pocketOffset = 51.6 * tank.spec.geometryScale;

  const targetGoal = targetGoalForTeam(config, team);
  const ownGoal = ownGoalForTeam(config, team);
  const topology = analyzeGoalLaneTopology(state, team);

  const cosA = Math.cos(tank.angle);
  const sinA = Math.sin(tank.angle);

  const toBody = (worldPoint: Vec2): Vec2 => {
    const dx = worldPoint.x - tank.position.x;
    const dy = worldPoint.y - tank.position.y;
    return {
      x: dx * cosA + dy * sinA,
      y: -dx * sinA + dy * cosA
    };
  };

  const vecToBody = (worldVec: Vec2): Vec2 => ({
    x: worldVec.x * cosA + worldVec.y * sinA,
    y: -worldVec.x * sinA + worldVec.y * cosA
  });

  // 1. Arena & geometry context (0..5)
  const f0 = clamp(config.fieldLength / 1500, 0, 2) - 0.65;
  const f1 = clamp(config.fieldWidth / 1000, 0, 2) - 0.75;
  const f2 = clamp(targetGoal.width / config.fieldWidth, 0, 1);
  const f3 = clamp(
    ((targetGoal.centerY - config.fieldWidth / 2) / (config.fieldWidth / 2)) * attackSign,
    -1,
    1
  );
  const f4 = clamp((ball.radius + tank.forkReach) / 120, 0, 2) - 0.78;
  const f5 = clamp(tank.chassisWidth / 100, 0, 2) - 0.83;

  // 2. Self pose, velocity in fixed physical units, and wall clearances (6..15)
  const normX = ((tank.position.x - config.fieldLength / 2) / (config.fieldLength / 2)) * attackSign;
  const normY = ((tank.position.y - config.fieldWidth / 2) / (config.fieldWidth / 2)) * attackSign;
  const attackAngle = team === 'red' ? tank.angle : normalizeAngle(Math.PI - tank.angle);
  const attackHeadingCos = Math.cos(attackAngle);
  const attackHeadingSin = team === 'red' ? Math.sin(tank.angle) : -Math.sin(tank.angle);

  const bodyVel = vecToBody(tank.velocity);
  const vForwardNorm = clamp(bodyVel.x / 200, -1.5, 1.5);
  const vLateralNorm = clamp(bodyVel.y / 200, -1.5, 1.5);
  const omegaNorm = clamp(tank.angularVelocity / 3.0, -1.5, 1.5);

  const distAttackWall =
    (team === 'red' ? config.fieldLength - tank.position.x : tank.position.x) / config.fieldLength;
  const distOwnWall = 1 - distAttackWall;
  const distTopWall = tank.position.y / config.fieldWidth;
  const distBottomWall = (config.fieldWidth - tank.position.y) / config.fieldWidth;
  const distLeftSideWall = team === 'red' ? distTopWall : distBottomWall;

  // 3. Ball relative to tank & parabolic fork pocket (16..25)
  const ballBody = toBody(ball.position);
  const dMeBall = Math.hypot(ballBody.x, ballBody.y);
  const ballMacroF = clamp(ballBody.x / arenaDiag, -1, 1);
  const ballMacroL = clamp(ballBody.y / arenaDiag, -1, 1);
  const ballCloseF = clamp(ballBody.x / closeScale, -1, 1);
  const ballCloseL = clamp(ballBody.y / closeScale, -1, 1);

  const pocketDx = ballBody.x - pocketOffset;
  const pocketDy = ballBody.y;
  const pocketDist = Math.hypot(pocketDx, pocketDy) || 1e-6;
  const pocketF = clamp(pocketDx / (ball.radius * 3), -1, 1);
  const pocketL = clamp(pocketDy / (tank.chassisWidth * 0.5), -1, 1);
  const pocketBearingCos = pocketDx / pocketDist;
  const pocketBearingSin = pocketDy / pocketDist;

  const ballVelBody = vecToBody(ball.velocity);
  const ballVelF = clamp(ballVelBody.x / 320, -1, 1);
  const ballVelL = clamp(ballVelBody.y / 320, -1, 1);

  // 4. Target goalposts & own goal center in body frame + ball-to-goal distance (26..35)
  const targetLeftPost: Vec2 = {
    x: targetGoal.x,
    y: targetGoal.centerY - attackSign * (targetGoal.width / 2)
  };
  const targetRightPost: Vec2 = {
    x: targetGoal.x,
    y: targetGoal.centerY + attackSign * (targetGoal.width / 2)
  };
  const targetCenter: Vec2 = { x: targetGoal.x, y: targetGoal.centerY };
  const ownCenter: Vec2 = { x: ownGoal.x, y: ownGoal.centerY };

  const tgCenterB = bearingAndDist(toBody(targetCenter), arenaDiag);
  const tgLeftB = bearing(toBody(targetLeftPost));
  const tgRightB = bearing(toBody(targetRightPost));
  const ogCenterB = bearingAndDist(toBody(ownCenter), arenaDiag);

  const ballToGoalDx = targetCenter.x - ball.position.x;
  const ballToGoalDy = targetCenter.y - ball.position.y;
  const ballToGoalDist = Math.hypot(ballToGoalDx, ballToGoalDy) || 1;

  // 5. Opponent state & clearance (36..41)
  const opponent = nearestOpponent(state, team, tank);
  let hasOpp = 0;
  let oppMacroF = 1;
  let oppMacroL = 0;
  let oppCloseB = { cos: -1, sin: 0 };
  let oppClearance = 1;
  let dOppBall = arenaDiag;
  if (opponent) {
    hasOpp = 1;
    const oppBody = toBody(opponent.position);
    oppMacroF = clamp(oppBody.x / arenaDiag, -1, 1);
    oppMacroL = clamp(oppBody.y / arenaDiag, -1, 1);
    oppCloseB = bearing(oppBody);
    const centerDist = Math.hypot(oppBody.x, oppBody.y);
    const airGap = centerDist - tank.radius - opponent.radius;
    oppClearance = clamp(airGap / 160, -1, 1);
    dOppBall = Math.hypot(
      ball.position.x - opponent.position.x,
      ball.position.y - opponent.position.y
    );
  }

  // 6. Short command & motion history (42..47)
  let stepForwardDelta = 0;
  let stepAngleDelta = 0;
  if (history.prevPosition && history.prevAngle !== null) {
    const moveWorld = {
      x: tank.position.x - history.prevPosition.x,
      y: tank.position.y - history.prevPosition.y
    };
    const moveBody = vecToBody(moveWorld);
    stepForwardDelta = clamp(moveBody.x / 25, -1, 1);
    stepAngleDelta = clamp(normalizeAngle(tank.angle - history.prevAngle) / 0.35, -1, 1);
  }

  // 7. Shot-line, fork-capture & anti-oscillation features (48..55)
  const openAimY = topology.bestAimY;
  const openShotDx = targetGoal.x - ball.position.x;
  const openShotDy = openAimY - ball.position.y;
  const openShotLen = Math.hypot(openShotDx, openShotDy) || 1;
  const shotUx = openShotDx / openShotLen;
  const shotUy = openShotDy / openShotLen;
  const shotAngle = Math.atan2(shotUy, shotUx);
  const relShotAngle = normalizeAngle(shotAngle - tank.angle);
  const shotAlignCos = Math.cos(relShotAngle);
  const shotAlignSin = Math.sin(relShotAngle);

  const pocketWorldX = tank.position.x + cosA * pocketOffset;
  const pocketWorldY = tank.position.y + sinA * pocketOffset;
  const pocketToBallX = ball.position.x - pocketWorldX;
  const pocketToBallY = ball.position.y - pocketWorldY;

  const behindBallScore = clamp((pocketToBallX * shotUx + pocketToBallY * shotUy) / 140, -1, 1);
  const lateralShotLineError = clamp(
    (-pocketToBallX * shotUy + pocketToBallY * shotUx) / 80,
    -1,
    1
  );
  const openGoalAimOffset = clamp(
    ((openAimY - targetGoal.centerY) / Math.max(20, targetGoal.width * 0.5)) * attackSign,
    -1,
    1
  );

  const inPocketX = pocketDx >= -6 && pocketDx <= ball.radius + 22;
  const inPocketY = Math.abs(pocketDy) <= 36 * tank.spec.geometryScale;
  const ballInForkPocket =
    inPocketX && inPocketY
      ? clamp(1 - Math.hypot(pocketDx - ball.radius, pocketDy) / 48, 0, 1)
      : 0;

  const minBallWall = Math.min(
    ball.position.x,
    config.fieldLength - ball.position.x,
    ball.position.y,
    config.fieldWidth - ball.position.y
  );
  const ballWallProximity = 1 - clamp((minBallWall - ball.radius) / 75, 0, 1);
  const turnStreakNorm = clamp(history.turnStreak / 6, -1, 1);

  // 8. Online empirical ball rolling friction & predicted stopping distance (56..57)
  const ballSpeed = Math.hypot(ball.velocity.x, ball.velocity.y);
  const rollingFrictionNorm = clamp(history.rollingFrictionEst / 150 - 0.8, -1, 1.5);
  const predictedStopDist = estimateBallStopDistance(ballSpeed, history.rollingFrictionEst);
  const ballStopDistNorm = clamp(predictedStopDist / arenaDiag, 0, 1);

  // 9. Macro Tactical Vision features (58..63)
  const bestRayClearanceNorm = clamp((topology.bestRayClearance - 72) / 90, -1, 1);
  const bestUnblockedAimNorm = openGoalAimOffset;
  const leftVsRightFlankNorm = clamp(
    (topology.leftFlankRoom - topology.rightFlankRoom) / (config.fieldWidth * 0.45),
    -1,
    1
  );
  const possessionAdvantageNorm = opponent ? clamp((dOppBall - dMeBall) / 280, -1, 1) : 1;
  const clinchStallNorm = clamp(history.clinchSeconds / 0.8, 0, 1.5);
  const oppBlockingCorridor = topology.directLaneBlocked ? 1 : topology.oppInGoalCorridor ? 0.5 : 0;

  return [
    f0,
    f1,
    f2,
    f3,
    f4,
    f5,
    clamp(normX, -1, 1),
    clamp(normY, -1, 1),
    attackHeadingCos,
    attackHeadingSin,
    vForwardNorm,
    vLateralNorm,
    omegaNorm,
    clamp(distAttackWall, 0, 1),
    clamp(distOwnWall, 0, 1),
    clamp(distLeftSideWall * 2 - 1, -1, 1),
    ballMacroF,
    ballMacroL,
    ballCloseF,
    ballCloseL,
    pocketF,
    pocketL,
    pocketBearingCos,
    pocketBearingSin,
    ballVelF,
    ballVelL,
    tgCenterB.cos,
    tgCenterB.sin,
    tgCenterB.dist,
    tgLeftB.cos,
    tgLeftB.sin,
    tgRightB.cos,
    tgRightB.sin,
    ogCenterB.cos,
    ogCenterB.sin,
    clamp(ballToGoalDist / arenaDiag, 0, 1),
    hasOpp,
    oppMacroF,
    oppMacroL,
    oppCloseB.cos,
    oppCloseB.sin,
    oppClearance,
    history.prevCommand.leftTrack,
    history.prevCommand.rightTrack,
    history.prev2Command.leftTrack,
    history.prev2Command.rightTrack,
    stepForwardDelta,
    stepAngleDelta,
    shotAlignCos,
    shotAlignSin,
    behindBallScore,
    lateralShotLineError,
    openGoalAimOffset,
    ballInForkPocket,
    ballWallProximity,
    turnStreakNorm,
    rollingFrictionNorm,
    ballStopDistNorm,
    bestRayClearanceNorm,
    bestUnblockedAimNorm,
    leftVsRightFlankNorm,
    possessionAdvantageNorm,
    clinchStallNorm,
    oppBlockingCorridor
  ];
}

function nearestOpponent(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>
): Tank | undefined {
  let best: Tank | undefined;
  let bestDistSq = Number.POSITIVE_INFINITY;
  for (const candidate of state.tanks) {
    if (candidate.team === team) {
      continue;
    }
    const dx = candidate.position.x - tank.position.x;
    const dy = candidate.position.y - tank.position.y;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestDistSq) {
      bestDistSq = d2;
      best = candidate;
    }
  }
  return best;
}

function bearing(local: Vec2): { cos: number; sin: number } {
  const dist = Math.hypot(local.x, local.y) || 1e-6;
  return {
    cos: local.x / dist,
    sin: local.y / dist
  };
}

function bearingAndDist(local: Vec2, scale: number): { cos: number; sin: number; dist: number } {
  const dist = Math.hypot(local.x, local.y);
  if (dist <= 1e-6) {
    return { cos: 1, sin: 0, dist: 0 };
  }
  return {
    cos: local.x / dist,
    sin: local.y / dist,
    dist: clamp(dist / scale, 0, 1)
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}
