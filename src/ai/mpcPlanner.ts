import {
  ballDampingForFriction,
  cloneState,
  estimateBallStopDistance,
  ownGoalForTeam,
  targetGoalForTeam,
  type GameState,
  type Tank,
  type Team,
  type Vec2
} from '../game/model';
import { normalizeAngle, stepGame } from '../game/simulation';
import type { CommandMap } from '../game/strategy';
import {
  analyzeGoalLaneTopology,
  type GoalLaneTopology,
  type TankHistoryState
} from './observation';
import {
  ACTION_FORWARD,
  ACTION_REVERSE,
  ACTION_STOP,
  ACTION_TURN_LEFT,
  ACTION_TURN_RIGHT,
  actionIndexToCommand
} from './policyActions';
import {
  TACTIC_DIRECT_STRIKE,
  TACTIC_FLANK_LEFT,
  TACTIC_FLANK_RIGHT,
  TACTIC_GOALSIDE_INTERCEPT,
  TACTIC_PRY_LEFT,
  TACTIC_PRY_RIGHT
} from './policyNetwork';

const HORIZON_STEPS = 13;
const SUBSTEPS_PER_MACRO = 6;
const LOOKAHEAD_DT = 1 / 60;
const LOOKAHEAD_COLLISION_ITERS = 2;

const F = ACTION_FORWARD;
const B = ACTION_REVERSE;
const L = ACTION_TURN_LEFT;
const R = ACTION_TURN_RIGHT;
const S = ACTION_STOP;

const TURN_TICKS_SPECTRUM = [1, 2, 3, 4, 5, 7, 9, 11] as const;

function buildStaticCandidatePlans(): readonly (readonly number[])[] {
  const plans: number[][] = [
    Array(HORIZON_STEPS).fill(F),
    Array(HORIZON_STEPS).fill(B)
  ];

  // Turn-then-drive spectrum covering fine (~15 deg) through full (~165 deg) pivots
  for (const k of TURN_TICKS_SPECTRUM) {
    plans.push([...Array(k).fill(L), ...Array(HORIZON_STEPS - k).fill(F)]);
    plans.push([...Array(k).fill(R), ...Array(HORIZON_STEPS - k).fill(F)]);
  }

  // High-speed curving dribble arcs (steer smoothly while preserving forward velocity!)
  plans.push([F, L, F, F, L, F, F, F, F, F, F, F, F]);
  plans.push([F, R, F, F, R, F, F, F, F, F, F, F, F]);
  plans.push([F, F, L, F, F, L, F, F, L, F, F, F, F]);
  plans.push([F, F, R, F, F, R, F, F, R, F, F, F, F]);

  // Non-holonomic Reverse-J wall/clinch backoff -> turn -> forward scoop
  plans.push([B, B, B, L, L, L, L, F, F, F, F, F, F]);
  plans.push([B, B, B, R, R, R, R, F, F, F, F, F, F]);
  plans.push([B, B, B, B, L, L, L, L, L, L, F, F, F]);
  plans.push([B, B, B, B, R, R, R, R, R, R, F, F, F]);

  // Early, mid, and late approach-then-hook crescent-fork strikes
  plans.push([F, F, L, L, L, L, F, F, F, F, F, F, F]);
  plans.push([F, F, R, R, R, R, F, F, F, F, F, F, F]);
  plans.push([F, F, F, F, L, L, L, L, F, F, F, F, F]);
  plans.push([F, F, F, F, R, R, R, R, F, F, F, F, F]);
  plans.push([F, F, F, F, F, F, L, L, L, F, F, F, F]);
  plans.push([F, F, F, F, F, F, R, R, R, F, F, F, F]);

  // Non-holonomic S-curves (flanking dribbles & parallel wall parking!)
  plans.push([L, L, L, F, F, F, F, R, R, R, R, F, F]);
  plans.push([R, R, R, F, F, F, F, L, L, L, L, F, F]);
  plans.push([L, L, F, F, F, R, R, R, R, R, F, F, F]);
  plans.push([R, R, F, F, F, L, L, L, L, L, F, F, F]);

  return plans;
}

const STATIC_CANDIDATE_PLANS: readonly (readonly number[])[] = buildStaticCandidatePlans();

const POSE_PARKING_PLANS: readonly (readonly number[])[] = [
  Array(HORIZON_STEPS).fill(S),
  [L, ...Array(HORIZON_STEPS - 1).fill(S)],
  [R, ...Array(HORIZON_STEPS - 1).fill(S)],
  [L, L, ...Array(HORIZON_STEPS - 2).fill(S)],
  [R, R, ...Array(HORIZON_STEPS - 2).fill(S)],
  [L, L, L, L, ...Array(HORIZON_STEPS - 4).fill(S)],
  [R, R, R, R, ...Array(HORIZON_STEPS - 4).fill(S)],
  [F, F, F, ...Array(HORIZON_STEPS - 3).fill(S)]
];

export type MpcPlannerMemory = {
  prevBestPlan: number[] | null;
  lastAction: number;
  activeTactic: number;
  tacticHoldTicks: number;
  stagnantAnchorPos: Vec2 | null;
  stagnantAnchorBall: Vec2 | null;
  stagnantAnchorAngle: number;
  stagnantTicks: number;
  macroAnchorPos: Vec2 | null;
  macroAnchorBall: Vec2 | null;
  macroTicks: number;
  escapeQueue: number[];
};

export function createMpcPlannerMemory(): MpcPlannerMemory {
  return {
    prevBestPlan: null,
    lastAction: ACTION_STOP,
    activeTactic: TACTIC_DIRECT_STRIKE,
    tacticHoldTicks: 0,
    stagnantAnchorPos: null,
    stagnantAnchorBall: null,
    stagnantAnchorAngle: 0,
    stagnantTicks: 0,
    macroAnchorPos: null,
    macroAnchorBall: null,
    macroTicks: 0,
    escapeQueue: []
  };
}

export type TacticalSubgoalSpec = {
  tactic: number;
  /** Unobstructed geodesic waypoint or open goal-corner point the ball should move toward. */
  ballTarget: Vec2;
  /** Half-width (mm) of valid open goal-mouth scoring interval around `ballTarget.y` (0 for point waypoints). */
  goalMouthHalfWidth: number;
  /** Collision-free SE(2) configuration-space pose for the tank to achieve that ball motion. */
  tankPose: {
    x: number;
    y: number;
    angle: number;
    isCornerOrPry: boolean;
  };
  /** True when executing a defensive intercept rather than pushing ball immediately. */
  isDefensiveShadow: boolean;
  /** True while backing/stepping out to the flank before striking laterally into a fork clinch. */
  isClinchDisengageStage: boolean;
  avoidOpponentForkTrap: boolean;
};

export type MpcPlanOptions = {
  tacticalLogits: readonly number[];
  rollingFrictionEst: number;
  history: Readonly<TankHistoryState>;
  memory: MpcPlannerMemory;
};

/**
 * Selects the Macro Tactical Intent (combining Tier-1 RL Policy logits with topological commitment
 * hysteresis & clinch emergency triggers) and executes Tier-2/3 SE(2) Physics-Rollout MPC.
 */
export function planPhysicsGuidedAction(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>,
  options: MpcPlanOptions
): number {
  const { memory, rollingFrictionEst, tacticalLogits, history } = options;
  const targetGoal = targetGoalForTeam(state.config, team);
  const opponent = state.tanks.find((cand) => cand.team !== team);

  // 1. Battery-saving coast check when shot already has sufficient momentum to beat turf friction
  if (isShotGuaranteedToCoastIn(state, team, targetGoal, opponent, rollingFrictionEst)) {
    memory.escapeQueue.length = 0;
    memory.stagnantTicks = 0;
    memory.prevBestPlan = Array(HORIZON_STEPS).fill(S);
    memory.lastAction = ACTION_STOP;
    return ACTION_STOP;
  }

  // 2. Committed physical deadlock-escape reflex if tank + ball stagnated for >= 1.2s
  if (memory.escapeQueue.length > 0) {
    const nextEsc = memory.escapeQueue.shift() ?? ACTION_REVERSE;
    memory.prevBestPlan = null;
    memory.lastAction = nextEsc;
    return nextEsc;
  }

  const topology = analyzeGoalLaneTopology(state, team);
  const chosenTactic = selectCommittedTactic(
    state,
    team,
    tank,
    topology,
    tacticalLogits,
    history,
    memory
  );

  const subgoal = buildTacticalSubgoal(state, team, tank, chosenTactic, topology);

  if (updateStagnationWatchdog(state, tank, opponent, subgoal, memory)) {
    const firstEsc = memory.escapeQueue.shift() ?? ACTION_REVERSE;
    memory.prevBestPlan = null;
    memory.lastAction = firstEsc;
    return firstEsc;
  }
  const effFriction = Math.max(10, rollingFrictionEst);
  const effDamping = ballDampingForFriction(effFriction);

  const candidates: { plan: readonly number[]; bonus: number }[] = [];
  for (let i = 0; i < STATIC_CANDIDATE_PLANS.length; i += 1) {
    const plan = STATIC_CANDIDATE_PLANS[i];
    const firstMatchBonus =
      plan[0] === memory.lastAction && plan[0] !== ACTION_STOP ? 0.022 : 0;
    candidates.push({ plan, bonus: firstMatchBonus });
  }

  if (subgoal.isDefensiveShadow || subgoal.isClinchDisengageStage) {
    for (let i = 0; i < POSE_PARKING_PLANS.length; i += 1) {
      candidates.push({ plan: POSE_PARKING_PLANS[i], bonus: 0 });
    }
  }

  if (memory.prevBestPlan && memory.prevBestPlan.length === HORIZON_STEPS) {
    const tail = memory.prevBestPlan[HORIZON_STEPS - 1];
    const shifted = [...memory.prevBestPlan.slice(1), tail];
    if (
      shifted[0] !== ACTION_STOP ||
      subgoal.isDefensiveShadow ||
      subgoal.isClinchDisengageStage
    ) {
      candidates.push({
        plan: shifted,
        bonus: shifted[0] === ACTION_STOP ? 0.01 : 0.048
      });
    }
  }

  let bestScore = Number.NEGATIVE_INFINITY;
  let bestPlan: readonly number[] = STATIC_CANDIDATE_PLANS[0];

  for (let i = 0; i < candidates.length; i += 1) {
    const cand = candidates[i];
    const score = evaluateRollout(
      state,
      team,
      tank.id,
      cand.plan,
      subgoal,
      effFriction,
      effDamping
    );
    const total = score + cand.bonus;
    if (total > bestScore) {
      bestScore = total;
      bestPlan = cand.plan;
    }
  }

  const chosenAction = bestPlan[0] ?? ACTION_FORWARD;
  memory.prevBestPlan = [...bestPlan];
  memory.lastAction = chosenAction;
  return chosenAction;
}

/**
 * Tier-1 Tactical Commander: scores the 6 macro-tactics from the trained Tactical Policy logits
 * with hysteresis commitment so flanking maneuvers and clinch-pry hooks execute decisively.
 */
export function selectCommittedTactic(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>,
  topology: Readonly<GoalLaneTopology>,
  rawLogits: readonly number[],
  history: Readonly<TankHistoryState>,
  memory: MpcPlannerMemory
): number {
  const { config, ball } = state;
  const attackSign = team === 'red' ? 1 : -1;
  const ownGoal = ownGoalForTeam(config, team);
  const opponent = state.tanks.find((cand) => cand.team !== team);

  const logits = [...rawLogits];
  const HARD_MASK = -1e9;
  const dMe = Math.hypot(ball.position.x - tank.position.x, ball.position.y - tank.position.y);
  const dOpp = opponent
    ? Math.hypot(ball.position.x - opponent.position.x, ball.position.y - opponent.position.y)
    : 9999;

  // 1. Urgent incoming shot toward own goal -> prioritize GOALSIDE_INTERCEPT;
  //    conversely, HARD-MASK passive defensive retreat on breakaways, midfield 50/50 races,
  //    or whenever we are clearly closer to a slow/loose ball than the opponent!
  const incomingVx = -ball.velocity.x * attackSign;
  const ballSpeed = Math.hypot(ball.velocity.x, ball.velocity.y);
  const distOwnX = (ball.position.x - ownGoal.x) * attackSign;
  const tankDistOwnX = (tank.position.x - ownGoal.x) * attackSign;
  const onGoalSideOfBall = tankDistOwnX <= distOwnX + 12;
  const breakawayOwnX = Math.min(180, config.fieldLength * 0.22);
  const winningSlowLooseBall =
    onGoalSideOfBall && dMe + 18 < dOpp && incomingVx < 55 && ballSpeed < 75;
  const contestedMidfieldRace =
    dMe <= dOpp + 38 && incomingVx < 65 && distOwnX > config.fieldLength * 0.34;
  if (
    incomingVx > 90 &&
    distOwnX < config.fieldLength * 0.54 &&
    Math.abs(ball.position.y - ownGoal.centerY) < ownGoal.width * 1.15
  ) {
    logits[TACTIC_GOALSIDE_INTERCEPT] += 2.6;
  } else if (
    winningSlowLooseBall ||
    (dMe + 70 < dOpp && incomingVx < 65 && distOwnX > breakawayOwnX) ||
    contestedMidfieldRace
  ) {
    logits[TACTIC_GOALSIDE_INTERCEPT] = HARD_MASK;
  }

  // 2. Sandwich / fork clinch breaker: HARD-MASK PRY whenever opponent is not physically clinching ball!
  const oppCanClinchBall =
    opponent !== undefined && dOpp < opponent.forkReach + ball.radius + 36;
  if (history.clinchSeconds >= 0.4 && oppCanClinchBall) {
    const preferLeft = topology.leftFlankRoom >= topology.rightFlankRoom;
    logits[preferLeft ? TACTIC_PRY_LEFT : TACTIC_PRY_RIGHT] += 3.2;
    logits[preferLeft ? TACTIC_PRY_RIGHT : TACTIC_PRY_LEFT] += 2.2;
    logits[TACTIC_DIRECT_STRIKE] -= 2.5;
  } else if (!oppCanClinchBall || history.clinchSeconds < 0.22) {
    logits[TACTIC_PRY_LEFT] = HARD_MASK;
    logits[TACTIC_PRY_RIGHT] = HARD_MASK;
  }

  // 3. Obstacle-aware macro vision:
  //    - When opponent blocks all direct rays, boost the wider flanking wing.
  //    - When opponent is NOT in the goal corridor at all (e.g. behind us!), HARD-MASK FLANK
  //      so noisy policy logits can NEVER jump the aim point between center and corner!
  if (topology.directLaneBlocked && opponent) {
    logits[TACTIC_DIRECT_STRIKE] -= 2.2;
    if (topology.leftFlankRoom >= topology.rightFlankRoom - 15) {
      logits[TACTIC_FLANK_LEFT] +=
        1.6 + (topology.leftFlankRoom > topology.rightFlankRoom + 25 ? 0.5 : 0);
    }
    if (topology.rightFlankRoom >= topology.leftFlankRoom - 15) {
      logits[TACTIC_FLANK_RIGHT] +=
        1.6 + (topology.rightFlankRoom > topology.leftFlankRoom + 25 ? 0.5 : 0);
    }
  } else if (!topology.oppInGoalCorridor || !opponent) {
    logits[TACTIC_FLANK_LEFT] = HARD_MASK;
    logits[TACTIC_FLANK_RIGHT] = HARD_MASK;
    if (dMe <= dOpp + 85) {
      logits[TACTIC_DIRECT_STRIKE] += 1.6;
    }
  } else if (history.clinchSeconds < 0.25 && dMe <= dOpp + 85) {
    logits[TACTIC_DIRECT_STRIKE] += 1.4;
  }

  // 4. Universal Semi-MDP commitment hysteresis + wing-lock deadband:
  //    never hold DIRECT_STRIKE once directLaneBlocked becomes true, and maintain a +0.48 deadband
  //    on active FLANK_* / PRY_* tactics so 14-tick timer expiry never flips wings mid-bypass!
  const prev = memory.activeTactic;
  if (logits[prev] > HARD_MASK * 0.1) {
    const stillValid =
      prev === TACTIC_DIRECT_STRIKE
        ? !topology.directLaneBlocked
        : prev === TACTIC_FLANK_LEFT || prev === TACTIC_FLANK_RIGHT
          ? topology.directLaneBlocked || topology.oppInGoalCorridor
          : true;
    if (stillValid) {
      logits[prev] += memory.tacticHoldTicks > 0 ? 1.35 : 0.48;
    }
  }

  let bestTactic = TACTIC_DIRECT_STRIKE;
  let bestVal = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i] > bestVal) {
      bestVal = logits[i];
      bestTactic = i;
    }
  }

  if (bestTactic === memory.activeTactic) {
    memory.tacticHoldTicks = Math.max(0, memory.tacticHoldTicks - 1);
  } else {
    memory.activeTactic = bestTactic;
    memory.tacticHoldTicks =
      bestTactic === TACTIC_PRY_LEFT || bestTactic === TACTIC_PRY_RIGHT ? 9 : 14;
  }

  return bestTactic;
}

/**
 * Tier-2 Geodesic Subgoal & SE(2) Pose Generator: translates each of the 6 macro-tactics into
 * an unobstructed 2D ball subgoal + configuration-space feasible `(x, y, angle)` tank pose.
 */
export function buildTacticalSubgoal(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>,
  tactic: number,
  topology: Readonly<GoalLaneTopology>
): TacticalSubgoalSpec {
  const { config, ball } = state;
  const L = config.fieldLength;
  const W = config.fieldWidth;
  const bx = ball.position.x;
  const by = ball.position.y;
  const attackSign = team === 'red' ? 1 : -1;
  const scale = tank.spec.geometryScale;
  const targetGoal = targetGoalForTeam(config, team);
  const ownGoal = ownGoalForTeam(config, team);
  const opponent = state.tanks.find((cand) => cand.team !== team);

  const safeWallY = Math.min(W * 0.32, Math.max(52, tank.chassisWidth * 0.55 + 9));
  const safeWallX = Math.min(L * 0.32, Math.max(54, tank.chassisWidth * 0.55 + 10));
  const hugWall = Math.min(Math.min(L, W) * 0.28, Math.max(46, tank.chassisWidth * 0.55));

  const distOwnX = (bx - ownGoal.x) * attackSign;
  if (distOwnX < tank.forkReach + 9) {
    // Ball pinned on our own end-wall / goalpost: clear diagonally forward & OUTWARD away from own goal mouth!
    const outwardY = by >= ownGoal.centerY ? 1 : -1;
    const clearMarginX = Math.min(80, safeWallX + 16);
    const clearTarget: Vec2 = {
      x: clamp(ownGoal.x + attackSign * Math.min(220, L * 0.25), clearMarginX, L - clearMarginX),
      y: clamp(by + outwardY * Math.min(115, W * 0.20), safeWallY, W - safeWallY)
    };
    const tankPose = computeFeasibleSe2PoseForBallTarget(
      state,
      team,
      tank,
      clearTarget,
      safeWallX,
      safeWallY,
      hugWall
    );
    return {
      tactic,
      ballTarget: clearTarget,
      goalMouthHalfWidth: 0,
      tankPose,
      isDefensiveShadow: false,
      isClinchDisengageStage: false,
      avoidOpponentForkTrap: false
    };
  }

  // Threat-ray goal-line Y projection (covers angled & corner shots into our goal mouth!)
  const incomingVx = -ball.velocity.x * attackSign;
  const maxGoalHalf = Math.max(16, ownGoal.width * 0.44);
  let threatGoalY = ownGoal.centerY;
  if (incomingVx > 35 && distOwnX > 10) {
    threatGoalY = clamp(
      by + ball.velocity.y * Math.min(1.2, distOwnX / incomingVx),
      ownGoal.centerY - maxGoalHalf,
      ownGoal.centerY + maxGoalHalf
    );
  } else if (opponent) {
    const oppToBallX = (bx - opponent.position.x) * -attackSign;
    if (oppToBallX > 12 && distOwnX > 10) {
      const slopeY = (by - opponent.position.y) / oppToBallX;
      threatGoalY = clamp(
        by + slopeY * distOwnX,
        ownGoal.centerY - maxGoalHalf,
        ownGoal.centerY + maxGoalHalf
      );
    } else {
      threatGoalY = clamp(by, ownGoal.centerY - maxGoalHalf, ownGoal.centerY + maxGoalHalf);
    }
  }

  const dMeBallNow = Math.hypot(bx - tank.position.x, by - tank.position.y);
  const dOppBallNow = opponent
    ? Math.hypot(bx - opponent.position.x, by - opponent.position.y)
    : 9999;
  const tankDistOwnX = (tank.position.x - ownGoal.x) * attackSign;
  const rayFracAtTank = clamp(tankDistOwnX / Math.max(40, distOwnX), 0, 1);
  const rayYAtTank = threatGoalY + (by - threatGoalY) * rayFracAtTank;
  const notGoalSideOnThreatRay =
    tankDistOwnX > distOwnX - 18 || Math.abs(tank.position.y - rayYAtTank) > 58;

  // Emergency Close-Goal Threat Block: if opponent is driving/shooting the ball inside our defensive
  // third and we are on the wrong side or laterally out of position, cut straight onto the threat ray!
  const urgentCloseDefense =
    distOwnX > hugWall + 36 &&
    distOwnX < Math.min(280, L * 0.33) &&
    notGoalSideOnThreatRay &&
    Math.abs(by - ownGoal.centerY) < ownGoal.width * 0.78 &&
    (incomingVx > 45 || (opponent !== undefined && dOppBallNow < 135 && dOppBallNow < dMeBallNow + 42));

  // Mode 5: GOALSIDE_INTERCEPT — block threat ray between predicted ball and threatened goal-mouth point
  if (tactic === TACTIC_GOALSIDE_INTERCEPT || urgentCloseDefense) {
    const predBx = clamp(bx + ball.velocity.x * 0.22, ball.radius, L - ball.radius);
    const predBy = clamp(by + ball.velocity.y * 0.22, ball.radius, W - ball.radius);
    const dxOwn = predBx - ownGoal.x;
    const dyOwn = predBy - threatGoalY;
    const distOwn = Math.hypot(dxOwn, dyOwn) || 1;
    const ballSpeed = Math.hypot(ball.velocity.x, ball.velocity.y);
    const oppSpeed = opponent
      ? Math.hypot(opponent.velocity.x, opponent.velocity.y)
      : 0;
    const openShadowDist = Math.min(245, L * 0.27);

    if (
      urgentCloseDefense ||
      (distOwn > openShadowDist &&
        dMeBallNow > tank.forkReach + ball.radius + 58 &&
        (ballSpeed > 42 || (oppSpeed > 32 && dOppBallNow + 35 < dMeBallNow)))
    ) {
      const minGuard = hugWall + 10;
      const maxGuard = Math.max(minGuard + 20, Math.min(255, L * 0.28));
      const guardDist = clamp(distOwn * (urgentCloseDefense ? 0.42 : 0.46), minGuard, maxGuard);
      const gx = clamp(ownGoal.x + (dxOwn / distOwn) * guardDist, safeWallX, L - safeWallX);
      const gy = clamp(threatGoalY + (dyOwn / distOwn) * guardDist, safeWallY, W - safeWallY);
      return {
        tactic,
        ballTarget: { x: targetGoal.x, y: topology.bestAimY },
        goalMouthHalfWidth: 0,
        tankPose: {
          x: gx,
          y: gy,
          angle: Math.atan2(predBy - gy, predBx - gx),
          isCornerOrPry: false
        },
        isDefensiveShadow: true,
        isClinchDisengageStage: false,
        avoidOpponentForkTrap: false
      };
    }
  }

  // Modes 3 & 4: LATERAL CLINCH PRY — 2-stage disengage-to-flank -> 90-deg lateral shear hook!
  if ((tactic === TACTIC_PRY_LEFT || tactic === TACTIC_PRY_RIGHT) && opponent) {
    let pryWorldY: -1 | 1 = (tactic === TACTIC_PRY_LEFT ? -attackSign : attackSign) as -1 | 1;
    if ((pryWorldY < 0 && by < 115) || (pryWorldY > 0 && by > W - 115)) {
      pryWorldY = (pryWorldY * -1) as -1 | 1;
    }
    const ballTarget: Vec2 = {
      x: clamp(bx - attackSign * 28, 70, L - 70),
      y: clamp(by + pryWorldY * 180, 62, W - 62)
    };

    // Stage A: If we are still inline with the head-on sandwich (not yet on the -pryWorldY flank),
    // step out laterally to clear our 73.6mm fork from opponent's fork first!
    // Yield less longitudinal ground if opponent is actively driving forward into the clinch.
    const oppActivelyPushing =
      opponent.lastAppliedCommand.leftTrack + opponent.lastAppliedCommand.rightTrack > 0;
    const lateralOffsetOnApproachSide = (by - tank.position.y) * pryWorldY;
    if (lateralOffsetOnApproachSide < 64) {
      const backDist = oppActivelyPushing ? 66 : 112;
      const sideDist = oppActivelyPushing ? 94 : 104;
      const stageX = clamp(bx - attackSign * backDist, safeWallX, L - safeWallX);
      const stageY = clamp(by - pryWorldY * sideDist, safeWallY, W - safeWallY);
      return {
        tactic,
        ballTarget,
        goalMouthHalfWidth: 0,
        tankPose: {
          x: stageX,
          y: stageY,
          angle: Math.atan2(by - stageY, bx - stageX),
          isCornerOrPry: true
        },
        isDefensiveShadow: false,
        isClinchDisengageStage: true,
        avoidOpponentForkTrap: true
      };
    }

    // Stage B: Now positioned on the lateral flank -> drive sharply across the ball to pop it sideways!
    const setupX = clamp(bx - attackSign * 24, safeWallX, L - safeWallX);
    const setupY = clamp(by - pryWorldY * (51.6 * scale + ball.radius + 12), safeWallY, W - safeWallY);
    return {
      tactic,
      ballTarget,
      goalMouthHalfWidth: 0,
      tankPose: {
        x: setupX,
        y: setupY,
        angle: Math.atan2(ballTarget.y - setupY, ballTarget.x - setupX),
        isCornerOrPry: true
      },
      isDefensiveShadow: false,
      isClinchDisengageStage: false,
      avoidOpponentForkTrap: true
    };
  }

  // Modes 1 & 2 (or fallback when DIRECT_STRIKE faces a completely blocked lane): GEODESIC FLANKING!
  const oppGoalieZone = opponent ? Math.max(76, opponent.chassisLength * 0.95 + 6) : 88;
  const oppDistGoalX = opponent ? (targetGoal.x - opponent.position.x) * attackSign : 999;
  const oppOnGoalLine = oppDistGoalX < oppGoalieZone;
  const oppForkY = opponent
    ? opponent.position.y + Math.sin(opponent.angle) * (52 * opponent.spec.geometryScale)
    : 0;
  const oppMidY = opponent ? 0.5 * (opponent.position.y + oppForkY) : 0;
  const requiredBypassY = opponent
    ? Math.min(
        opponent.chassisWidth * 0.5 + tank.chassisWidth * 0.46 + ball.radius * 0.65,
        W * 0.145,
        W * 0.5 - safeWallY - 10
      )
    : 0;
  const ballUpstreamOfOpp = opponent
    ? (bx - opponent.position.x) * -attackSign > 8 && oppDistGoalX > 0
    : false;
  const corridorNeedsBypass =
    opponent !== undefined &&
    (topology.directLaneBlocked ||
      (!oppOnGoalLine &&
        topology.oppInGoalCorridor &&
        ballUpstreamOfOpp &&
        Math.abs(by - oppMidY) < requiredBypassY));

  let useFlank = tactic === TACTIC_FLANK_LEFT || tactic === TACTIC_FLANK_RIGHT;
  let flankWorldY: -1 | 1 =
    tactic === TACTIC_FLANK_LEFT
      ? (-attackSign as -1 | 1)
      : tactic === TACTIC_FLANK_RIGHT
        ? (attackSign as -1 | 1)
        : topology.preferredFlankWorldY;

  if (!useFlank && corridorNeedsBypass) {
    useFlank = true;
    flankWorldY = topology.preferredFlankWorldY;
  }

  // 50/50 Loose-Ball Sprint Guard: if we do not yet control the ball (> controlDist away) and
  // an ACTIVE (non-parked) opponent is racing for the ball, sprint straight for first touch!
  if (useFlank && opponent) {
    const controlDist = tank.forkReach + ball.radius + 54;
    const oppSpeed = Math.hypot(opponent.velocity.x, opponent.velocity.y);
    const oppIsParked =
      opponent.lastAppliedCommand.leftTrack === 0 &&
      opponent.lastAppliedCommand.rightTrack === 0 &&
      oppSpeed < 12;
    const oppVelTowardBall =
      ((bx - opponent.position.x) * opponent.velocity.x +
        (by - opponent.position.y) * opponent.velocity.y) /
      Math.max(1, dOppBallNow);
    const evenOpenRace =
      !oppIsParked && dOppBallNow > controlDist + 15 && Math.abs(dMeBallNow - dOppBallNow) < 75;
    if (
      dMeBallNow > controlDist &&
      dOppBallNow < dMeBallNow + 85 &&
      (oppVelTowardBall > 40 || evenOpenRace)
    ) {
      useFlank = false;
    }
  }

  let ballTarget: Vec2;
  let goalMouthHalfWidth = 0;
  let avoidOpponentForkTrap = false;

  // If the ball has already broken >= 18mm onto one open wing of the blocker, commit BOTH the
  // FlankGate AND the subsequent goal-corner cut-in to that same wing (C0-continuous transition,
  // never cutting back diagonally across the opponent's front fork to the opposite goalpost!).
  if (useFlank && opponent) {
    const oppShiftedOffGoalCenter =
      oppDistGoalX < Math.min(175, L * 0.2) &&
      Math.abs(oppMidY - targetGoal.centerY) > targetGoal.width * 0.22;
    const minWingRoom = Math.min(135, safeWallY + opponent.chassisWidth * 0.5 + 24);
    if (!oppShiftedOffGoalCenter && Math.abs(by - oppMidY) > 18) {
      const ballSideY: -1 | 1 = by < oppMidY ? -1 : 1;
      const sideHasRoom = ballSideY < 0 ? oppMidY > minWingRoom : W - oppMidY > minWingRoom;
      if (sideHasRoom) {
        flankWorldY = ballSideY;
      }
    }
  }

  const needsFlankGate = useFlank && corridorNeedsBypass;

  if (needsFlankGate && opponent) {
    avoidOpponentForkTrap = true;

    if (oppOnGoalLine) {
      // Goalkeeper blocking all direct rays: pull ball diagonally to an optimal shooting-angle
      // wing sweet-spot (~155-190 mm out, just outside the goalpost line) rather than jamming
      // it into the dead end-wall corner! Once the keeper shifts laterally, far post opens wide!
      const sweetDistX = clamp(
        Math.max(oppDistGoalX + 92, targetGoal.width * 0.8),
        138,
        Math.min(225, L * 0.3)
      );
      const sweetOffsetY = Math.min(targetGoal.width * 0.56, W * 0.5 - safeWallY - 6);
      let sweetY = targetGoal.centerY + flankWorldY * sweetOffsetY;
      if (sweetY < safeWallY + 4 || sweetY > W - safeWallY - 4) {
        flankWorldY = (flankWorldY * -1) as -1 | 1;
        sweetY = clamp(
          targetGoal.centerY + flankWorldY * sweetOffsetY,
          safeWallY + 4,
          W - safeWallY - 4
        );
      }
      const sweetX = clamp(targetGoal.x - attackSign * sweetDistX, safeWallX, L - safeWallX);
      ballTarget = { x: sweetX, y: sweetY };
    } else {
      const anchorY =
        flankWorldY < 0
          ? Math.min(opponent.position.y, oppForkY)
          : Math.max(opponent.position.y, oppForkY);
      const lateralSpan = opponent.chassisWidth * 0.85 + ball.radius + 72;
      const minFlankY = safeWallY + 4;

      // If chosen wing is squeezed against the side wall, bypass on the wide-open side!
      let candY = anchorY + flankWorldY * lateralSpan;
      if (candY < minFlankY || candY > W - minFlankY) {
        const altSign = (flankWorldY * -1) as -1 | 1;
        const altAnchor =
          altSign < 0
            ? Math.min(opponent.position.y, oppForkY)
            : Math.max(opponent.position.y, oppForkY);
        const altY = altAnchor + altSign * lateralSpan;
        if (altY >= minFlankY && altY <= W - minFlankY) {
          flankWorldY = altSign;
          candY = altY;
        }
      }

      const flankY = clamp(candY, minFlankY, W - minFlankY);
      // Place gate at oppFrontX initially, and slide it >=105mm ahead of the ball once close so the
      // geodesic tangent never degenerates to a steep sideways angle as bx approaches oppFrontX!
      const oppFrontX = opponent.position.x - attackSign * (opponent.forkReach * 0.55 + 24);
      const minForwardX = bx + attackSign * 105;
      const rawFlankX =
        attackSign > 0 ? Math.max(oppFrontX, minForwardX) : Math.min(oppFrontX, minForwardX);
      const flankMarginX = Math.min(72, safeWallX + 10);
      const flankX = clamp(rawFlankX, flankMarginX, L - flankMarginX);
      ballTarget = { x: flankX, y: flankY };
    }
  } else {
    // Attacking end-wall outside goalposts:
    // - If trapped high/low in the sub-corner (`by` within `safeWallY + 84` of side wall, where the
    //   tank cannot yet fit between side wall and ball), first pop ball along end wall to `safeWallY + 96`;
    // - Once there is room behind `by`, pull out to `(175, centerY)` around any near-post goalkeeper!
    const distGoalX = (targetGoal.x - bx) * attackSign;
    const minBehindRoomY = safeWallY + 51.6 * scale + ball.radius + 10;
    if (distGoalX < 85 && Math.abs(by - targetGoal.centerY) > targetGoal.width * 0.45) {
      if (by < minBehindRoomY || by > W - minBehindRoomY) {
        const stageY =
          by < W * 0.5
            ? Math.min(W * 0.5, minBehindRoomY + 14)
            : Math.max(W * 0.5, W - minBehindRoomY - 14);
        ballTarget = {
          x: clamp(targetGoal.x - attackSign * 42, 32, L - 32),
          y: stageY
        };
      } else {
        const nearPostGuarded =
          opponent !== undefined &&
          oppDistGoalX < 145 &&
          Math.abs(opponent.position.y - by) < 215;
        const pullOutX = nearPostGuarded
          ? Math.min(220, Math.max(168, oppDistGoalX + 88))
          : 65;
        ballTarget = {
          x: clamp(targetGoal.x - attackSign * pullOutX, safeWallX, L - safeWallX),
          y: targetGoal.centerY
        };
        avoidOpponentForkTrap = nearPostGuarded;
      }
    } else {
      // Open lane into target goal mouth:
      // - After bypassing an outfield blocker on `flankWorldY`, finish into that near corner ONLY if
      //   that corner ray is actually clear; if a moving goalkeeper shifted to cover the near post
      //   (exposing the far post!), strike `topology.bestAimY` into the wide-open far corner!
      const safeHalf = Math.max(20, targetGoal.width * 0.5 - ball.radius - 12);
      const nearCornerClearance =
        flankWorldY < 0 ? topology.topCornerClearance : topology.bottomCornerClearance;
      const nearCornerOpen =
        !oppOnGoalLine &&
        nearCornerClearance >= topology.blockThreshold &&
        topology.bestRayClearance <= nearCornerClearance + 26;
      const aimY =
        useFlank && opponent && topology.oppInGoalCorridor && nearCornerOpen
          ? clamp(
              targetGoal.centerY + flankWorldY * Math.min(68, safeHalf * 0.8),
              targetGoal.centerY - safeHalf,
              targetGoal.centerY + safeHalf
            )
          : topology.bestAimY;
      ballTarget = { x: targetGoal.x, y: aimY };
      goalMouthHalfWidth =
        opponent && topology.oppInGoalCorridor
          ? Math.min(22, safeHalf * 0.35)
          : Math.max(18, safeHalf - Math.abs(aimY - targetGoal.centerY));
      avoidOpponentForkTrap = opponent !== undefined && topology.oppInGoalCorridor;
    }
  }

  // Compute collision-free SE(2) tank pose for pushing/scooping `ball` toward `ballTarget`
  const tankPose = computeFeasibleSe2PoseForBallTarget(
    state,
    team,
    tank,
    ballTarget,
    safeWallX,
    safeWallY,
    hugWall
  );

  return {
    tactic,
    ballTarget,
    goalMouthHalfWidth,
    tankPose,
    isDefensiveShadow: false,
    isClinchDisengageStage: false,
    avoidOpponentForkTrap
  };
}

function computeFeasibleSe2PoseForBallTarget(
  state: Readonly<GameState>,
  team: Team,
  tank: Readonly<Tank>,
  ballTarget: Vec2,
  safeWallX: number,
  safeWallY: number,
  hugWall: number
): { x: number; y: number; angle: number; isCornerOrPry: boolean } {
  const { config, ball } = state;
  const L = config.fieldLength;
  const W = config.fieldWidth;
  const bx = ball.position.x;
  const by = ball.position.y;
  const attackSign = team === 'red' ? 1 : -1;
  const scale = tank.spec.geometryScale;
  const targetGoal = targetGoalForTeam(config, team);
  const ownGoal = ownGoalForTeam(config, team);

  const cornerZone = tank.forkReach * 0.95 + 6;
  const sideZone = tank.chassisWidth * 0.5 + ball.radius * 0.65;
  const nearLeftOrRight = bx < cornerZone || bx > L - cornerZone;
  const nearTopOrBottom = by < sideZone || by > W - sideZone;
  const isAttackingEnd = Math.abs(bx - targetGoal.x) < Math.abs(bx - ownGoal.x);
  const nearestEndGoal = isAttackingEnd ? targetGoal : ownGoal;
  const inGoalMouthY = Math.abs(by - nearestEndGoal.centerY) < nearestEndGoal.width * 0.46;

  // 1) 2-Wall Tight Corner (outside goal mouth) -> single fork-tip wall-parallel wedge!
  if (nearLeftOrRight && (by < cornerZone || by > W - cornerZone) && !inGoalMouthY) {
    const hugOffset = Math.min(Math.min(L, W) * 0.28, Math.max(45, tank.chassisWidth * 0.54));
    const clampCornerX = Math.min(84 * scale, L * 0.28);
    const clampCornerY = Math.min(86 * scale, W * 0.28);
    if (isAttackingEnd) {
      return {
        x: clamp(bx - attackSign * (76 * scale), clampCornerX, L - clampCornerX),
        y: by < W * 0.5 ? hugOffset : W - hugOffset,
        angle: attackSign > 0 ? 0 : Math.PI,
        isCornerOrPry: true
      };
    }
    const toCornerY = by < W * 0.5 ? -1 : 1;
    // Offset tank centerline 26mm toward field interior so the sloped outer crescent horn pops the ball out
    // rather than pinning it flat into the wall inside the concave pocket!
    return {
      x: clamp(bx + attackSign * (26 * scale), hugOffset, L - hugOffset),
      y: clamp(by - toCornerY * (78 * scale), clampCornerY, W - clampCornerY),
      angle: toCornerY < 0 ? -Math.PI * 0.5 : Math.PI * 0.5,
      isCornerOrPry: true
    };
  }

  // 2) Own End Wall / Goalpost Zone -> protect goal mouth & sweep outward along end-wall lane!
  const distOwnX = (bx - ownGoal.x) * attackSign;
  if (distOwnX < cornerZone + 2) {
    const outwardY = by >= ownGoal.centerY ? 1 : -1;
    const sweepAngle = outwardY > 0 ? Math.PI * 0.5 : -Math.PI * 0.5;
    const onSafeGoalSide =
      (by - tank.position.y) * outwardY > 18 &&
      Math.abs(by - ownGoal.centerY) > ownGoal.width * 0.46;
    if (onSafeGoalSide) {
      return {
        x: clamp(bx, hugWall, L - hugWall),
        y: clamp(by, safeWallY, W - safeWallY),
        angle: Math.atan2(by - tank.position.y, bx - tank.position.x),
        isCornerOrPry: true
      };
    }
    const approachY = by - outwardY * (51.6 * scale + ball.radius + 10);
    if (approachY >= safeWallY && approachY <= W - safeWallY) {
      return {
        x: clamp(ownGoal.x + attackSign * hugWall, hugWall, L - hugWall),
        y: approachY,
        angle: sweepAngle,
        isCornerOrPry: true
      };
    }
    const toCornerY = by < W * 0.5 ? -1 : 1;
    const clampCornerY = Math.min(84 * scale, W * 0.28);
    return {
      x: clamp(ownGoal.x + attackSign * hugWall, hugWall, L - hugWall),
      y: clamp(by - toCornerY * (76 * scale), clampCornerY, W - clampCornerY),
      angle: toCornerY < 0 ? -Math.PI * 0.5 : Math.PI * 0.5,
      isCornerOrPry: true
    };
  }

  // 3) Top or Bottom Side Wall -> align parallel to side wall (8 deg inward) so crescent blade scoops ball!
  if (nearTopOrBottom) {
    const behindX = bx - attackSign * (51.6 * scale + ball.radius + 14);
    if (behindX >= safeWallX && behindX <= L - safeWallX) {
      const inwardY = by < W * 0.5 ? 1 : -1;
      const sideHugY = Math.max(48, tank.chassisWidth * 0.57);
      return {
        x: behindX,
        y: by < W * 0.5 ? sideHugY : W - sideHugY,
        angle: Math.atan2(inwardY * 0.14, attackSign * 0.99),
        isCornerOrPry: false
      };
    }
  }

  // 4) Attacking End Wall Outside Goalposts -> sweep along end wall (or parabolic wedge when in sub-corner)
  const distTargetX = (targetGoal.x - bx) * attackSign;
  if (
    distTargetX < ball.radius + 32 &&
    Math.abs(by - targetGoal.centerY) > targetGoal.width * 0.45
  ) {
    const inwardGoalY = by > targetGoal.centerY ? -1 : 1;
    const behindY = by - inwardGoalY * (51.6 * scale + ball.radius + 10);
    if (behindY >= safeWallY && behindY <= W - safeWallY) {
      const pullDepthX = (targetGoal.x - ballTarget.x) * attackSign;
      const sweepAngle =
        pullDepthX > 120
          ? Math.atan2(ballTarget.y - by, ballTarget.x - bx)
          : inwardGoalY > 0
            ? Math.PI * 0.5
            : -Math.PI * 0.5;
      return {
        x: clamp(targetGoal.x - attackSign * hugWall, hugWall, L - hugWall),
        y: behindY,
        angle: sweepAngle,
        isCornerOrPry: true
      };
    }
    // Bridge the [cornerZone..safeWallY+82] end-wall sub-corner pocket: offset tank centerline
    // +26mm toward goal/field interior so the parabolic inner ramp squeezes the ball OUT of the corner!
    const hugOffset = Math.min(Math.min(L, W) * 0.28, Math.max(45, tank.chassisWidth * 0.54));
    const clampCornerX = Math.min(84 * scale, L * 0.28);
    return {
      x: clamp(bx - attackSign * (76 * scale), clampCornerX, L - clampCornerX),
      y: clamp(by + inwardGoalY * (26 * scale), hugOffset, W - hugOffset),
      angle: attackSign > 0 ? 0 : Math.PI,
      isCornerOrPry: true
    };
  }

  // 5) Open Field (Direct or Geodesic Flank Subgoal!) -> align fork pocket behind ball along `ball -> ballTarget`,
  //    with a C0-smooth geodesic lateral detour when recovering from the wrong (attacking) side of the ball!
  const sdx = ballTarget.x - bx;
  const sdy = ballTarget.y - by;
  const slen = Math.hypot(sdx, sdy) || 1;
  const sux = sdx / slen;
  const suy = sdy / slen;
  const setupDist = 51.6 * scale + ball.radius + 14;
  const setupX = clamp(bx - sux * setupDist, safeWallX, L - safeWallX);
  const setupY = clamp(by - suy * setupDist, safeWallY, W - safeWallY);

  // Check if direct travel `tank.position -> (setupX, setupY)` would collide with the ball from the wrong side
  const aheadOfBall = (tank.position.x - bx) * attackSign;
  if (aheadOfBall > -12) {
    const segX = setupX - tank.position.x;
    const segY = setupY - tank.position.y;
    const segLen = Math.hypot(segX, segY);
    if (segLen > 36) {
      const ux = segX / segLen;
      const uy = segY / segLen;
      const relBx = bx - tank.position.x;
      const relBy = by - tank.position.y;
      const proj = relBx * ux + relBy * uy;
      const perp = -relBx * uy + relBy * ux;
      const avoidR = tank.chassisWidth * 0.54 + ball.radius + 16;
      if (proj > -8 && proj < segLen + 8 && Math.abs(perp) < avoidR) {
        // If tank needs to cross from one Y-side of the ball to `setupY` on the opposite Y-side,
        // arc BEHIND the ball (`bx - attackSign * (avoidR + 10)`) rather than pinning on the wrong Y-side!
        const crossingBallY = (tank.position.y - by) * (setupY - by) < -180;
        if (crossingBallY) {
          const backX = clamp(bx - attackSign * (avoidR + 10), safeWallX, L - safeWallX);
          const backY = clamp(0.5 * (by + setupY), safeWallY, W - safeWallY);
          return {
            x: backX,
            y: backY,
            angle: Math.atan2(setupY - backY, setupX - backX),
            isCornerOrPry: false
          };
        }
        const topRoom = by - safeWallY;
        const botRoom = W - safeWallY - by;
        let detourSign: -1 | 1 =
          Math.abs(setupY - by) > 22
            ? setupY >= by
              ? 1
              : -1
            : tank.position.y <= by
              ? -1
              : 1;
        if (detourSign < 0 && topRoom < avoidR - 8 && botRoom > topRoom + 18) {
          detourSign = 1;
        } else if (detourSign > 0 && botRoom < avoidR - 8 && topRoom > botRoom + 18) {
          detourSign = -1;
        }
        const wpX = clamp(bx - attackSign * 26, safeWallX, L - safeWallX);
        const wpY = clamp(by + detourSign * (avoidR + 8), safeWallY, W - safeWallY);
        return {
          x: wpX,
          y: wpY,
          angle: Math.atan2(setupY - wpY, setupX - wpX),
          isCornerOrPry: false
        };
      }
    }
  }

  return {
    x: setupX,
    y: setupY,
    angle: Math.atan2(suy, sux),
    isCornerOrPry: false
  };
}

function evaluateRollout(
  initialState: Readonly<GameState>,
  team: Team,
  myTankId: string,
  plan: readonly number[],
  subgoal: Readonly<TacticalSubgoalSpec>,
  effFriction: number,
  effDamping: number
): number {
  const sim = prepareLookaheadClone(initialState, effFriction, effDamping);
  const { config } = sim;
  const attackSign = team === 'red' ? 1 : -1;
  const arenaDiag = Math.hypot(config.fieldLength, config.fieldWidth) || 1000;
  const ownGoal = ownGoalForTeam(config, team);

  const meIdx = sim.tanks.findIndex((t) => t.id === myTankId);
  const oppIdx = sim.tanks.findIndex((t) => t.team !== team);
  if (meIdx < 0) {
    return -100;
  }

  const initOpLastCmd =
    oppIdx >= 0 ? { ...sim.tanks[oppIdx].lastAppliedCommand } : actionIndexToCommand(ACTION_STOP);
  const oppInitiallyParked =
    oppIdx >= 0 &&
    initOpLastCmd.leftTrack === 0 &&
    initOpLastCmd.rightTrack === 0 &&
    Math.hypot(sim.tanks[oppIdx].velocity.x, sim.tanks[oppIdx].velocity.y) < 15 &&
    Math.abs(sim.tanks[oppIdx].angularVelocity) < 0.25;

  const initBallWallClear = minWallClearance(sim.ball.position, sim.ball.radius, config);
  const ballInitiallyPinned = initBallWallClear < 18;
  const fixedBallTarget = subgoal.ballTarget;
  const initBallSubgoalDist = ballDistanceToSubgoal(sim.ball.position, subgoal);
  const initBallOwnDist = Math.hypot(
    ownGoal.x - sim.ball.position.x,
    ownGoal.centerY - sim.ball.position.y
  );

  let cumulativePenalty = 0;
  let prevAction = -1;
  let bestMidBallProgress = 0;
  let touchedBall = false;
  let enteredOppForkTrap = false;

  // Strongly penalize immediate bang-bang TURN_LEFT <-> TURN_RIGHT or FWD <-> REV chattering on step 0!
  const prevApplied = sim.tanks[meIdx].lastAppliedCommand;
  const step0Cmd = actionIndexToCommand(plan[0]);
  const wasInPlaceTurn = prevApplied.leftTrack * prevApplied.rightTrack < 0;
  const nowInPlaceTurn = step0Cmd.leftTrack * step0Cmd.rightTrack < 0;
  if (wasInPlaceTurn && nowInPlaceTurn && prevApplied.leftTrack !== step0Cmd.leftTrack) {
    cumulativePenalty += 0.085;
  }
  const prevLong = prevApplied.leftTrack + prevApplied.rightTrack;
  const step0Long = step0Cmd.leftTrack + step0Cmd.rightTrack;
  if (prevLong * step0Long < 0) {
    cumulativePenalty += 0.055;
  }

  const commandMap: CommandMap = {};

  for (let step = 0; step < HORIZON_STEPS; step += 1) {
    const me = sim.tanks[meIdx];
    const act = plan[step];
    const myCmd = actionIndexToCommand(act);
    commandMap[me.id] = myCmd;

    if (oppIdx >= 0) {
      const opp = sim.tanks[oppIdx];
      commandMap[opp.id] = oppInitiallyParked
        ? actionIndexToCommand(ACTION_STOP)
        : step === 0
          ? initOpLastCmd
          : predictReactiveOpponentCommand(sim, opp);
    }

    if (act !== ACTION_STOP) {
      cumulativePenalty += 0.0025;
      if (prevAction >= 0 && prevAction !== act && prevAction !== ACTION_STOP) {
        const prevCmd = actionIndexToCommand(prevAction);
        const reversed =
          prevCmd.leftTrack * myCmd.leftTrack < 0 || prevCmd.rightTrack * myCmd.rightTrack < 0;
        cumulativePenalty += reversed ? 0.01 : 0.003;
      }
    }
    prevAction = act;

    const prevCols = me.telemetry.opponentCollisions;
    const prevStall = me.telemetry.wallStallSeconds;
    const prevSlip = me.telemetry.trackSlipSeconds;
    const dMeBallBefore = Math.hypot(
      sim.ball.position.x - me.position.x,
      sim.ball.position.y - me.position.y
    );
    const contestingBall = dMeBallBefore < me.radius + sim.ball.radius + 68;
    if (dMeBallBefore < me.forkReach + sim.ball.radius + 6) {
      touchedBall = true;
    }

    let drivingIntoOpp = false;
    if (oppIdx >= 0) {
      const oppBefore = sim.tanks[oppIdx];
      const toOx = oppBefore.position.x - me.position.x;
      const toOy = oppBefore.position.y - me.position.y;
      const toOLen = Math.hypot(toOx, toOy) || 1;
      const longCmd = (myCmd.leftTrack + myCmd.rightTrack) * 0.5;
      if (longCmd !== 0) {
        const moveDirX = Math.cos(me.angle) * Math.sign(longCmd);
        const moveDirY = Math.sin(me.angle) * Math.sign(longCmd);
        drivingIntoOpp = (moveDirX * toOx + moveDirY * toOy) / toOLen > 0.15;
      }
    }

    for (let sub = 0; sub < SUBSTEPS_PER_MACRO; sub += 1) {
      stepGame(sim, commandMap, LOOKAHEAD_DT, LOOKAHEAD_COLLISION_ITERS);
      if (sim.lastGoal) {
        const scoredForUs = sim.lastGoal.team === team;
        const speedBonus = ((HORIZON_STEPS - step) / HORIZON_STEPS) * 4.5;
        return (scoredForUs ? 26.0 + speedBonus : -32.0 - speedBonus) - cumulativePenalty;
      }
    }

    const meAfter = sim.tanks[meIdx];
    const newCols = meAfter.telemetry.opponentCollisions - prevCols;
    if (newCols > 0) {
      cumulativePenalty +=
        contestingBall || touchedBall ? 0.008 : drivingIntoOpp ? 0.75 : 0.015;
    }
    const newStall = meAfter.telemetry.wallStallSeconds - prevStall;
    if (newStall > 0.01) {
      cumulativePenalty += newStall * 1.15;
    }
    const newSlip = meAfter.telemetry.trackSlipSeconds - prevSlip;
    if (newSlip > 0.01 && !contestingBall) {
      cumulativePenalty += newSlip * 1.35;
    }

    if (subgoal.avoidOpponentForkTrap && oppIdx >= 0) {
      if (ballInOpponentForkMouth(sim.ball.position, sim.ball.radius, sim.tanks[oppIdx]) > 0.15) {
        enteredOppForkTrap = true;
      }
    }

    const curDist = ballDistanceToSubgoal(sim.ball.position, subgoal);
    const progress = (initBallSubgoalDist - curDist) / arenaDiag;
    if (progress > bestMidBallProgress) {
      bestMidBallProgress = progress;
    }
  }

  const endMe = sim.tanks[meIdx];
  const endBall = sim.ball;

  // Defensive shadow or Clinch-Disengage Stage A: allow reverse-J backing out of fork interlocks
  // while keeping the front fork oriented toward `subgoal.tankPose.angle`!
  if (subgoal.isDefensiveShadow || subgoal.isClinchDisengageStage) {
    const dPose = Math.hypot(
      endMe.position.x - subgoal.tankPose.x,
      endMe.position.y - subgoal.tankPose.y
    );
    const align = Math.cos(normalizeAngle(subgoal.tankPose.angle - endMe.angle));
    return -2.65 * (dPose / arenaDiag) + 0.56 * align * Math.exp(-dPose / 190) - cumulativePenalty;
  }

  // 1. Geodesic Ball Subgoal / Goal-Mouth Interval progress + own-goal clearance
  const endBallSubgoalDist = ballDistanceToSubgoal(endBall.position, subgoal);
  const endBallOwnDist = Math.hypot(
    ownGoal.x - endBall.position.x,
    ownGoal.centerY - endBall.position.y
  );

  const ballSubgoalGain = (initBallSubgoalDist - endBallSubgoalDist) / arenaDiag;
  let score = 4.8 * ballSubgoalGain + 1.15 * bestMidBallProgress;
  score += 0.95 * Math.min(0.42, endBallOwnDist / arenaDiag);
  if (initBallOwnDist < 195) {
    score += 2.4 * ((endBallOwnDist - initBallOwnDist) / arenaDiag);
  }

  // Strongly penalize leaving the ball inside the opponent's true oriented concave fork mouth
  // (anisotropic in opponent frame so flanking alongside their +/-41mm outer blades is NEVER penalized!)
  if (subgoal.avoidOpponentForkTrap && oppIdx >= 0) {
    const trapDepth = ballInOpponentForkMouth(endBall.position, endBall.radius, sim.tanks[oppIdx]);
    if (trapDepth > 0) {
      score -= 1.45 * trapDepth;
    } else if (enteredOppForkTrap) {
      score -= 0.35;
    }
  }

  // Own goal-mouth danger penalty
  const ownGoalDangerX = (endBall.position.x - ownGoal.x) * attackSign;
  if (
    ownGoalDangerX < 95 &&
    Math.abs(endBall.position.y - ownGoal.centerY) < ownGoal.width * 0.52
  ) {
    score -= 1.65 * (1 - ownGoalDangerX / 95);
  }

  const clampedGoalAimY =
    subgoal.goalMouthHalfWidth > 0
      ? clamp(
          endBall.position.y,
          fixedBallTarget.y - subgoal.goalMouthHalfWidth,
          fixedBallTarget.y + subgoal.goalMouthHalfWidth
        )
      : fixedBallTarget.y;
  const toSubDx = fixedBallTarget.x - endBall.position.x;
  const toSubDy = clampedGoalAimY - endBall.position.y;
  const toSubLen = Math.hypot(toSubDx, toSubDy) || 1;
  const toSubUx = toSubDx / toSubLen;
  const toSubUy = toSubDy / toSubLen;
  const ballVelTowardSub = clamp(
    (endBall.velocity.x * toSubUx + endBall.velocity.y * toSubUy) / 220,
    -0.8,
    1.2
  );
  score += 0.58 * ballVelTowardSub;

  // 2. Wall-unpin reward
  if (ballInitiallyPinned) {
    const endWallClear = minWallClearance(endBall.position, endBall.radius, config);
    const clearGain = clamp((endWallClear - initBallWallClear) / 48, -0.3, 1.0);
    score += 0.62 * clearGain;
  }

  // 3. Fork-pocket capture aligned with subgoal vector (only when ball actually advanced, preventing
  //    finite-horizon "back-up-and-touch-at-step-H" run-up mirages on stationary balls!)
  const cosA = Math.cos(endMe.angle);
  const sinA = Math.sin(endMe.angle);
  const pocketOffset = 51.6 * endMe.spec.geometryScale;
  const pocketWx = endMe.position.x + cosA * pocketOffset;
  const pocketWy = endMe.position.y + sinA * pocketOffset;
  const dPocketBall = Math.hypot(endBall.position.x - pocketWx, endBall.position.y - pocketWy);
  const subAngle = Math.atan2(toSubUy, toSubUx);
  const subHeadingCos = Math.cos(normalizeAngle(subAngle - endMe.angle));

  if (ballSubgoalGain > 0.008 && dPocketBall < endBall.radius + 22 && subHeadingCos > 0.25) {
    score += 0.50 * (1 - dPocketBall / (endBall.radius + 22)) * subHeadingCos;
  }

  // 4. SE(2) Configuration-Space Tank Pose potential (updates dynamically when ball moves!)
  const safeWallY = Math.max(55, endMe.chassisWidth * 0.55 + 10);
  const safeWallX = Math.max(56, endMe.chassisWidth * 0.55 + 11);
  const hugWall = Math.max(46, endMe.chassisWidth * 0.55);
  const curRef = touchedBall
    ? computeFeasibleSe2PoseForBallTarget(
        sim,
        team,
        endMe,
        fixedBallTarget,
        safeWallX,
        safeWallY,
        hugWall
      )
    : subgoal.tankPose;

  score += evaluateUnimodalSe2PosePotential(endMe, curRef, arenaDiag, 1.85, 0.46);

  const aheadOfBall = (endMe.position.x - endBall.position.x) * attackSign;
  if (aheadOfBall > endBall.radius * 0.5 && !curRef.isCornerOrPry) {
    score -= 0.28 * clamp(aheadOfBall / 120, 0, 1.5);
  }

  return score - cumulativePenalty;
}

function isShotGuaranteedToCoastIn(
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
  const effC = Math.max(8, rollingFrictionEst);
  const effK = ballDampingForFriction(effC);
  const rollDist = estimateBallStopDistance(vxTowardGoal, effC, effK);
  if (distX <= 0 || distX > Math.min(220, rollDist * 0.72)) {
    return false;
  }
  if (opponent) {
    const oppDistGoalX = (targetGoal.x - opponent.position.x) * attackSign;
    if (
      oppDistGoalX < distX + 60 &&
      Math.abs(opponent.position.y - targetGoal.centerY) < targetGoal.width * 0.75
    ) {
      return false;
    }
  }
  const projY = ball.position.y + ball.velocity.y * (distX / vxTowardGoal);
  const safeHalf = Math.max(0, targetGoal.width * 0.36 - ball.radius * 0.5);
  return Math.abs(projY - targetGoal.centerY) <= safeHalf;
}

let scratchState: GameState | null = null;

function prepareLookaheadClone(
  state: Readonly<GameState>,
  effFriction: number,
  effDamping: number
): GameState {
  if (!scratchState || scratchState.tanks.length !== state.tanks.length) {
    scratchState = cloneState(state);
  } else {
    const dst = scratchState;
    dst.frame = state.frame;
    dst.time = state.time;
    dst.score.red = state.score.red;
    dst.score.blue = state.score.blue;
    dst.lastGoal = null;

    dst.config.fieldLength = state.config.fieldLength;
    dst.config.fieldWidth = state.config.fieldWidth;
    dst.config.leftGoal.centerY = state.config.leftGoal.centerY;
    dst.config.leftGoal.width = state.config.leftGoal.width;
    dst.config.leftGoal.depth = state.config.leftGoal.depth;
    dst.config.rightGoal.centerY = state.config.rightGoal.centerY;
    dst.config.rightGoal.width = state.config.rightGoal.width;
    dst.config.rightGoal.depth = state.config.rightGoal.depth;
    dst.config.ballRadius = state.ball.radius;
    dst.config.ballMassKg = state.config.ballMassKg;
    dst.config.wallRestitution = state.config.wallRestitution;
    dst.config.redPresent = state.config.redPresent;
    dst.config.bluePresent = state.config.bluePresent;

    dst.ball.radius = state.ball.radius;
    dst.ball.mass = state.ball.mass;
    dst.ball.position.x = state.ball.position.x;
    dst.ball.position.y = state.ball.position.y;
    dst.ball.velocity.x = state.ball.velocity.x;
    dst.ball.velocity.y = state.ball.velocity.y;

    for (let i = 0; i < state.tanks.length; i += 1) {
      const st = state.tanks[i];
      const dt = dst.tanks[i];
      dt.id = st.id;
      dt.team = st.team;
      dt.index = st.index;
      dt.position.x = st.position.x;
      dt.position.y = st.position.y;
      dt.velocity.x = st.velocity.x;
      dt.velocity.y = st.velocity.y;
      dt.angle = st.angle;
      dt.angularVelocity = st.angularVelocity;
      dt.chassisLength = st.chassisLength;
      dt.chassisWidth = st.chassisWidth;
      dt.forkReach = st.forkReach;
      dt.rearReach = st.rearReach;
      dt.radius = st.radius;
      dt.trackWidth = st.trackWidth;
      Object.assign(dt.spec, st.spec);
      dt.lastAppliedCommand.leftTrack = st.lastAppliedCommand.leftTrack;
      dt.lastAppliedCommand.rightTrack = st.lastAppliedCommand.rightTrack;
      dt.commandQueue.length = 0;
      dt.telemetry.activeMotorSeconds = st.telemetry.activeMotorSeconds;
      dt.telemetry.trackEffortSeconds = st.telemetry.trackEffortSeconds;
      dt.telemetry.commandSwitches = st.telemetry.commandSwitches;
      dt.telemetry.wallStallSeconds = st.telemetry.wallStallSeconds;
      dt.telemetry.trackSlipSeconds = st.telemetry.trackSlipSeconds;
      dt.telemetry.opponentCollisions = st.telemetry.opponentCollisions;
      dt.telemetry.opponentCollisionImpulse = st.telemetry.opponentCollisionImpulse;
    }
  }

  scratchState.config.ballRollingFriction = effFriction;
  scratchState.config.ballDampingPerSecond = effDamping;
  for (const t of scratchState.tanks) {
    t.spec.commandLatencyFrames = 0;
    t.commandQueue.length = 0;
  }
  return scratchState;
}

function updateStagnationWatchdog(
  state: Readonly<GameState>,
  tank: Readonly<Tank>,
  opponent: Readonly<Tank> | undefined,
  subgoal: Readonly<TacticalSubgoalSpec>,
  memory: MpcPlannerMemory
): boolean {
  const { ball, config } = state;
  if (
    subgoal.isDefensiveShadow ||
    memory.stagnantAnchorPos === null ||
    memory.stagnantAnchorBall === null ||
    memory.macroAnchorPos === null ||
    memory.macroAnchorBall === null
  ) {
    memory.stagnantAnchorPos = { ...tank.position };
    memory.stagnantAnchorBall = { ...ball.position };
    memory.stagnantAnchorAngle = tank.angle;
    memory.stagnantTicks = 0;
    memory.macroAnchorPos = { ...tank.position };
    memory.macroAnchorBall = { ...ball.position };
    memory.macroTicks = 0;
    return false;
  }

  const movedTank = Math.hypot(
    tank.position.x - memory.stagnantAnchorPos.x,
    tank.position.y - memory.stagnantAnchorPos.y
  );
  const movedBall = Math.hypot(
    ball.position.x - memory.stagnantAnchorBall.x,
    ball.position.y - memory.stagnantAnchorBall.y
  );
  const turned = Math.abs(normalizeAngle(tank.angle - memory.stagnantAnchorAngle));

  if (movedTank > 20 || movedBall > 15 || turned > 0.42) {
    memory.stagnantAnchorPos = { ...tank.position };
    memory.stagnantAnchorBall = { ...ball.position };
    memory.stagnantAnchorAngle = tank.angle;
    memory.stagnantTicks = 0;
  } else {
    memory.stagnantTicks += 1;
  }

  // Secondary 2.4s macro bounding-box check catches ~25-45mm FWD<->REV limit cycles without
  // interrupting normal 0.8-1.2s in-place rotational alignment!
  const macroMovedTank = Math.hypot(
    tank.position.x - memory.macroAnchorPos.x,
    tank.position.y - memory.macroAnchorPos.y
  );
  const macroMovedBall = Math.hypot(
    ball.position.x - memory.macroAnchorBall.x,
    ball.position.y - memory.macroAnchorBall.y
  );
  if (macroMovedTank > 52 || macroMovedBall > 18) {
    memory.macroAnchorPos = { ...tank.position };
    memory.macroAnchorBall = { ...ball.position };
    memory.macroTicks = 0;
  } else {
    memory.macroTicks += 1;
  }

  if (memory.stagnantTicks < 12 && memory.macroTicks < 24) {
    return false;
  }

  memory.stagnantTicks = 0;
  memory.macroTicks = 0;
  memory.stagnantAnchorPos = { ...tank.position };
  memory.stagnantAnchorBall = { ...ball.position };
  memory.stagnantAnchorAngle = tank.angle;
  memory.macroAnchorPos = { ...tank.position };
  memory.macroAnchorBall = { ...ball.position };

  const cosA = Math.cos(tank.angle);
  const sinA = Math.sin(tank.angle);
  const margin = Math.min(46, Math.min(config.fieldLength, config.fieldWidth) * 0.14);
  const rearProbeX = tank.position.x - cosA * 52;
  const rearProbeY = tank.position.y - sinA * 52;
  const frontProbeX = tank.position.x + cosA * 58;
  const frontProbeY = tank.position.y + sinA * 58;

  const rearClearWall =
    rearProbeX > margin &&
    rearProbeX < config.fieldLength - margin &&
    rearProbeY > margin &&
    rearProbeY < config.fieldWidth - margin;
  const rearClearOpp =
    !opponent ||
    Math.hypot(rearProbeX - opponent.position.x, rearProbeY - opponent.position.y) >
      tank.radius + opponent.radius * 0.75;

  const frontClearWall =
    frontProbeX > margin &&
    frontProbeX < config.fieldLength - margin &&
    frontProbeY > margin &&
    frontProbeY < config.fieldWidth - margin;
  const frontClearOpp =
    !opponent ||
    Math.hypot(frontProbeX - opponent.position.x, frontProbeY - opponent.position.y) >
      tank.radius + opponent.radius * 0.75;

  const toCenterAngle = Math.atan2(
    config.fieldWidth * 0.5 - tank.position.y,
    config.fieldLength * 0.5 - tank.position.x
  );
  const turnAct =
    normalizeAngle(toCenterAngle - tank.angle) >= 0 ? ACTION_TURN_RIGHT : ACTION_TURN_LEFT;

  if (rearClearWall && rearClearOpp) {
    memory.escapeQueue = [B, B, B, B, turnAct, turnAct, turnAct];
  } else if (frontClearWall && frontClearOpp) {
    memory.escapeQueue = [F, F, F, turnAct, turnAct, F, F];
  } else {
    memory.escapeQueue = [turnAct, turnAct, turnAct, turnAct, F, F, F];
  }
  return true;
}

function evaluateUnimodalSe2PosePotential(
  tank: Readonly<Tank>,
  targetPose: { x: number; y: number; angle: number },
  arenaDiag: number,
  distWeight: number,
  headingWeight: number
): number {
  const dx = targetPose.x - tank.position.x;
  const dy = targetPose.y - tank.position.y;
  const dPose = Math.hypot(dx, dy);
  const captureBlend = Math.exp(-(dPose * dPose) / (68 * 68));
  const refCos = Math.cos(targetPose.angle);
  const refSin = Math.sin(targetPose.angle);
  const guideX = dPose > 14 ? (1 - captureBlend) * (dx / dPose) + captureBlend * refCos : refCos;
  const guideY = dPose > 14 ? (1 - captureBlend) * (dy / dPose) + captureBlend * refSin : refSin;
  const guideAlign = Math.cos(normalizeAngle(Math.atan2(guideY, guideX) - tank.angle));
  return -distWeight * (dPose / arenaDiag) + headingWeight * guideAlign;
}

/**
 * Lightweight zero-allocation opponent response predictor for active 1v1 MPC rollouts:
 * models an active opponent steering to defend urgent shots or contest the ball rather than freezing.
 */
function predictReactiveOpponentCommand(
  sim: Readonly<GameState>,
  opp: Readonly<Tank>
): CommandMap[string] {
  const { ball, config } = sim;
  const oppAttackSign = opp.team === 'red' ? 1 : -1;
  const oppOwnGoal = ownGoalForTeam(config, opp.team);
  const incomingToOpp = -ball.velocity.x * oppAttackSign;
  const distOppOwnX = (ball.position.x - oppOwnGoal.x) * oppAttackSign;

  let tx: number;
  let ty: number;
  if (incomingToOpp > 80 && distOppOwnX < config.fieldLength * 0.45) {
    tx = oppOwnGoal.x + oppAttackSign * 68;
    const halfMouth = oppOwnGoal.width * 0.42;
    ty = clamp(ball.position.y, oppOwnGoal.centerY - halfMouth, oppOwnGoal.centerY + halfMouth);
  } else {
    const behindBallX = ball.position.x - oppAttackSign * 56;
    const oppBehind = (ball.position.x - opp.position.x) * oppAttackSign > 22;
    tx = oppBehind ? ball.position.x : clamp(behindBallX, 54, config.fieldLength - 54);
    ty = ball.position.y;
  }

  const dx = tx - opp.position.x;
  const dy = ty - opp.position.y;
  const dist = Math.hypot(dx, dy);
  if (dist < 14) {
    return actionIndexToCommand(ACTION_STOP);
  }
  const err = normalizeAngle(Math.atan2(dy, dx) - opp.angle);
  if (Math.abs(err) <= 0.24) {
    return actionIndexToCommand(ACTION_FORWARD);
  }
  return actionIndexToCommand(err > 0 ? ACTION_TURN_RIGHT : ACTION_TURN_LEFT);
}

function ballInOpponentForkMouth(ballPos: Vec2, ballRadius: number, opp: Readonly<Tank>): number {
  const scale = opp.spec.geometryScale;
  const cosO = Math.cos(opp.angle);
  const sinO = Math.sin(opp.angle);
  const dx = ballPos.x - opp.position.x;
  const dy = ballPos.y - opp.position.y;
  const localX = dx * cosO + dy * sinO;
  const localY = Math.abs(-dx * sinO + dy * cosO);

  const minX = 38 * scale;
  const maxX = 76 * scale + ballRadius;
  const maxY = 42 * scale + ballRadius * 0.45;
  if (localX < minX || localX > maxX || localY > maxY) {
    return 0;
  }
  const pocketDx = (localX - (51.6 * scale + ballRadius * 0.6)) / (28 * scale + ballRadius);
  const pocketDy = localY / maxY;
  return clamp(1 - Math.hypot(pocketDx, pocketDy), 0, 1);
}

function ballDistanceToSubgoal(ballPos: Vec2, subgoal: Readonly<TacticalSubgoalSpec>): number {
  const dx = subgoal.ballTarget.x - ballPos.x;
  const absDy = Math.abs(subgoal.ballTarget.y - ballPos.y);
  if (subgoal.goalMouthHalfWidth <= 0) {
    return Math.hypot(dx, absDy);
  }
  const excessY = Math.max(0, absDy - subgoal.goalMouthHalfWidth);
  return Math.hypot(dx, excessY) + 0.12 * Math.min(absDy, subgoal.goalMouthHalfWidth);
}

function minWallClearance(pos: Vec2, radius: number, config: Readonly<GameState['config']>): number {
  return (
    Math.min(pos.x, config.fieldLength - pos.x, pos.y, config.fieldWidth - pos.y) - radius
  );
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}
