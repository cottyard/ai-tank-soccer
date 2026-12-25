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

function buildStaticCandidatePlans(): readonly (readonly number[])[] {
  const plans: number[][] = [
    Array(HORIZON_STEPS).fill(F),
    Array(HORIZON_STEPS).fill(B)
  ];

  // Dense 1-tick (~15 deg) turn-then-drive spectrum: k = 1..11 ticks of L or R, then F
  for (let k = 1; k <= 11; k += 1) {
    plans.push([...Array(k).fill(L), ...Array(HORIZON_STEPS - k).fill(F)]);
    plans.push([...Array(k).fill(R), ...Array(HORIZON_STEPS - k).fill(F)]);
  }

  // Non-holonomic Reverse-J wall/clinch backoff -> turn -> forward scoop
  plans.push([B, B, B, L, L, L, L, F, F, F, F, F, F]);
  plans.push([B, B, B, R, R, R, R, F, F, F, F, F, F]);
  plans.push([B, B, B, B, L, L, L, L, L, L, F, F, F]);
  plans.push([B, B, B, B, R, R, R, R, R, R, F, F, F]);

  // Drive-in + align parallel / crescent-fork pivot hook
  plans.push([F, F, L, L, L, L, F, F, F, F, F, F, F]);
  plans.push([F, F, R, R, R, R, F, F, F, F, F, F, F]);
  plans.push([F, F, F, L, L, L, L, F, F, F, F, F, F]);
  plans.push([F, F, F, R, R, R, R, F, F, F, F, F, F]);
  plans.push([F, F, F, F, L, L, L, L, L, F, F, F, F]);
  plans.push([F, F, F, F, R, R, R, R, R, F, F, F, F]);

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
  //    conversely, HARD-MASK defensive retreat on a clean attacking breakaway!
  const incomingVx = -ball.velocity.x * attackSign;
  const distOwnX = (ball.position.x - ownGoal.x) * attackSign;
  if (
    incomingVx > 95 &&
    distOwnX < config.fieldLength * 0.52 &&
    Math.abs(ball.position.y - ownGoal.centerY) < ownGoal.width * 1.1
  ) {
    logits[TACTIC_GOALSIDE_INTERCEPT] += 2.5;
  } else if (dMe + 75 < dOpp && incomingVx < 65 && distOwnX > 180) {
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

  // 4. Universal Semi-MDP commitment hysteresis: hold ANY valid (unmasked) active tactic across
  //    its commitment window so macro-intent never chatters at 10 Hz!
  if (memory.tacticHoldTicks > 0) {
    const prev = memory.activeTactic;
    if (logits[prev] > HARD_MASK * 0.1) {
      const stillValidFlank =
        prev !== TACTIC_FLANK_LEFT && prev !== TACTIC_FLANK_RIGHT
          ? true
          : topology.directLaneBlocked || topology.oppInGoalCorridor;
      if (stillValidFlank) {
        logits[prev] += 1.35;
      }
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

  const safeWallY = Math.max(55, tank.chassisWidth * 0.55 + 10);
  const safeWallX = Math.max(56, tank.chassisWidth * 0.55 + 11);
  const hugWall = Math.max(46, tank.chassisWidth * 0.55);

  const distOwnX = (bx - ownGoal.x) * attackSign;
  if (distOwnX < 82) {
    // Ball pinned on our own end-wall / goalpost: clear diagonally forward & OUTWARD away from own goal mouth!
    const outwardY = by >= ownGoal.centerY ? 1 : -1;
    const clearTarget: Vec2 = {
      x: clamp(ownGoal.x + attackSign * 220, 80, L - 80),
      y: clamp(by + outwardY * 115, 60, W - 60)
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

  // Mode 5: GOALSIDE_INTERCEPT — block threat ray between predicted ball and own goal mouth
  // Only shadow passively when ball is out in open field (> 250 mm from own goal) & opponent leads;
  // when ball is near own goal or slow/contestable, step in and clear it immediately!
  if (tactic === TACTIC_GOALSIDE_INTERCEPT) {
    const predBx = clamp(bx + ball.velocity.x * 0.24, ball.radius, L - ball.radius);
    const predBy = clamp(by + ball.velocity.y * 0.24, ball.radius, W - ball.radius);
    const dxOwn = predBx - ownGoal.x;
    const dyOwn = predBy - ownGoal.centerY;
    const distOwn = Math.hypot(dxOwn, dyOwn) || 1;
    const dMeBall = Math.hypot(bx - tank.position.x, by - tank.position.y);
    const dOppBall = opponent
      ? Math.hypot(bx - opponent.position.x, by - opponent.position.y)
      : 999;
    const ballSpeed = Math.hypot(ball.velocity.x, ball.velocity.y);
    const oppSpeed = opponent
      ? Math.hypot(opponent.velocity.x, opponent.velocity.y)
      : 0;

    if (
      distOwn > 250 &&
      dMeBall > 155 &&
      (ballSpeed > 42 || (oppSpeed > 32 && dOppBall + 35 < dMeBall))
    ) {
      const guardDist = clamp(distOwn * 0.46, 125, 280);
      const gx = clamp(ownGoal.x + (dxOwn / distOwn) * guardDist, safeWallX, L - safeWallX);
      const gy = clamp(ownGoal.centerY + (dyOwn / distOwn) * guardDist, safeWallY, W - safeWallY);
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
  let useFlank = tactic === TACTIC_FLANK_LEFT || tactic === TACTIC_FLANK_RIGHT;
  let flankWorldY: -1 | 1 =
    tactic === TACTIC_FLANK_LEFT
      ? (-attackSign as -1 | 1)
      : tactic === TACTIC_FLANK_RIGHT
        ? (attackSign as -1 | 1)
        : topology.preferredFlankWorldY;

  if (!useFlank && topology.directLaneBlocked && opponent) {
    useFlank = true;
    flankWorldY = topology.preferredFlankWorldY;
  }

  // 50/50 Loose-Ball Sprint Guard: if we do not yet control the ball (> 140mm away) and the
  // opponent is actively sprinting toward the ball at comparable distance, win the straight-line
  // race to first touch before curving wide onto a flanking arc!
  if (useFlank && opponent) {
    const dMeBall = Math.hypot(bx - tank.position.x, by - tank.position.y);
    const dOppBall = Math.hypot(bx - opponent.position.x, by - opponent.position.y);
    const oppVelTowardBall =
      ((bx - opponent.position.x) * opponent.velocity.x +
        (by - opponent.position.y) * opponent.velocity.y) /
      Math.max(1, dOppBall);
    if (dMeBall > 140 && oppVelTowardBall > 55 && dOppBall < dMeBall + 85) {
      useFlank = false;
    }
  }

  let ballTarget: Vec2;
  let goalMouthHalfWidth = 0;
  let avoidOpponentForkTrap = false;

  if (useFlank && opponent && topology.directLaneBlocked) {
    avoidOpponentForkTrap = true;
    const oppForkY =
      opponent.position.y + Math.sin(opponent.angle) * (46 * opponent.spec.geometryScale);
    const oppMidY = 0.5 * (opponent.position.y + oppForkY);

    // If the ball has already broken >= 38mm onto one open wing of the blocker, stay on that wing
    // rather than crossing back through the opponent's front fork!
    if (Math.abs(by - oppMidY) > 38) {
      const ballSideY: -1 | 1 = by < oppMidY ? -1 : 1;
      const sideHasRoom = ballSideY < 0 ? oppMidY > 135 : W - oppMidY > 135;
      if (sideHasRoom) {
        flankWorldY = ballSideY;
      }
    }

    const anchorY = flankWorldY < 0
      ? Math.min(opponent.position.y, oppForkY)
      : Math.max(opponent.position.y, oppForkY);
    const lateralSpan = opponent.chassisWidth * 0.85 + ball.radius + 82;

    // If chosen wing is squeezed against the side wall (< 95 mm gap), bypass on the wide-open side!
    let candY = anchorY + flankWorldY * lateralSpan;
    if (candY < 68 || candY > W - 68) {
      const altSign = (flankWorldY * -1) as -1 | 1;
      const altAnchor = altSign < 0
        ? Math.min(opponent.position.y, oppForkY)
        : Math.max(opponent.position.y, oppForkY);
      const altY = altAnchor + altSign * lateralSpan;
      if (altY >= 68 && altY <= W - 68) {
        flankWorldY = altSign;
        candY = altY;
      }
    }

    const flankY = clamp(candY, 66, W - 66);
    // Place longitudinal gate slightly ball-side / abreast of opponent so we clear their fork BEFORE cutting in!
    const oppFrontX =
      opponent.position.x - attackSign * (opponent.forkReach * 0.55 + 24);
    const flankX = clamp(oppFrontX, 82, L - 82);
    ballTarget = { x: flankX, y: flankY };
  } else {
    // Attacking end-wall outside goalposts -> pull slightly off end wall in front of goal mouth!
    const distGoalX = (targetGoal.x - bx) * attackSign;
    if (distGoalX < 85 && Math.abs(by - targetGoal.centerY) > targetGoal.width * 0.45) {
      ballTarget = {
        x: targetGoal.x - attackSign * 65,
        y: targetGoal.centerY
      };
    } else {
      // Open lane into target goal mouth! Only bias toward a specific corner when opponent is
      // actually inside the goal corridor; when open net, accept ANY clean trajectory across the goal mouth!
      const safeHalf = Math.max(20, targetGoal.width * 0.5 - ball.radius - 12);
      const aimY =
        useFlank && opponent && topology.oppInGoalCorridor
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

  const nearLeftOrRight = bx < 76 || bx > L - 76;
  const nearTopOrBottom = by < 54 || by > W - 54;
  const inGoalMouthY = Math.abs(by - W * 0.5) < Math.min(targetGoal.width, ownGoal.width) * 0.44;

  // 1) 2-Wall Tight Corner (outside goal mouth) -> single fork-tip wall-parallel wedge!
  if (nearLeftOrRight && (by < 76 || by > W - 76) && !inGoalMouthY) {
    const hugOffset = Math.max(45, tank.chassisWidth * 0.54);
    const isAttackingEnd = Math.abs(bx - targetGoal.x) < Math.abs(bx - ownGoal.x);
    if (isAttackingEnd) {
      return {
        x: clamp(bx - attackSign * (76 * scale), 84 * scale, L - 84 * scale),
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
      y: clamp(by - toCornerY * (78 * scale), 86 * scale, W - 86 * scale),
      angle: toCornerY < 0 ? -Math.PI * 0.5 : Math.PI * 0.5,
      isCornerOrPry: true
    };
  }

  // 2) Own End Wall / Goalpost Zone -> protect goal mouth & sweep outward along end-wall lane!
  const distOwnX = (bx - ownGoal.x) * attackSign;
  if (distOwnX < 78) {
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
    return {
      x: clamp(ownGoal.x + attackSign * hugWall, hugWall, L - hugWall),
      y: clamp(by - toCornerY * (76 * scale), 84 * scale, W - 84 * scale),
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

  // 4) Attacking End Wall Outside Goalposts -> sweep parallel to end wall toward goal mouth!
  const distTargetX = (targetGoal.x - bx) * attackSign;
  if (distTargetX < 74 && Math.abs(by - targetGoal.centerY) > targetGoal.width * 0.45) {
    const inwardGoalY = by > targetGoal.centerY ? -1 : 1;
    const behindY = by - inwardGoalY * (51.6 * scale + ball.radius + 10);
    if (behindY >= safeWallY && behindY <= W - safeWallY) {
      return {
        x: clamp(targetGoal.x - attackSign * hugWall, hugWall, L - hugWall),
        y: behindY,
        angle: inwardGoalY > 0 ? Math.PI * 0.5 : -Math.PI * 0.5,
        isCornerOrPry: true
      };
    }
  }

  // 5) Open Field (Direct or Geodesic Flank Subgoal!) -> align fork pocket behind ball along `ball -> ballTarget`!
  const sdx = ballTarget.x - bx;
  const sdy = ballTarget.y - by;
  const slen = Math.hypot(sdx, sdy) || 1;
  const sux = sdx / slen;
  const suy = sdy / slen;
  const setupDist = 51.6 * scale + ball.radius + 14;

  return {
    x: clamp(bx - sux * setupDist, safeWallX, L - safeWallX),
    y: clamp(by - suy * setupDist, safeWallY, W - safeWallY),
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

  // Strongly penalize immediate bang-bang TURN_LEFT <-> TURN_RIGHT chattering on step 0!
  const prevApplied = sim.tanks[meIdx].lastAppliedCommand;
  const step0Cmd = actionIndexToCommand(plan[0]);
  const wasInPlaceTurn = prevApplied.leftTrack * prevApplied.rightTrack < 0;
  const nowInPlaceTurn = step0Cmd.leftTrack * step0Cmd.rightTrack < 0;
  if (wasInPlaceTurn && nowInPlaceTurn && prevApplied.leftTrack !== step0Cmd.leftTrack) {
    cumulativePenalty += 0.085;
  }

  const commandMap: CommandMap = {};

  for (let step = 0; step < HORIZON_STEPS; step += 1) {
    const me = sim.tanks[meIdx];
    const act = plan[step];
    const myCmd = actionIndexToCommand(act);
    commandMap[me.id] = myCmd;

    if (oppIdx >= 0) {
      const opp = sim.tanks[oppIdx];
      commandMap[opp.id] = step < 4 ? initOpLastCmd : actionIndexToCommand(ACTION_STOP);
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
    const dMeBallBefore = Math.hypot(
      sim.ball.position.x - me.position.x,
      sim.ball.position.y - me.position.y
    );
    const contestingBall = dMeBallBefore < me.radius + sim.ball.radius + 68;
    if (dMeBallBefore < me.forkReach + sim.ball.radius + 6) {
      touchedBall = true;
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
      cumulativePenalty += contestingBall || touchedBall ? 0.008 : 0.75;
    }
    const newStall = meAfter.telemetry.wallStallSeconds - prevStall;
    if (newStall > 0.01) {
      cumulativePenalty += newStall * 1.15;
    }

    if (subgoal.avoidOpponentForkTrap && oppIdx >= 0) {
      const opp = sim.tanks[oppIdx];
      const oppPocketX =
        opp.position.x + Math.cos(opp.angle) * (51.6 * opp.spec.geometryScale);
      const oppPocketY =
        opp.position.y + Math.sin(opp.angle) * (51.6 * opp.spec.geometryScale);
      const dBallOppPocket = Math.hypot(
        sim.ball.position.x - oppPocketX,
        sim.ball.position.y - oppPocketY
      );
      if (dBallOppPocket < sim.ball.radius + 36) {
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

  // Defensive shadow or Clinch-Disengage Stage A: prioritize reaching the flank/intercept pose cleanly!
  if (subgoal.isDefensiveShadow || subgoal.isClinchDisengageStage) {
    const dPose = Math.hypot(
      endMe.position.x - subgoal.tankPose.x,
      endMe.position.y - subgoal.tankPose.y
    );
    const align = Math.cos(normalizeAngle(subgoal.tankPose.angle - endMe.angle));
    return -2.6 * (dPose / arenaDiag) + 0.55 * align * Math.exp(-dPose / 200) - cumulativePenalty;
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

  // Strongly penalize leaving the ball inside the opponent's 68mm concave fork trap (capped at 68mm
  // so once the ball clears the fork tips, it cuts straight into the goal instead of retreating!)
  if (subgoal.avoidOpponentForkTrap && oppIdx >= 0) {
    const opp = sim.tanks[oppIdx];
    const oppPocketX =
      opp.position.x + Math.cos(opp.angle) * (51.6 * opp.spec.geometryScale);
    const oppPocketY =
      opp.position.y + Math.sin(opp.angle) * (51.6 * opp.spec.geometryScale);
    const dBallOppPocket = Math.hypot(
      endBall.position.x - oppPocketX,
      endBall.position.y - oppPocketY
    );
    if (dBallOppPocket < endBall.radius + 48) {
      score -= 1.35 * (1 - dBallOppPocket / (endBall.radius + 48));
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

  // 3. Fork-pocket capture aligned with subgoal vector (sustained plush-turf dribbling!)
  const cosA = Math.cos(endMe.angle);
  const sinA = Math.sin(endMe.angle);
  const pocketOffset = 51.6 * endMe.spec.geometryScale;
  const pocketWx = endMe.position.x + cosA * pocketOffset;
  const pocketWy = endMe.position.y + sinA * pocketOffset;
  const dPocketBall = Math.hypot(endBall.position.x - pocketWx, endBall.position.y - pocketWy);
  const subAngle = Math.atan2(toSubUy, toSubUx);
  const subHeadingCos = Math.cos(normalizeAngle(subAngle - endMe.angle));

  if (dPocketBall < endBall.radius + 22 && subHeadingCos > 0.25) {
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

  const dPose = Math.hypot(endMe.position.x - curRef.x, endMe.position.y - curRef.y);
  const poseAlign = Math.cos(normalizeAngle(curRef.angle - endMe.angle));
  const nearPoseWeight = Math.exp(-dPose / 220);

  score -= 1.45 * (dPose / arenaDiag);
  score += 0.48 * poseAlign * nearPoseWeight;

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
    memory.stagnantAnchorBall === null
  ) {
    memory.stagnantAnchorPos = { ...tank.position };
    memory.stagnantAnchorBall = { ...ball.position };
    memory.stagnantAnchorAngle = tank.angle;
    memory.stagnantTicks = 0;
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

  if (movedTank > 20 || movedBall > 15 || turned > 0.45) {
    memory.stagnantAnchorPos = { ...tank.position };
    memory.stagnantAnchorBall = { ...ball.position };
    memory.stagnantAnchorAngle = tank.angle;
    memory.stagnantTicks = 0;
    return false;
  }

  memory.stagnantTicks += 1;
  if (memory.stagnantTicks < 12) {
    return false;
  }

  // Stagnated in < 20mm / < 0.45 rad box for 1.2s without ball progress -> commit 0.7s escape!
  memory.stagnantTicks = 0;
  memory.stagnantAnchorPos = { ...tank.position };
  memory.stagnantAnchorBall = { ...ball.position };
  memory.stagnantAnchorAngle = tank.angle;

  const cosA = Math.cos(tank.angle);
  const sinA = Math.sin(tank.angle);
  const rearProbeX = tank.position.x - cosA * 52;
  const rearProbeY = tank.position.y - sinA * 52;
  const margin = 46;
  const rearClearWall =
    rearProbeX > margin &&
    rearProbeX < config.fieldLength - margin &&
    rearProbeY > margin &&
    rearProbeY < config.fieldWidth - margin;
  const rearClearOpp =
    !opponent ||
    Math.hypot(rearProbeX - opponent.position.x, rearProbeY - opponent.position.y) >
      tank.radius + opponent.radius * 0.75;

  const toCenterAngle = Math.atan2(
    config.fieldWidth * 0.5 - tank.position.y,
    config.fieldLength * 0.5 - tank.position.x
  );
  const turnAct =
    normalizeAngle(toCenterAngle - tank.angle) >= 0 ? ACTION_TURN_RIGHT : ACTION_TURN_LEFT;

  if (rearClearWall && rearClearOpp) {
    memory.escapeQueue = [B, B, B, B, turnAct, turnAct, turnAct];
  } else {
    memory.escapeQueue = [turnAct, turnAct, turnAct, turnAct, F, F, F];
  }
  return true;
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
