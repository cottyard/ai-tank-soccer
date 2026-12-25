import type { GameState, Team } from '../game/model';
import type { CommandMap, Strategy, TankCommand } from '../game/strategy';
import { BUNDLED_NEURAL_WEIGHTS } from './bundledWeights';
import {
  createMpcPlannerMemory,
  planPhysicsGuidedAction,
  type MpcPlannerMemory
} from './mpcPlanner';
import {
  createInitialHistoryState,
  extractObservation,
  updateClinchTimer,
  updateRollingFrictionEstimate,
  type TankHistoryState
} from './observation';
import {
  ACTION_TURN_LEFT,
  ACTION_TURN_RIGHT,
  actionIndexToCommand
} from './policyActions';
import {
  POLICY_HIDDEN_LAYER_SIZES,
  POLICY_INPUT_COUNT,
  POLICY_OUTPUT_COUNT,
  POLICY_WEIGHT_COUNT,
  TACTIC_DIRECT_STRIKE,
  TACTIC_FLANK_LEFT,
  TACTIC_FLANK_RIGHT,
  TACTIC_GOALSIDE_INTERCEPT,
  TACTIC_PRY_LEFT,
  TACTIC_PRY_RIGHT,
  createPolicyWeights,
  evaluatePolicy,
  type PolicyWeights
} from './policyNetwork';

export type NeuralStrategyOptions = {
  weights?: PolicyWeights | (() => PolicyWeights);
  name?: string;
};

export function defaultNeuralWeights(): number[] {
  if (BUNDLED_NEURAL_WEIGHTS && BUNDLED_NEURAL_WEIGHTS.length === POLICY_WEIGHT_COUNT) {
    return [...BUNDLED_NEURAL_WEIGHTS];
  }
  return seedNeuralWeights();
}

/**
 * Structured seed weights encoding baseline macro-soccer priors over features 58..63
 * (open goal-ray clearance, flank space asymmetry, possession time advantage, clinch stall):
 */
export function seedNeuralWeights(): number[] {
  const weights = createPolicyWeights(2027);
  const hDim = POLICY_HIDDEN_LAYER_SIZES[0];
  const inStride = POLICY_INPUT_COUNT + 1;
  const hStride = hDim + 1;
  const layer2Offset = hDim * inStride;
  const outOffset = layer2Offset + hDim * hStride;
  const outStride = hDim + 1;

  for (let ch = 0; ch < 8; ch += 1) {
    weights.fill(0, ch * inStride, (ch + 1) * inStride);
    weights.fill(0, layer2Offset + ch * hStride, layer2Offset + (ch + 1) * hStride);
  }
  for (let act = 0; act < POLICY_OUTPUT_COUNT; act += 1) {
    for (let ch = 0; ch < 8; ch += 1) {
      weights[outOffset + act * outStride + ch] = 0;
    }
    weights[outOffset + act * outStride + hDim] = 0;
  }

  const setIn = (ch: number, feat: number, w: number, bias = 0) => {
    weights[ch * inStride + feat] = w;
    weights[ch * inStride + POLICY_INPUT_COUNT] = bias;
  };
  const setOut = (tactic: number, ch: number, w: number) => {
    weights[outOffset + tactic * outStride + ch] = w;
  };

  // ch0: open direct goal lane (feat 58 > 0)
  setIn(0, 58, 2.4, 0.1);
  // ch1: opponent blocking direct corridor (feat 63 > 0)
  setIn(1, 63, 2.4, -0.3);
  // ch2: left vs right flank room advantage (feat 60)
  setIn(2, 60, 2.5, 0);
  // ch3: possession advantage (feat 61: < 0 means opponent controls ball!)
  setIn(3, 61, 2.2, 0);
  // ch4: clinch stall timer (feat 62)
  setIn(4, 62, 2.6, -0.6);

  setOut(TACTIC_DIRECT_STRIKE, 0, 2.1);
  setOut(TACTIC_DIRECT_STRIKE, 1, -1.6);

  setOut(TACTIC_FLANK_LEFT, 1, 1.8);
  setOut(TACTIC_FLANK_LEFT, 2, 1.4);

  setOut(TACTIC_FLANK_RIGHT, 1, 1.8);
  setOut(TACTIC_FLANK_RIGHT, 2, -1.4);

  setOut(TACTIC_PRY_LEFT, 4, 2.2);
  setOut(TACTIC_PRY_LEFT, 2, 0.8);

  setOut(TACTIC_PRY_RIGHT, 4, 2.2);
  setOut(TACTIC_PRY_RIGHT, 2, -0.8);

  setOut(TACTIC_GOALSIDE_INTERCEPT, 3, -1.9);

  return weights;
}

/**
 * 3-Tier Hierarchical Tactical-RL + Geodesic Routing + SE(2) Physics-Rollout MPC Strategy:
 * - Tier 1 (Macro Tactical Brain): 64-dim whole-field observation -> Residual Policy selects
 *   among 6 macro-tactics (Direct Strike, Flank Left/Right, Lateral Clinch-Pry Left/Right,
 *   Goal-Side Shot-Line Defense) with commitment hysteresis.
 * - Tier 2 (Geodesic Subgoal & SE(2) Pose): computes unobstructed bypass waypoints around
 *   blockers/goalkeepers and configuration-space valid wall/corner scoop poses.
 * - Tier 3 (1.30s 10-Polygon Physics MPC): simulates 35 non-holonomic action sequences under
 *   online-estimated turf friction and outputs one of the 5 hardware-native PetTank track commands.
 */
export function createNeuralStrategy(options: NeuralStrategyOptions = {}): Strategy {
  const provided = options.weights;
  const resolveWeights: () => PolicyWeights =
    typeof provided === 'function'
      ? provided
      : () => {
          const fixed = provided ?? cachedDefaultWeights();
          return fixed;
        };

  const histories = new Map<string, TankHistoryState>();
  const mpcMemories = new Map<string, MpcPlannerMemory>();
  let lastSeenFrame = -1;
  let lastRedScore = 0;
  let lastBlueScore = 0;

  return {
    name: options.name ?? 'hierarchical-neural-mpc',
    decide(state: Readonly<GameState>, team: Team): CommandMap {
      if (
        state.frame < lastSeenFrame ||
        state.frame === 0 ||
        state.score.red !== lastRedScore ||
        state.score.blue !== lastBlueScore
      ) {
        histories.clear();
        mpcMemories.clear();
      }
      lastSeenFrame = state.frame;
      lastRedScore = state.score.red;
      lastBlueScore = state.score.blue;

      const tank = state.tanks.find(
        (candidate) => candidate.team === team && candidate.index === 0
      );
      if (!tank) {
        return {};
      }

      const prevHistory = histories.get(tank.id) ?? createInitialHistoryState();
      const frictionUpdate = updateRollingFrictionEstimate(state, prevHistory);
      const clinchSeconds = updateClinchTimer(state, team, tank, prevHistory);
      const rollingFrictionEst = frictionUpdate.est;
      const effectiveFriction =
        frictionUpdate.samples > 0 ? rollingFrictionEst : state.config.ballRollingFriction;

      const history: TankHistoryState = {
        ...prevHistory,
        rollingFrictionEst,
        frictionSampleCount: frictionUpdate.samples,
        clinchSeconds
      };

      let mpcMem = mpcMemories.get(tank.id);
      if (!mpcMem) {
        mpcMem = createMpcPlannerMemory();
        mpcMemories.set(tank.id, mpcMem);
      }

      const obs = extractObservation(state, team, tank, history);
      const tacticalLogits = evaluatePolicy(obs, resolveWeights());

      const actionIndex = planPhysicsGuidedAction(state, team, tank, {
        tacticalLogits,
        rollingFrictionEst: effectiveFriction,
        history,
        memory: mpcMem
      });

      const command: TankCommand = actionIndexToCommand(actionIndex);
      const nextTurnStreak =
        actionIndex === ACTION_TURN_RIGHT
          ? Math.max(1, history.turnStreak + 1)
          : actionIndex === ACTION_TURN_LEFT
            ? Math.min(-1, history.turnStreak - 1)
            : 0;

      histories.set(tank.id, {
        prev2Command: { ...history.prevCommand },
        prevCommand: { ...command },
        prevPosition: { ...tank.position },
        prevAngle: tank.angle,
        turnStreak: nextTurnStreak,
        prevTime: state.time,
        prevBallPos: { ...state.ball.position },
        prevBallSpeed: Math.hypot(state.ball.velocity.x, state.ball.velocity.y),
        rollingFrictionEst,
        frictionSampleCount: frictionUpdate.samples,
        clinchSeconds
      });

      return {
        [tank.id]: command
      };
    }
  };
}

let defaultWeightsCache: number[] | null = null;
function cachedDefaultWeights(): PolicyWeights {
  if (!defaultWeightsCache || defaultWeightsCache.length !== POLICY_WEIGHT_COUNT) {
    defaultWeightsCache = defaultNeuralWeights();
  }
  return defaultWeightsCache;
}
