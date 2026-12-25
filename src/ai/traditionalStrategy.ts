import type { GameState, Team } from '../game/model';
import type { CommandMap, Strategy } from '../game/strategy';
import {
  createHybridFsmMemory,
  geometricTacticalAction,
  type HybridFsmMemory
} from './hybridFsm';
import {
  createInitialHistoryState,
  updateRollingFrictionEstimate,
  type TankHistoryState
} from './observation';
import { actionIndexToCommand } from './policyActions';

/**
 * Stateful parameter- & friction-adaptive geometric strategy powered by the 6-mode Tactical FSM.
 */
export function createTraditionalStrategy(name = 'traditional'): Strategy {
  const memories = new Map<string, HybridFsmMemory>();
  const histories = new Map<string, TankHistoryState>();
  let lastFrame = -1;
  let lastRedScore = 0;
  let lastBlueScore = 0;

  return {
    name,
    decide(state: Readonly<GameState>, team: Team): CommandMap {
      if (
        state.frame < lastFrame ||
        state.frame === 0 ||
        state.score.red !== lastRedScore ||
        state.score.blue !== lastBlueScore
      ) {
        memories.clear();
        histories.clear();
      }
      lastFrame = state.frame;
      lastRedScore = state.score.red;
      lastBlueScore = state.score.blue;

      const tank = state.tanks.find((cand) => cand.team === team && cand.index === 0);
      if (!tank) {
        return {};
      }

      let mem = memories.get(tank.id);
      if (!mem) {
        mem = createHybridFsmMemory();
        memories.set(tank.id, mem);
      }
      const prevHist = histories.get(tank.id) ?? createInitialHistoryState();
      const frictionUpdate = updateRollingFrictionEstimate(state, prevHist);
      const fsmFrictionEst =
        frictionUpdate.samples > 0 ? frictionUpdate.est : state.config.ballRollingFriction;

      const actionIndex = geometricTacticalAction(state, team, tank, mem, fsmFrictionEst);
      const command = actionIndexToCommand(actionIndex);

      histories.set(tank.id, {
        ...prevHist,
        prev2Command: { ...prevHist.prevCommand },
        prevCommand: { ...command },
        prevPosition: { ...tank.position },
        prevAngle: tank.angle,
        prevTime: state.time,
        prevBallPos: { ...state.ball.position },
        prevBallSpeed: Math.hypot(state.ball.velocity.x, state.ball.velocity.y),
        rollingFrictionEst: frictionUpdate.est,
        frictionSampleCount: frictionUpdate.samples
      });

      return {
        [tank.id]: command
      };
    }
  };
}

export const traditionalStrategy: Strategy = createTraditionalStrategy();
export default traditionalStrategy;
