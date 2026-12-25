import {
  cloneState,
  createInitialState,
  type ArenaConfigPatch,
  type GameState,
  type Team
} from './model';
import { stepGame } from './simulation';
import { AiClock, type CommandMap, type Strategy } from './strategy';

export const PHYSICS_HZ = 60;
export const AI_HZ = 10;
export const FIXED_DT = 1 / PHYSICS_HZ;

export type MatchOptions = {
  red: Strategy;
  blue: Strategy;
  frames: number;
  initialState?: GameState;
  arenaConfig?: ArenaConfigPatch;
  physicsHz?: number;
  aiHz?: number;
};

export type MatchResult = {
  state: GameState;
  redDecisions: number;
  blueDecisions: number;
};

export function simulateMatch(options: MatchOptions): MatchResult {
  const physicsHz = options.physicsHz ?? PHYSICS_HZ;
  const aiHz = options.aiHz ?? AI_HZ;
  const dt = 1 / physicsHz;
  const state = options.initialState
    ? cloneState(options.initialState)
    : createInitialState(options.arenaConfig);
  const decisions: Record<Team, number> = { red: 0, blue: 0 };
  const red = countDecisions(options.red, 'red', decisions);
  const blue = countDecisions(options.blue, 'blue', decisions);
  const aiClock = new AiClock(red, blue, physicsHz, aiHz);

  for (let i = 0; i < options.frames; i += 1) {
    const commands = aiClock.update(state);
    stepGame(state, commands, dt);
  }

  return {
    state,
    redDecisions: decisions.red,
    blueDecisions: decisions.blue
  };
}

function countDecisions(
  strategy: Strategy,
  team: Team,
  decisions: Record<Team, number>
): Strategy {
  return {
    name: strategy.name,
    decide(state, requestedTeam): CommandMap {
      decisions[team] += 1;
      return strategy.decide(state, requestedTeam);
    }
  };
}
