import type { Team } from './model';
import {
  FORWARD,
  REVERSE,
  STOP,
  TURN_LEFT,
  TURN_RIGHT,
  type CommandMap,
  type TankCommand
} from './strategy';

export type HumanControlScheme = {
  forward: string;
  backward: string;
  left: string;
  right: string;
};

/**
 * Directional 5-action keyboard schemes matching the real tank's WebUI (`tank.html`)
 * and `PetTank` discrete drive protocol (前进 / 后退 / 左转 / 右转 / 停止).
 */
export const HUMAN_CONTROL_SCHEMES: Record<Team, HumanControlScheme> = {
  red: {
    forward: 'w',
    backward: 's',
    left: 'a',
    right: 'd'
  },
  blue: {
    forward: 'arrowup',
    backward: 'arrowdown',
    left: 'arrowleft',
    right: 'arrowright'
  }
};

export function humanCommandForTeam(
  team: Team,
  pressedKeys: ReadonlySet<string>,
  allowBothSchemes = false
): CommandMap {
  if (pressedKeys.has(' ')) {
    return { [`${team}-0`]: STOP };
  }

  const primary = directionalCommandFromKeys(pressedKeys, HUMAN_CONTROL_SCHEMES[team]);
  if (!allowBothSchemes || (primary.leftTrack !== 0 || primary.rightTrack !== 0)) {
    return { [`${team}-0`]: primary };
  }

  const fallbackTeam: Team = team === 'red' ? 'blue' : 'red';
  return {
    [`${team}-0`]: directionalCommandFromKeys(pressedKeys, HUMAN_CONTROL_SCHEMES[fallbackTeam])
  };
}

function directionalCommandFromKeys(
  pressedKeys: ReadonlySet<string>,
  scheme: HumanControlScheme
): TankCommand {
  const forward = pressedKeys.has(scheme.forward);
  const backward = pressedKeys.has(scheme.backward);
  const left = pressedKeys.has(scheme.left);
  const right = pressedKeys.has(scheme.right);

  if (left !== right) {
    return left ? TURN_LEFT : TURN_RIGHT;
  }
  if (forward !== backward) {
    return forward ? FORWARD : REVERSE;
  }
  return STOP;
}
