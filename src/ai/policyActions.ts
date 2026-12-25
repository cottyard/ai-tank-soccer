import {
  FORWARD,
  REVERSE,
  STOP,
  TURN_LEFT,
  TURN_RIGHT,
  type TankCommand
} from '../game/strategy';

/**
 * Hardware-native 5-action discrete command set matching `E:\PetTank`
 * (`TankProtocol.Motion` & `TankMotionModel.MotionKind`) and ESP32-C3 DRV8833 firmware:
 * 0: STOP       (0,  0) - 停止
 * 1: FORWARD    (1,  1) - 前进
 * 2: REVERSE   (-1, -1) - 后退
 * 3: TURN_LEFT (-1,  1) - 左转 (CCW in +X right, +Y down arena coordinates)
 * 4: TURN_RIGHT (1, -1) - 右转 (CW in +X right, +Y down arena coordinates)
 */
export const POLICY_ACTIONS = [
  STOP,
  FORWARD,
  REVERSE,
  TURN_LEFT,
  TURN_RIGHT
] as const satisfies readonly TankCommand[];

export const ACTION_NAMES = ['stop', 'forward', 'reverse', 'left', 'right'] as const;
export type DiscreteActionName = (typeof ACTION_NAMES)[number];

export const ACTION_STOP = 0;
export const ACTION_FORWARD = 1;
export const ACTION_REVERSE = 2;
export const ACTION_TURN_LEFT = 3;
export const ACTION_TURN_RIGHT = 4;

export const POLICY_ACTION_COUNT = POLICY_ACTIONS.length;

export function actionIndexToCommand(index: number): TankCommand {
  const action = POLICY_ACTIONS[clampActionIndex(index)];
  return {
    leftTrack: action.leftTrack,
    rightTrack: action.rightTrack
  };
}

export function commandToActionIndex(command: TankCommand): number {
  const left = quantizeTrack(command.leftTrack);
  const right = quantizeTrack(command.rightTrack);

  if (left === 0 && right === 0) {
    return ACTION_STOP;
  }
  if (left === right) {
    return left > 0 ? ACTION_FORWARD : ACTION_REVERSE;
  }
  return left < right ? ACTION_TURN_LEFT : ACTION_TURN_RIGHT;
}

export function clampActionIndex(index: number): number {
  if (!Number.isFinite(index)) {
    return ACTION_STOP;
  }
  return Math.max(0, Math.min(POLICY_ACTION_COUNT - 1, Math.round(index)));
}

function quantizeTrack(track: number): -1 | 0 | 1 {
  if (track > 0.5) {
    return 1;
  }
  if (track < -0.5) {
    return -1;
  }
  return 0;
}
