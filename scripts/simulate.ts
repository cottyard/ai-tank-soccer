import { createNeuralStrategy } from '../src/ai/neuralStrategy';
import { traditionalStrategy } from '../src/ai/traditionalStrategy';
import { AI_HZ, PHYSICS_HZ, simulateMatch } from '../src/game/match';
import { resolveArenaConfig } from '../src/game/model';

const seconds = Number(process.argv[2] ?? '45');
const fieldLengthArg = process.argv[3] ? Number(process.argv[3]) : undefined;
const fieldWidthArg = process.argv[4] ? Number(process.argv[4]) : undefined;
const goalWidthArg = process.argv[5] ? Number(process.argv[5]) : undefined;
const frames = Math.max(1, Math.round(seconds * PHYSICS_HZ));

const arenaConfig = resolveArenaConfig({
  ...(fieldLengthArg ? { fieldLength: fieldLengthArg } : {}),
  ...(fieldWidthArg ? { fieldWidth: fieldWidthArg } : {}),
  ...(goalWidthArg
    ? { leftGoal: { width: goalWidthArg }, rightGoal: { width: goalWidthArg } }
    : {})
});
const result = simulateMatch({
  red: traditionalStrategy,
  blue: createNeuralStrategy(),
  frames,
  arenaConfig
});

const { state } = result;
const red = state.tanks[0];
const blue = state.tanks[1];
const elapsed = Math.max(1 / PHYSICS_HZ, state.time);

console.log(
  JSON.stringify(
    {
      arenaMm: `${arenaConfig.fieldLength}x${arenaConfig.fieldWidth}`,
      goalWidthMm: arenaConfig.leftGoal.width,
      ballDiameterMm: arenaConfig.ballRadius * 2,
      ballRollingFriction: arenaConfig.ballRollingFriction,
      forwardSpeedMmPerSec: arenaConfig.redVehicle.forwardSpeed,
      physicsHz: PHYSICS_HZ,
      aiHz: AI_HZ,
      frames: state.frame,
      seconds: Number(state.time.toFixed(2)),
      score: state.score,
      redMotorDuty: Number(((red.telemetry.activeMotorSeconds / elapsed) * 100).toFixed(1)),
      blueMotorDuty: Number(((blue.telemetry.activeMotorSeconds / elapsed) * 100).toFixed(1)),
      redSwitches: red.telemetry.commandSwitches,
      blueSwitches: blue.telemetry.commandSwitches,
      redTrackSlipSec: Number(red.telemetry.trackSlipSeconds.toFixed(2)),
      blueTrackSlipSec: Number(blue.telemetry.trackSlipSeconds.toFixed(2)),
      tankCollisions: red.telemetry.opponentCollisions
    },
    null,
    2
  )
);
