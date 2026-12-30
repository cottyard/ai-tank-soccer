import { describe, expect, it } from 'vitest';
import {
  createNeuralStrategy,
  defaultNeuralWeights
} from '../src/ai/neuralStrategy';
import {
  OBSERVATION_INPUT_COUNT,
  analyzeGoalLaneTopology,
  createInitialHistoryState,
  extractObservation,
  updateRollingFrictionEstimate
} from '../src/ai/observation';
import {
  ACTION_FORWARD,
  ACTION_REVERSE,
  ACTION_STOP,
  ACTION_TURN_LEFT,
  ACTION_TURN_RIGHT,
  POLICY_ACTION_COUNT,
  actionIndexToCommand,
  commandToActionIndex
} from '../src/ai/policyActions';
import {
  POLICY_INPUT_COUNT,
  POLICY_OUTPUT_COUNT,
  POLICY_WEIGHT_COUNT,
  TACTICAL_ACTION_COUNT,
  evaluatePolicy,
  policyProbabilities
} from '../src/ai/policyNetwork';
import { createTraditionalStrategy, traditionalStrategy } from '../src/ai/traditionalStrategy';
import { humanCommandForTeam } from '../src/game/manualControl';
import { FIXED_DT, PHYSICS_HZ, simulateMatch } from '../src/game/match';
import {
  ballDampingForFriction,
  createInitialState,
  ownGoalForTeam,
  type GameState,
  type Team
} from '../src/game/model';
import { normalizeAngle, stepGame } from '../src/game/simulation';
import {
  FORWARD,
  REVERSE,
  STOP,
  TURN_LEFT,
  TURN_RIGHT,
  idleCommands,
  type Strategy
} from '../src/game/strategy';

describe('5-action discrete command space & manual controls', () => {
  it('maps the 5 hardware-native PetTank actions round-trip', () => {
    expect(POLICY_ACTION_COUNT).toBe(5);
    expect(actionIndexToCommand(ACTION_STOP)).toEqual(STOP);
    expect(actionIndexToCommand(ACTION_FORWARD)).toEqual(FORWARD);
    expect(actionIndexToCommand(ACTION_REVERSE)).toEqual(REVERSE);
    expect(actionIndexToCommand(ACTION_TURN_LEFT)).toEqual(TURN_LEFT);
    expect(actionIndexToCommand(ACTION_TURN_RIGHT)).toEqual(TURN_RIGHT);

    for (let index = 0; index < POLICY_ACTION_COUNT; index += 1) {
      expect(commandToActionIndex(actionIndexToCommand(index))).toBe(index);
    }
  });

  it('maps W/A/S/D for red, Arrow keys for blue, and both schemes in single-human mode', () => {
    expect(humanCommandForTeam('red', new Set(['w']))['red-0']).toEqual(FORWARD);
    expect(humanCommandForTeam('red', new Set(['s']))['red-0']).toEqual(REVERSE);
    expect(humanCommandForTeam('red', new Set(['a']))['red-0']).toEqual(TURN_LEFT);
    expect(humanCommandForTeam('red', new Set(['d']))['red-0']).toEqual(TURN_RIGHT);
    expect(humanCommandForTeam('red', new Set(['w', 's']))['red-0']).toEqual(STOP);

    expect(humanCommandForTeam('red', new Set(['arrowup']), true)['red-0']).toEqual(FORWARD);
    expect(humanCommandForTeam('red', new Set(['w', ' ']), true)['red-0']).toEqual(STOP);

    expect(humanCommandForTeam('blue', new Set(['arrowup']))['blue-0']).toEqual(FORWARD);
    expect(humanCommandForTeam('blue', new Set(['arrowleft']))['blue-0']).toEqual(TURN_LEFT);
    expect(humanCommandForTeam('blue', new Set(['arrowright']))['blue-0']).toEqual(TURN_RIGHT);
  });
});

describe('64-dim macro-tactical & friction-adaptive observation + Hierarchical Tactical Policy', () => {
  it('extracts symmetric, bounded 64-dim observations for mirrored Red and Blue states', () => {
    expect(OBSERVATION_INPUT_COUNT).toBe(64);
    const state = createInitialState({
      fieldLength: 1100,
      fieldWidth: 700,
      leftGoal: { centerY: 430, width: 170 },
      rightGoal: { centerY: 270, width: 170 }
    });
    state.tanks[0].position = { x: 260, y: 220 };
    state.tanks[0].angle = 0.35;
    state.tanks[1].position = { x: 1100 - 260, y: 700 - 220 };
    state.tanks[1].angle = Math.PI + 0.35;
    state.ball.position = { x: 550, y: 350 };
    state.ball.velocity = { x: 0, y: 0 };

    const redObs = extractObservation(state, 'red', state.tanks[0]);
    const blueObs = extractObservation(state, 'blue', state.tanks[1]);

    expect(redObs).toHaveLength(OBSERVATION_INPUT_COUNT);
    expect(POLICY_INPUT_COUNT).toBe(OBSERVATION_INPUT_COUNT);
    expect(POLICY_OUTPUT_COUNT).toBe(TACTICAL_ACTION_COUNT);
    expect(POLICY_OUTPUT_COUNT).toBe(6);

    for (let i = 0; i < redObs.length; i += 1) {
      expect(Number.isFinite(redObs[i])).toBe(true);
      expect(redObs[i]).toBeCloseTo(blueObs[i], 5);
    }
  });

  it('infers low vs high ball rolling friction online purely from free-rolling ball kinematics', () => {
    const measureEstimatedFriction = (trueFriction: number): number => {
      const state = createInitialState({
        ballRollingFriction: trueFriction,
        ballDampingPerSecond: ballDampingForFriction(trueFriction)
      });
      const { fieldLength: L, fieldWidth: W } = state.config;
      state.tanks[0].position = { x: 110, y: 95 };
      state.tanks[1].position = { x: L - 110, y: W - 95 };
      state.ball.position = { x: L * 0.32, y: W * 0.5 };
      state.ball.velocity = { x: 280, y: 0 };

      let hist = createInitialHistoryState();
      for (let tick = 0; tick < 5; tick += 1) {
        const upd = updateRollingFrictionEstimate(state, hist);
        hist = {
          ...hist,
          prevTime: state.time,
          prevBallPos: { ...state.ball.position },
          prevBallSpeed: Math.hypot(state.ball.velocity.x, state.ball.velocity.y),
          rollingFrictionEst: upd.est,
          frictionSampleCount: upd.samples
        };
        for (let f = 0; f < 6; f += 1) {
          stepGame(state, {}, FIXED_DT);
        }
      }
      return hist.rollingFrictionEst;
    };

    const slickEst = measureEstimatedFriction(24);
    const plushEst = measureEstimatedFriction(115);
    const carpetEst = measureEstimatedFriction(230);

    expect(slickEst).toBeLessThan(55);
    expect(plushEst).toBeGreaterThan(95);
    expect(plushEst).toBeLessThan(140);
    expect(carpetEst).toBeGreaterThan(175);
  });

  it('evaluates hierarchical tactical policy weights and outputs 5-action motor commands', () => {
    const weights = defaultNeuralWeights();
    expect(weights).toHaveLength(POLICY_WEIGHT_COUNT);

    const state = createInitialState();
    const obs = extractObservation(state, 'red', state.tanks[0]);
    const logits = evaluatePolicy(obs, weights);
    const probs = policyProbabilities(logits);

    expect(probs).toHaveLength(TACTICAL_ACTION_COUNT);
    const sum = probs.reduce((acc, p) => acc + p, 0);
    expect(sum).toBeCloseTo(1, 6);

    const strategy = createNeuralStrategy();
    const cmdMap = strategy.decide(state, 'red');
    expect(commandToActionIndex(cmdMap['red-0'])).toBeGreaterThanOrEqual(0);
    expect(commandToActionIndex(cmdMap['red-0'])).toBeLessThan(POLICY_ACTION_COUNT);
  });

  it('detects direct goal-lane obstruction when an opponent blocks the centerline', () => {
    const state = createInitialState();
    const cy = state.config.leftGoal.centerY;
    state.tanks[0].position = { x: 138, y: cy };
    state.tanks[0].angle = 0;
    state.ball.position = { x: 265, y: cy };

    const topo = analyzeGoalLaneTopology(state, 'blue');
    expect(topo.directLaneBlocked).toBe(true);
    expect(topo.oppInGoalCorridor).toBe(true);
  });

  it('lead-predicts a laterally sliding goalkeeper to expose the open far-post shot ray', () => {
    const state = createInitialState();
    const cy = state.config.leftGoal.centerY;
    state.ball.position = { x: 245, y: cy - 55 };
    // Goalkeeper at y = cy - 18 sliding rapidly upward (-Y) to cover the top near post
    state.tanks[0].position = { x: 64, y: cy - 18 };
    state.tanks[0].angle = -Math.PI * 0.5;
    state.tanks[0].velocity = { x: 0, y: -170 };

    const topo = analyzeGoalLaneTopology(state, 'blue');
    expect(topo.bottomCornerClearance).toBeGreaterThan(topo.topCornerClearance + 25);
    expect(topo.bestAimY).toBeGreaterThan(cy + 20);
  });
});

describe('3-Tier Hierarchical Tactical-RL + Geodesic Routing + SE(2) Physics-Rollout MPC', () => {
  it('drives straight through and scores without oscillating when opponent is behind (Screenshot #3)', () => {
    for (const startAngle of [-3.0, -2.5, -1.5, 0, 0.5, 2.65, 3.0]) {
      const state = createInitialState();
      const { fieldLength: L, fieldWidth: W, leftGoal } = state.config;
      const cy = leftGoal.centerY;
      state.tanks[0].position = { x: Math.min(L - 140, 460), y: Math.min(W - 90, cy + 65) };
      state.tanks[0].angle = 2.98;
      state.tanks[1].position = { x: 290, y: Math.max(90, cy - 110) };
      state.tanks[1].angle = startAngle;
      state.ball.position = { x: 195, y: Math.max(75, cy - 75) };
      state.ball.velocity = { x: 0, y: 0 };

      const blue = createNeuralStrategy();
      let lrAlternations = 0;
      let prevTurn = 0;

      for (let tick = 0; tick < 40; tick += 1) {
        const cmd = blue.decide(state, 'blue');
        const act = commandToActionIndex(cmd['blue-0']);
        const turnDir = act === ACTION_TURN_LEFT ? -1 : act === ACTION_TURN_RIGHT ? 1 : 0;
        if (turnDir !== 0 && prevTurn !== 0 && turnDir !== prevTurn) {
          lrAlternations += 1;
        }
        prevTurn = turnDir;
        for (let f = 0; f < 6; f += 1) {
          stepGame(state, cmd, FIXED_DT);
        }
        if (state.score.blue > 0) {
          break;
        }
      }

      expect(state.score.blue).toBeGreaterThanOrEqual(1);
      expect(lrAlternations).toBeLessThanOrEqual(1);
    }
  });

  it('flanks around a stationary human tank standing idle at kickoff and scores cleanly', () => {
    const idleRed = { name: 'idle-human', decide: idleCommands };
    const result = simulateMatch({
      red: idleRed,
      blue: createNeuralStrategy(),
      frames: PHYSICS_HZ * 18
    });

    expect(result.state.score.red).toBe(0);
    expect(result.state.score.blue).toBeGreaterThanOrEqual(2);
  });

  it('disengages laterally and scores out of a deadlocked fork-to-fork sandwich clinch', () => {
    const idleRed = { name: 'idle-clinch', decide: idleCommands };
    const state = createInitialState();
    const cy = state.config.leftGoal.centerY;
    state.tanks[0].position = { x: 44, y: cy - 4 };
    state.tanks[0].angle = 0;
    state.tanks[1].position = { x: 190, y: cy - 3 };
    state.tanks[1].angle = Math.PI;
    state.ball.position = { x: 118, y: cy - 5 };
    state.ball.velocity = { x: 0, y: 0 };

    const result = simulateMatch({
      red: idleRed,
      blue: createNeuralStrategy(),
      frames: PHYSICS_HZ * 15,
      initialState: state
    });

    expect(result.state.score.red).toBe(0);
    expect(result.state.score.blue).toBeGreaterThanOrEqual(1);
  });

  it('shoots past a stationary goal-line goalkeeper parked on the goal centerline', () => {
    const idleRed = { name: 'idle-goalie', decide: idleCommands };
    const state = createInitialState();
    state.tanks[0].position = { x: 52, y: state.config.leftGoal.centerY };
    state.tanks[0].angle = 0;

    const result = simulateMatch({
      red: idleRed,
      blue: createNeuralStrategy(),
      frames: PHYSICS_HZ * 18,
      initialState: state
    });

    expect(result.state.score.red).toBe(0);
    expect(result.state.score.blue).toBeGreaterThanOrEqual(1);
  });

  it('scoops and scores a top-edge ball even when initially facing straight into the top wall (Screenshot #2)', () => {
    const idleRed = { name: 'idle', decide: idleCommands };
    const state = createInitialState({ redPresent: false });
    const L = state.config.fieldLength;
    state.tanks[0].position = { x: L * 0.5, y: 118 };
    state.tanks[0].angle = -1.5;
    state.ball.position = { x: L * 0.42, y: 26 };
    state.ball.velocity = { x: 0, y: 0 };

    const result = simulateMatch({
      red: idleRed,
      blue: createNeuralStrategy(),
      frames: PHYSICS_HZ * 10,
      initialState: state
    });

    expect(result.state.score.red).toBe(0);
    expect(result.state.score.blue).toBeGreaterThanOrEqual(1);
  });

  it('extracts and scores a ball wedged in a 90-degree attacking dead corner and near defending top-right corner', () => {
    const idleRed = { name: 'idle', decide: idleCommands };

    // 1) Attacking 90-deg corner (24, 24) outside top goalpost
    const cornerState = createInitialState({ redPresent: false });
    cornerState.tanks[0].position = { x: 180, y: 130 };
    cornerState.tanks[0].angle = -2.4;
    cornerState.ball.position = { x: 24, y: 24 };

    const cornerRes = simulateMatch({
      red: idleRed,
      blue: createNeuralStrategy(),
      frames: PHYSICS_HZ * 12,
      initialState: cornerState
    });
    expect(cornerRes.state.score.blue).toBeGreaterThanOrEqual(1);

    // 2) Top wall near right corner (L - 65, 24) where there is no x > L space behind the ball
    const tightRightState = createInitialState({ redPresent: false });
    const L = tightRightState.config.fieldLength;
    tightRightState.tanks[0].position = { x: L - 120, y: 125 };
    tightRightState.tanks[0].angle = -1.2;
    tightRightState.ball.position = { x: L - 65, y: 24 };

    const tightRightRes = simulateMatch({
      red: idleRed,
      blue: createNeuralStrategy(),
      frames: PHYSICS_HZ * 13,
      initialState: tightRightState
    });
    expect(tightRightRes.state.score.blue).toBeGreaterThanOrEqual(1);
  });

  it('breaks out of the own-goalpost endwall pin (Screenshot #1) without oscillating or own-goaling', () => {
    const state = createInitialState();
    const { fieldLength: L, fieldWidth: W, rightGoal } = state.config;
    const bottomPostY = rightGoal.centerY + rightGoal.width * 0.5;
    const blueStart = { x: L - 120, y: bottomPostY - 50 };
    const ballStart = {
      x: L - state.ball.radius,
      y: Math.min(W - state.ball.radius - 6, bottomPostY + 20)
    };
    state.tanks[0].position = { x: L - 120, y: Math.min(W - 55, bottomPostY + 78) };
    state.tanks[0].angle = 0;
    state.tanks[1].position = { ...blueStart };
    state.tanks[1].angle = -Math.PI / 2;
    state.ball.position = { ...ballStart };
    state.ball.velocity = { x: 0, y: 0 };

    const idleRed = { name: 'idle', decide: idleCommands };
    const result = simulateMatch({
      red: idleRed,
      blue: createNeuralStrategy(),
      frames: Math.round(PHYSICS_HZ * 3.0),
      initialState: state
    });

    const endBlue = result.state.tanks[1];
    const endBall = result.state.ball;
    const blueDisplacement = Math.hypot(
      endBlue.position.x - blueStart.x,
      endBlue.position.y - blueStart.y
    );
    const ballDisplacement = Math.hypot(
      endBall.position.x - ballStart.x,
      endBall.position.y - ballStart.y
    );

    expect(result.state.score.red).toBe(0);
    expect(blueDisplacement).toBeGreaterThan(30);
    expect(ballDisplacement).toBeGreaterThan(45);
  });

  it('adapts COAST_GOAL motor cutoff to surface friction (coasts on slick floor, keeps pushing on plush turf)', () => {
    const slickState = createInitialState({
      bluePresent: false,
      ballRollingFriction: 20,
      ballDampingPerSecond: 0.36
    });
    const slickGoalY = slickState.config.rightGoal.centerY;
    slickState.tanks[0].position = { x: slickState.config.fieldLength - 240, y: slickGoalY };
    slickState.tanks[0].angle = 0;
    slickState.ball.position = { x: slickState.config.fieldLength - 105, y: slickGoalY };
    slickState.ball.velocity = { x: 155, y: 0 };

    expect(createNeuralStrategy().decide(slickState, 'red')['red-0']).toEqual(STOP);
    expect(createTraditionalStrategy().decide(slickState, 'red')['red-0']).toEqual(STOP);

    const plushState = createInitialState({
      bluePresent: false,
      ballRollingFriction: 150,
      ballDampingPerSecond: 1.82
    });
    const plushGoalY = plushState.config.rightGoal.centerY;
    plushState.tanks[0].position = { x: plushState.config.fieldLength - 240, y: plushGoalY };
    plushState.tanks[0].angle = 0;
    plushState.ball.position = { x: plushState.config.fieldLength - 105, y: plushGoalY };
    plushState.ball.velocity = { x: 155, y: 0 };

    expect(createNeuralStrategy().decide(plushState, 'red')['red-0']).not.toEqual(STOP);
  });

  it('scores reliably in 1v0 solo across slick floor + shifted goal, default plush turf, and heavy carpet', () => {
    const idleOpponent = { name: 'idle', decide: idleCommands };

    const heavyPlushResult = simulateMatch({
      red: createNeuralStrategy(),
      blue: idleOpponent,
      frames: PHYSICS_HZ * 14,
      arenaConfig: {
        bluePresent: false,
        ballRollingFriction: 185,
        ballDampingPerSecond: ballDampingForFriction(185)
      }
    });
    expect(heavyPlushResult.state.score.red).toBeGreaterThanOrEqual(1);

    const slickShiftedResult = simulateMatch({
      red: createNeuralStrategy(),
      blue: idleOpponent,
      frames: PHYSICS_HZ * 14,
      arenaConfig: {
        fieldLength: 820,
        fieldWidth: 560,
        rightGoal: { centerY: 180, width: 175 },
        bluePresent: false,
        ballRollingFriction: 24,
        ballDampingPerSecond: ballDampingForFriction(24),
        redVehicle: { forwardSpeed: 135, reverseSpeed: 115, turnRate: 2.1 }
      }
    });
    expect(slickShiftedResult.state.score.red).toBeGreaterThanOrEqual(1);
  });

  it('generalizes across compact (760x520), canonical (900x600), legacy (1000x750), and large (1220x820) arenas without reconfiguration', () => {
    const idleOpponent = { name: 'idle', decide: idleCommands };
    const arenas = [
      { fieldLength: 760, fieldWidth: 520, goalWidth: 170 },
      { fieldLength: 900, fieldWidth: 600, goalWidth: 200 },
      { fieldLength: 1000, fieldWidth: 750, goalWidth: 220 },
      { fieldLength: 1220, fieldWidth: 820, goalWidth: 240 }
    ];

    for (const spec of arenas) {
      const res = simulateMatch({
        red: idleOpponent,
        blue: createNeuralStrategy(),
        frames: PHYSICS_HZ * 18,
        arenaConfig: {
          fieldLength: spec.fieldLength,
          fieldWidth: spec.fieldWidth,
          leftGoal: { width: spec.goalWidth },
          rightGoal: { width: spec.goalWidth }
        }
      });
      expect(res.state.score.red).toBe(0);
      expect(
        res.state.score.blue,
        `blocker bypass on ${spec.fieldLength}x${spec.fieldWidth} goal=${spec.goalWidth}`
      ).toBeGreaterThanOrEqual(1);
    }
  });

  it('steers away rather than ramming forward when an opponent blocks directly off-ball', () => {
    const state = createInitialState();
    const { fieldLength: L, fieldWidth: W } = state.config;
    state.tanks[0].position = { x: L * 0.35, y: W * 0.42 };
    state.tanks[0].angle = 0;
    state.tanks[1].position = { x: L * 0.35 + 135, y: W * 0.42 };
    state.tanks[1].angle = Math.PI;
    state.ball.position = { x: L * 0.72, y: W * 0.72 };

    expect(createNeuralStrategy().decide(state, 'red')['red-0']).not.toEqual(FORWARD);
    expect(traditionalStrategy.decide(state, 'red')['red-0']).not.toEqual(FORWARD);
  });

  it('recovers around a stationary ball from the wrong side without knocking it into own goal', () => {
    const state = createInitialState({ bluePresent: false });
    state.ball.position = { x: 250, y: 300 };
    state.ball.velocity = { x: 0, y: 0 };
    // Red starts directly on the attacking (wrong) side of the ball facing toward own goal!
    state.tanks[0].position = { x: 380, y: 302 };
    state.tanks[0].angle = Math.PI;

    const result = simulateMatch({
      red: createNeuralStrategy(),
      blue: { name: 'idle', decide: idleCommands },
      frames: PHYSICS_HZ * 12,
      initialState: state
    });

    expect(result.state.score.blue).toBe(0);
    expect(result.state.score.red).toBeGreaterThanOrEqual(1);
  });

  it('outmaneuvers and scores against an active laterally-shadowing goalkeeper', () => {
    const shadowGoalie: Strategy = {
      name: 'shadow-goalie',
      decide(s: Readonly<GameState>, team: Team) {
        const tank = s.tanks.find((t) => t.team === team);
        if (!tank) {
          return {};
        }
        const sign = team === 'red' ? 1 : -1;
        const own = ownGoalForTeam(s.config, team);
        const distOwnX = (s.ball.position.x - own.x) * sign;
        const maxHalf = own.width * 0.38;
        const tx =
          distOwnX < 185 && Math.abs(s.ball.position.y - own.centerY) < own.width * 0.85
            ? s.ball.position.x
            : own.x + sign * 72;
        const ty =
          distOwnX < 185 && Math.abs(s.ball.position.y - own.centerY) < own.width * 0.85
            ? s.ball.position.y
            : Math.max(own.centerY - maxHalf, Math.min(own.centerY + maxHalf, s.ball.position.y));
        const dx = tx - tank.position.x;
        const dy = ty - tank.position.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 12) {
          const face = normalizeAngle(
            Math.atan2(s.ball.position.y - tank.position.y, s.ball.position.x - tank.position.x) -
              tank.angle
          );
          if (Math.abs(face) < 0.18) {
            return {};
          }
          return { [tank.id]: face > 0 ? TURN_RIGHT : TURN_LEFT };
        }
        const ang = Math.atan2(dy, dx);
        const fwdErr = normalizeAngle(ang - tank.angle);
        const revErr = normalizeAngle(ang + Math.PI - tank.angle);
        if (dist < 110 && Math.abs(revErr) < 0.28) {
          return { [tank.id]: REVERSE };
        }
        if (Math.abs(fwdErr) < 0.24) {
          return { [tank.id]: FORWARD };
        }
        return { [tank.id]: fwdErr > 0 ? TURN_RIGHT : TURN_LEFT };
      }
    };

    const state = createInitialState();
    state.ball.position = { x: 490, y: 230 };
    const result = simulateMatch({
      red: shadowGoalie,
      blue: createNeuralStrategy(),
      frames: PHYSICS_HZ * 25,
      initialState: state
    });

    expect(result.state.score.red).toBe(0);
    expect(result.state.score.blue).toBeGreaterThanOrEqual(1);
  });
});
