import { describe, expect, it } from 'vitest';
import {
  DEFAULT_ARENA_CONFIG,
  DEFAULT_VEHICLE_CONFIG,
  REFERENCE_TANK_CONVEX_PARTS,
  REFERENCE_TANK_GEOMETRY,
  REFERENCE_TANK_OUTER_HULL,
  createInitialState,
  estimateBallStopDistance,
  type Vec2
} from '../src/game/model';
import { stepGame } from '../src/game/simulation';
import {
  FORWARD,
  REVERSE,
  STOP,
  TURN_LEFT,
  TURN_RIGHT,
  idleCommands
} from '../src/game/strategy';

const DT = 1 / 60;

describe('3D-derived 2D tank geometry & parabolic soccer fork', () => {
  it('matches exact millimeter dimensions from soccer_fork_assembly.blend', () => {
    expect(REFERENCE_TANK_GEOMETRY.chassisWidth).toBeCloseTo(83.154, 3);
    expect(REFERENCE_TANK_GEOMETRY.chassisLength).toBeCloseTo(86.203, 3);
    expect(REFERENCE_TANK_GEOMETRY.totalLength).toBeCloseTo(117.319, 3);
    expect(REFERENCE_TANK_GEOMETRY.forkHalfWidth * 2).toBeCloseTo(82.0, 3);
    expect(REFERENCE_TANK_GEOMETRY.forkPocketCenterX).toBeCloseTo(51.6, 3);
    expect(REFERENCE_TANK_GEOMETRY.forkTipFrontX).toBeCloseTo(73.6, 3);
  });

  it('decomposes into strictly convex polygons with valid outward SAT winding and hull containment', () => {
    expect(REFERENCE_TANK_CONVEX_PARTS.length).toBe(10);

    for (let partIdx = 0; partIdx < REFERENCE_TANK_CONVEX_PARTS.length; partIdx += 1) {
      const part = REFERENCE_TANK_CONVEX_PARTS[partIdx];
      expect(part.length).toBeGreaterThanOrEqual(4);

      for (let i = 0; i < part.length; i += 1) {
        const a = part[i];
        const b = part[(i + 1) % part.length];
        const c = part[(i + 2) % part.length];
        const e1x = b.x - a.x;
        const e1y = b.y - a.y;
        const e2x = c.x - b.x;
        const e2y = c.y - b.y;
        const cross = e1x * e2y - e1y * e2x;
        expect(cross, `part ${partIdx} vertex ${i} convexity`).toBeGreaterThan(0);
        expect(
          pointInsideConvexPolygon(a, REFERENCE_TANK_OUTER_HULL),
          `part ${partIdx} vertex ${i} inside outer hull`
        ).toBe(true);
      }
    }
  });

  it('preserves a true concave pocket inside the parabolic fork mouth', () => {
    const state = createInitialState();
    const tank = state.tanks[0];
    tank.position = { x: 300, y: 300 };
    tank.angle = 0;

    // Ball of radius 20 mm centered at localX = 72.5, localY = 0 sits inside the open
    // crescent mouth (pocket floor is at 51.6 mm -> 72.5 - 20 = 52.5 > 51.6; tips are at |y| ~ 39.2)
    state.ball.position = { x: 300 + 72.5, y: 300 };
    state.ball.velocity = { x: 0, y: 0 };
    const before = { ...state.ball.position };

    stepGame(state, idleCommands(), DT);

    expect(Math.hypot(state.ball.position.x - before.x, state.ball.position.y - before.y)).toBeLessThan(1e-4);
  });

  it('cradles and centers an off-axis ball when pushing forward with the parabolic fork', () => {
    const state = createInitialState({
      fieldLength: 1200,
      fieldWidth: 700
    });
    const red = state.tanks[0];
    state.tanks[1].position = { x: 1080, y: 600 }; // move blue out of the lane

    red.position = { x: 250, y: 350 };
    red.angle = 0;
    // Place ball 16 mm off-center inside the fork capture width
    state.ball.position = { x: 250 + 74, y: 350 + 16 };
    state.ball.velocity = { x: 0, y: 0 };

    for (let i = 0; i < 90; i += 1) {
      stepGame(state, { [red.id]: FORWARD }, DT);
    }

    // Ball should be carried forward and funneled closer to the fork centerline (|dy| < 16 mm)
    expect(state.ball.position.x).toBeGreaterThan(360);
    expect(Math.abs(state.ball.position.y - red.position.y)).toBeLessThan(12);
  });

  it('separates overlapping tank forks cleanly without residual intersection', () => {
    const state = createInitialState();
    const a = state.tanks[0];
    const b = state.tanks[1];
    a.position = { x: 400, y: 300 };
    a.angle = 0;
    b.position = { x: 400 + REFERENCE_TANK_GEOMETRY.forkTipFrontX * 2 - 14, y: 306 };
    b.angle = Math.PI;

    stepGame(state, idleCommands(), DT);

    expect(tankPartsOverlap(a, b)).toBe(false);
    expect(a.telemetry.opponentCollisions).toBe(1);
    expect(b.telemetry.opponentCollisions).toBe(1);
  });

  it('anchors a stationary opponent via high static friction while the ramming tank slips its tracks', () => {
    const state = createInitialState();
    const attacker = state.tanks[0];
    const stationary = state.tanks[1];
    state.ball.position = { x: 450, y: 100 };

    // 1) 2.0-second full-speed T-bone ram into a stationary tank
    attacker.position = { x: 280, y: 300 };
    attacker.angle = 0;
    stationary.position = { x: 435, y: 300 };
    stationary.angle = Math.PI * 0.5;
    const startPos = { ...stationary.position };

    for (let i = 0; i < 120; i += 1) {
      stepGame(state, { [attacker.id]: FORWARD }, DT);
    }

    const stationaryShiftMm = Math.hypot(
      stationary.position.x - startPos.x,
      stationary.position.y - startPos.y
    );
    expect(stationaryShiftMm).toBeLessThan(1.5);
    expect(attacker.telemetry.trackSlipSeconds).toBeGreaterThan(1.2);
    expect(Math.hypot(attacker.velocity.x, attacker.velocity.y)).toBeLessThan(5);
    expect(tankPartsOverlap(attacker, stationary)).toBe(false);

    // 2) Fork-pivot rotational sweep into an adjacent stationary tank does not shove it sideways
    const pivotState = createInitialState();
    const pivoter = pivotState.tanks[0];
    const blocker = pivotState.tanks[1];
    pivotState.ball.position = { x: 750, y: 100 };
    pivoter.position = { x: 330, y: 220 };
    pivoter.angle = 0;
    blocker.position = { x: 400, y: 315 };
    blocker.angle = 0;
    expect(tankPartsOverlap(pivoter, blocker)).toBe(false);
    const blockerStart = { ...blocker.position };

    for (let i = 0; i < 90; i += 1) {
      stepGame(pivotState, { [pivoter.id]: TURN_RIGHT }, DT);
    }

    const blockerShiftMm = Math.hypot(
      blocker.position.x - blockerStart.x,
      blocker.position.y - blockerStart.y
    );
    expect(blockerShiftMm).toBeLessThan(1.0);
    expect(pivoter.telemetry.trackSlipSeconds).toBeGreaterThan(0.5);
    expect(tankPartsOverlap(pivoter, blocker)).toBe(false);
  });

  it('cancels symmetric head-on pushing equally while allowing angled glancing scrapes past a parked tank', () => {
    // 1) Symmetric head-on collision cancels at the midpoint
    const headOn = createInitialState();
    headOn.ball.position = { x: 450, y: 100 };
    headOn.tanks[0].position = { x: 340, y: 300 };
    headOn.tanks[0].angle = 0;
    headOn.tanks[1].position = { x: 560, y: 300 };
    headOn.tanks[1].angle = Math.PI;

    for (let i = 0; i < 90; i += 1) {
      stepGame(headOn, { 'red-0': FORWARD, 'blue-0': FORWARD }, DT);
    }
    const midX = 0.5 * (headOn.tanks[0].position.x + headOn.tanks[1].position.x);
    expect(Math.abs(midX - 450)).toBeLessThan(1.0);
    expect(tankPartsOverlap(headOn.tanks[0], headOn.tanks[1])).toBe(false);

    // 2) Glancing ~18-deg brush along a stationary tank's flat side slides past without knocking it away
    const glance = createInitialState();
    glance.ball.position = { x: 800, y: 100 };
    glance.tanks[0].position = { x: 382, y: 382 };
    glance.tanks[0].angle = -0.28;
    glance.tanks[1].position = { x: 430, y: 275 };
    glance.tanks[1].angle = 0;
    expect(tankPartsOverlap(glance.tanks[0], glance.tanks[1])).toBe(false);
    const parkedStart = { ...glance.tanks[1].position };

    for (let i = 0; i < 110; i += 1) {
      stepGame(glance, { 'red-0': FORWARD }, DT);
    }
    const parkedShift = Math.hypot(
      glance.tanks[1].position.x - parkedStart.x,
      glance.tanks[1].position.y - parkedStart.y
    );
    expect(parkedShift).toBeLessThan(1.5);
    expect(glance.tanks[0].position.x).toBeGreaterThan(460);
  });
});

describe('PetTank real-world kinematics, latency, and configurable arena goals', () => {
  it('maintains full calibrated speed indefinitely with no virtual battery throttling', () => {
    expect(DEFAULT_VEHICLE_CONFIG.forwardSpeed).toBeGreaterThanOrEqual(160);
    const state = createInitialState({
      fieldLength: 3000,
      redVehicle: { forwardSpeed: 180 }
    });
    const red = state.tanks[0];
    red.position = { x: 150, y: 300 };
    state.ball.position = { x: 2850, y: 550 };

    // Drive forward continuously for 12 seconds (720 frames @ 60 Hz)
    for (let i = 0; i < 720; i += 1) {
      stepGame(state, { [red.id]: FORWARD }, DT);
    }

    expect(Math.hypot(red.velocity.x, red.velocity.y)).toBeCloseTo(180, 1);
    expect(red.telemetry.activeMotorSeconds).toBeCloseTo(12, 2);
  });

  it('uses the 900x600 mm arena with centered 200 mm goals as the canonical default', () => {
    expect(DEFAULT_ARENA_CONFIG.fieldLength).toBe(900);
    expect(DEFAULT_ARENA_CONFIG.fieldWidth).toBe(600);
    expect(DEFAULT_ARENA_CONFIG.leftGoal.width).toBe(200);
    expect(DEFAULT_ARENA_CONFIG.rightGoal.width).toBe(200);
    expect(DEFAULT_ARENA_CONFIG.leftGoal.centerY).toBe(DEFAULT_ARENA_CONFIG.fieldWidth / 2);
    expect(DEFAULT_ARENA_CONFIG.rightGoal.centerY).toBe(DEFAULT_ARENA_CONFIG.fieldWidth / 2);
  });

  it('models high-drag plush velvet turf vs low-friction hard floor accurately', () => {
    expect(DEFAULT_ARENA_CONFIG.ballRollingFriction).toBeGreaterThanOrEqual(100);

    // 1) Default plush velvet turf: a 220 mm/s ping-pong ball decelerates rapidly (< 105 mm roll)
    const plushState = createInitialState();
    const plushStartX = plushState.config.fieldLength * 0.3;
    plushState.tanks = [];
    plushState.ball.position = { x: plushStartX, y: plushState.config.fieldWidth * 0.5 };
    plushState.ball.velocity = { x: 220, y: 0 };
    for (let i = 0; i < 180; i += 1) {
      stepGame(plushState, {}, DT);
    }
    const plushRoll = plushState.ball.position.x - plushStartX;
    const predictedPlush = estimateBallStopDistance(
      220,
      plushState.config.ballRollingFriction,
      plushState.config.ballDampingPerSecond
    );
    expect(plushState.ball.velocity.x).toBe(0);
    expect(plushRoll).toBeGreaterThan(55);
    expect(plushRoll).toBeLessThan(105);
    expect(Math.abs(plushRoll - predictedPlush)).toBeLessThan(6);

    // 2) Low-friction hard floor: same 220 mm/s ping-pong ball glides > 3x further (> 260 mm)
    const slickState = createInitialState({
      ballRollingFriction: 22,
      ballDampingPerSecond: 0.36
    });
    const slickStartX = slickState.config.fieldLength * 0.3;
    slickState.tanks = [];
    slickState.ball.position = { x: slickStartX, y: slickState.config.fieldWidth * 0.5 };
    slickState.ball.velocity = { x: 220, y: 0 };
    for (let i = 0; i < 360; i += 1) {
      stepGame(slickState, {}, DT);
    }
    const slickRoll = slickState.ball.position.x - slickStartX;
    expect(slickRoll).toBeGreaterThan(plushRoll * 3);
    expect(slickRoll).toBeGreaterThan(260);
  });

  it('rotates around the forward-offset skid-steer pivot center during in-place turns', () => {
    const pivotOffset = 13.8;
    const state = createInitialState({
      redVehicle: { pivotForwardOffset: pivotOffset, turnRate: 1.0 }
    });
    const red = state.tanks[0];
    red.position = { x: 450, y: 300 };
    red.angle = 0;
    state.ball.position = { x: 150, y: 150 };

    const initialPivotWorld = {
      x: red.position.x + Math.cos(red.angle) * pivotOffset,
      y: red.position.y + Math.sin(red.angle) * pivotOffset
    };

    for (let i = 0; i < 48; i += 1) {
      stepGame(state, { [red.id]: TURN_RIGHT }, DT);
    }
    expect(red.angle).toBeGreaterThan(0.5);

    const afterRightPivotWorld = {
      x: red.position.x + Math.cos(red.angle) * pivotOffset,
      y: red.position.y + Math.sin(red.angle) * pivotOffset
    };
    const pivotDrift = Math.hypot(
      afterRightPivotWorld.x - initialPivotWorld.x,
      afterRightPivotWorld.y - initialPivotWorld.y
    );
    // While chassis origin moved significantly, the forward pivot stayed within ~1 mm!
    expect(Math.hypot(red.position.x - 450, red.position.y - 300)).toBeGreaterThan(6);
    expect(pivotDrift).toBeLessThan(1.5);

    // TURN_LEFT reverses angular velocity
    for (let i = 0; i < 30; i += 1) {
      stepGame(state, { [red.id]: TURN_LEFT }, DT);
    }
    expect(red.angularVelocity).toBeLessThan(-0.8);

    // STOP coasts to rest smoothly
    for (let i = 0; i < 20; i += 1) {
      stepGame(state, { [red.id]: STOP }, DT);
    }
    expect(Math.abs(red.angularVelocity)).toBe(0);
    expect(Math.hypot(red.velocity.x, red.velocity.y)).toBe(0);
  });

  it('models pipeline command latency frames accurately', () => {
    const state = createInitialState({
      redVehicle: { commandLatencyFrames: 2 }
    });
    const red = state.tanks[0];
    const startX = red.position.x;

    stepGame(state, { [red.id]: REVERSE }, DT);
    expect(red.position.x).toBe(startX);
    stepGame(state, { [red.id]: REVERSE }, DT);
    expect(red.position.x).toBe(startX);
    stepGame(state, { [red.id]: REVERSE }, DT);
    expect(red.position.x).toBeLessThan(startX);
  });

  it('scores only inside shifted/custom goal mouths and bounces off shifted end walls', () => {
    // Off-center right goal at Y = 170 mm (width = 140 mm -> [100, 240]) on a 1000 x 650 field
    const state = createInitialState({
      fieldLength: 1000,
      fieldWidth: 650,
      rightGoal: { centerY: 170, width: 140, depth: 45 }
    });

    // 1) Shot aimed at field midpoint Y = 325 mm (outside the shifted goal!) must bounce off wall
    state.ball.position = { x: 1000 - state.ball.radius - 2, y: 325 };
    state.ball.velocity = { x: 240, y: 0 };
    stepGame(state, idleCommands(), DT);
    expect(state.score.red).toBe(0);
    expect(state.ball.velocity.x).toBeLessThan(0);

    // 2) Shot aimed into the shifted goal center Y = 170 mm must cross x = 1000 and score for Red
    state.ball.position = { x: 996, y: 170 };
    state.ball.velocity = { x: 260, y: 0 };
    stepGame(state, idleCommands(), DT);
    expect(state.score.red).toBe(1);
  });
});

function localToWorld(origin: Vec2, angle: number, local: Vec2): Vec2 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return {
    x: origin.x + c * local.x - s * local.y,
    y: origin.y + s * local.x + c * local.y
  };
}

function pointInsideConvexPolygon(point: Vec2, polygon: readonly Vec2[]): boolean {
  for (let i = 0; i < polygon.length; i += 1) {
    const start = polygon[i];
    const end = polygon[(i + 1) % polygon.length];
    const edgeX = end.x - start.x;
    const edgeY = end.y - start.y;
    const outwardX = edgeY;
    const outwardY = -edgeX;
    if ((point.x - start.x) * outwardX + (point.y - start.y) * outwardY > 1e-3) {
      return false;
    }
  }
  return true;
}

function tankPartsOverlap(
  a: { position: Vec2; angle: number },
  b: { position: Vec2; angle: number }
): boolean {
  const partsA = REFERENCE_TANK_CONVEX_PARTS.map((p) =>
    p.map((pt) => localToWorld(a.position, a.angle, pt))
  );
  const partsB = REFERENCE_TANK_CONVEX_PARTS.map((p) =>
    p.map((pt) => localToWorld(b.position, b.angle, pt))
  );

  for (const pa of partsA) {
    for (const pb of partsB) {
      if (convexPolygonsOverlap(pa, pb)) {
        return true;
      }
    }
  }
  return false;
}

function convexPolygonsOverlap(a: readonly Vec2[], b: readonly Vec2[]): boolean {
  const all = [
    ...a.map((p, i) => ({ a: p, b: a[(i + 1) % a.length] })),
    ...b.map((p, i) => ({ a: p, b: b[(i + 1) % b.length] }))
  ];
  for (const edge of all) {
    const ex = edge.b.x - edge.a.x;
    const ey = edge.b.y - edge.a.y;
    const len = Math.hypot(ex, ey) || 1;
    const ax = ey / len;
    const ay = -ex / len;
    let minA = Infinity;
    let maxA = -Infinity;
    for (const p of a) {
      const v = p.x * ax + p.y * ay;
      minA = Math.min(minA, v);
      maxA = Math.max(maxA, v);
    }
    let minB = Infinity;
    let maxB = -Infinity;
    for (const p of b) {
      const v = p.x * ax + p.y * ay;
      minB = Math.min(minB, v);
      maxB = Math.max(maxB, v);
    }
    if (maxA <= minB + 0.02 || maxB <= minA + 0.02) {
      return false;
    }
  }
  return true;
}
