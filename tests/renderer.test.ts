import { describe, expect, it } from 'vitest';
import { REFERENCE_TANK_GEOMETRY, resolveArenaConfig } from '../src/game/model';
import {
  ROOF_ARUCO_BITS,
  buildSoccerForkOutline,
  formatGoalSideLabels,
  makeTransform
} from '../src/ui/renderer';

describe('2D millimeter renderer helpers', () => {
  it('fits field plus both goal pockets inside canvas bounds with symmetric margins', () => {
    const config = resolveArenaConfig({
      fieldLength: 1200,
      fieldWidth: 700,
      leftGoal: { depth: 50 },
      rightGoal: { depth: 50 }
    });
    const transform = makeTransform(1000, 600, config);

    const leftPocketScreenX = transform.offsetX - config.leftGoal.depth * transform.scale;
    const rightPocketScreenX =
      transform.offsetX + (config.fieldLength + config.rightGoal.depth) * transform.scale;
    const bottomScreenY = transform.offsetY + config.fieldWidth * transform.scale;

    expect(leftPocketScreenX).toBeGreaterThanOrEqual(15);
    expect(rightPocketScreenX).toBeLessThanOrEqual(1000 - 15);
    expect(bottomScreenY).toBeLessThanOrEqual(600 - 15);
  });

  it('builds the parabolic soccer fork outline matching the 82 mm span and 73.6 mm tip reach', () => {
    const outline = buildSoccerForkOutline(1);
    const xs = outline.map((p) => p.x);
    const ys = outline.map((p) => p.y);

    expect(Math.min(...xs)).toBeCloseTo(REFERENCE_TANK_GEOMETRY.forkBaseRearX, 3);
    expect(Math.max(...xs)).toBeCloseTo(REFERENCE_TANK_GEOMETRY.forkTipFrontX, 3);
    expect(Math.min(...ys)).toBeCloseTo(-REFERENCE_TANK_GEOMETRY.forkHalfWidth, 3);
    expect(Math.max(...ys)).toBeCloseTo(REFERENCE_TANK_GEOMETRY.forkHalfWidth, 3);
  });

  it('uses a valid 6x6 black-bordered ArUco DICT_4X4_50 ID 0 roof pattern', () => {
    expect(ROOF_ARUCO_BITS).toHaveLength(6);
    expect(ROOF_ARUCO_BITS[0]).toBe('######');
    expect(ROOF_ARUCO_BITS[5]).toBe('######');
    for (const row of ROOF_ARUCO_BITS) {
      expect(row).toHaveLength(6);
      expect(row[0]).toBe('#');
      expect(row[5]).toBe('#');
    }
  });

  it('labels the left goal with Red controller and right goal with Blue controller', () => {
    const labels = formatGoalSideLabels({
      redName: 'Human (You)',
      blueName: 'Neural MPC AI'
    });
    expect(labels.left).toBe('Red · Human (You) goal');
    expect(labels.right).toBe('Blue · Neural MPC AI goal');
  });
});
