import {
  DEFAULT_ARENA_CONFIG,
  REFERENCE_TANK_CONVEX_PARTS,
  REFERENCE_TANK_GEOMETRY,
  type ArenaConfig,
  type GameState,
  type GoalSpec,
  type Tank,
  type Team,
  type Vec2
} from '../game/model';
import type { CommandMap } from '../game/strategy';

export type Transform = {
  scale: number;
  offsetX: number;
  offsetY: number;
};

export type RenderMeta = {
  redName: string;
  blueName: string;
  commands: CommandMap;
  showTrails: boolean;
  showHitboxes?: boolean;
};

export function formatGoalSideLabels(
  meta: Pick<RenderMeta, 'redName' | 'blueName'>
): { left: string; right: string } {
  return {
    left: `Red · ${meta.redName} goal`,
    right: `Blue · ${meta.blueName} goal`
  };
}

type TrailPoint = {
  position: Vec2;
  frame: number;
};

const TEAM_COLORS: Record<Team, string> = {
  red: '#ef5b5b',
  blue: '#4a6fe3'
};

const TEAM_DARK: Record<Team, string> = {
  red: '#881b24',
  blue: '#1e3a8a'
};

/**
 * Exact 6x6 ArUco DICT_4X4_50 ID 0 bit pattern (including 1-cell black border)
 * from `E:\tank\model\tools\build_cover_plates_3mf.py`, top row oriented toward +localX (fork).
 */
export const ROOF_ARUCO_BITS = [
  '######',
  '#.#..#',
  '##.#.#',
  '###..#',
  '###.##',
  '######'
] as const;

export class FieldRenderer {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly ballTrail: TrailPoint[] = [];
  private transform: Transform = { scale: 1, offsetX: 0, offsetY: 0 };
  private lastConfigKey = '';

  constructor(private readonly canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Canvas 2D context is unavailable');
    }
    this.ctx = ctx;
  }

  resize(config: Readonly<ArenaConfig> = DEFAULT_ARENA_CONFIG): void {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    this.canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.transform = makeTransform(rect.width, rect.height, config);
    this.lastConfigKey = arenaTransformKey(config, rect.width, rect.height);
  }

  render(state: GameState, meta: RenderMeta): void {
    const rect = this.canvas.getBoundingClientRect();
    const key = arenaTransformKey(state.config, rect.width, rect.height);
    if (key !== this.lastConfigKey) {
      this.transform = makeTransform(rect.width, rect.height, state.config);
      this.lastConfigKey = key;
    }

    this.ctx.clearRect(0, 0, rect.width, rect.height);
    this.drawBackground(rect.width, rect.height);
    this.drawField(state.config);

    if (state.frame === 0 && this.ballTrail.length > 0) {
      this.ballTrail.length = 0;
    }
    this.ballTrail.push({ position: { ...state.ball.position }, frame: state.frame });
    while (this.ballTrail.length > 90 || (this.ballTrail[0]?.frame ?? 0) < state.frame - 90) {
      this.ballTrail.shift();
    }

    if (meta.showTrails) {
      this.drawBallTrail(state.frame, state.ball.radius);
    }

    this.drawGoalLabels(state.config, meta);
    for (const tank of state.tanks) {
      this.drawTank(tank, meta.commands[tank.id], state.frame, meta.showHitboxes === true);
    }
    this.drawBall(state.ball.position, state.ball.radius);
  }

  private drawBackground(width: number, height: number): void {
    const gradient = this.ctx.createLinearGradient(0, 0, width, height);
    gradient.addColorStop(0, '#0f1d18');
    gradient.addColorStop(0.48, '#152821');
    gradient.addColorStop(1, '#111827');
    this.ctx.fillStyle = gradient;
    this.ctx.fillRect(0, 0, width, height);
  }

  private drawField(config: Readonly<ArenaConfig>): void {
    const ctx = this.ctx;
    const topLeft = this.toScreen({ x: 0, y: 0 });
    const bottomRight = this.toScreen({ x: config.fieldLength, y: config.fieldWidth });
    const width = bottomRight.x - topLeft.x;
    const height = bottomRight.y - topLeft.y;
    const s = this.transform.scale;

    ctx.save();
    ctx.translate(topLeft.x, topLeft.y);

    // Turf surface
    ctx.fillStyle = '#17603f';
    ctx.fillRect(0, 0, width, height);

    const stripes = 8;
    for (let i = 0; i < stripes; i += 1) {
      ctx.fillStyle = i % 2 === 0 ? 'rgba(255,255,255,0.035)' : 'rgba(0,0,0,0.035)';
      ctx.fillRect((width / stripes) * i, 0, width / stripes, height);
    }

    // Goal pockets outside x = 0 and x = fieldLength
    this.drawGoalPocket('left', config.leftGoal, width, s);
    this.drawGoalPocket('right', config.rightGoal, width, s);

    // Pitch markings scaled proportionally to arena dimensions
    ctx.strokeStyle = 'rgba(240, 253, 244, 0.82)';
    ctx.lineWidth = Math.max(1.5, s * 2.4);
    ctx.strokeRect(0, 0, width, height);

    ctx.beginPath();
    ctx.moveTo(width / 2, 0);
    ctx.lineTo(width / 2, height);
    ctx.stroke();

    const centerCircleRadius = Math.min(config.fieldLength, config.fieldWidth) * 0.14;
    this.strokeCircle(config.fieldLength / 2, config.fieldWidth / 2, centerCircleRadius);
    this.strokeCircle(config.fieldLength / 2, config.fieldWidth / 2, Math.max(4, config.ballRadius * 0.25));

    const boxDepth = Math.min(config.fieldLength * 0.16, config.leftGoal.width * 0.65);
    const leftBoxSpan = Math.min(config.fieldWidth - 20, config.leftGoal.width * 1.45);
    const rightBoxSpan = Math.min(config.fieldWidth - 20, config.rightGoal.width * 1.45);
    this.strokeBox(0, config.leftGoal.centerY - leftBoxSpan / 2, boxDepth, leftBoxSpan);
    this.strokeBox(
      config.fieldLength - boxDepth,
      config.rightGoal.centerY - rightBoxSpan / 2,
      boxDepth,
      rightBoxSpan
    );

    // Solid perimeter walls with cut-outs at the two goal mouths
    const wallThickness = Math.max(4, s * 9);
    ctx.strokeStyle = '#273549';
    ctx.lineWidth = wallThickness;
    ctx.lineCap = 'butt';

    const leftTopY = (config.leftGoal.centerY - config.leftGoal.width / 2) * s;
    const leftBotY = (config.leftGoal.centerY + config.leftGoal.width / 2) * s;
    const rightTopY = (config.rightGoal.centerY - config.rightGoal.width / 2) * s;
    const rightBotY = (config.rightGoal.centerY + config.rightGoal.width / 2) * s;

    ctx.beginPath();
    // Top and bottom walls
    ctx.moveTo(0, 0);
    ctx.lineTo(width, 0);
    ctx.moveTo(0, height);
    ctx.lineTo(width, height);
    // Left wall segments outside leftGoal
    ctx.moveTo(0, 0);
    ctx.lineTo(0, leftTopY);
    ctx.moveTo(0, leftBotY);
    ctx.lineTo(0, height);
    // Right wall segments outside rightGoal
    ctx.moveTo(width, 0);
    ctx.lineTo(width, rightTopY);
    ctx.moveTo(width, rightBotY);
    ctx.lineTo(width, height);
    ctx.stroke();

    // Physical goalposts
    const postRadius = Math.max(3, s * 4.5);
    ctx.fillStyle = '#f8fafc';
    for (const [px, py] of [
      [0, leftTopY],
      [0, leftBotY],
      [width, rightTopY],
      [width, rightBotY]
    ]) {
      ctx.beginPath();
      ctx.arc(px, py, postRadius, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  private drawGoalPocket(
    side: 'left' | 'right',
    goal: Readonly<GoalSpec>,
    fieldScreenWidth: number,
    scale: number
  ): void {
    const ctx = this.ctx;
    const topY = (goal.centerY - goal.width / 2) * scale;
    const mouthHeight = goal.width * scale;
    const depth = goal.depth * scale;
    const x = side === 'left' ? -depth : fieldScreenWidth;

    ctx.save();
    ctx.fillStyle = 'rgba(15, 23, 42, 0.52)';
    ctx.fillRect(x, topY, depth, mouthHeight);

    // Subtle goal net grid
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.16)';
    ctx.lineWidth = 1;
    const step = Math.max(6, scale * 14);
    ctx.beginPath();
    for (let gx = x + step; gx < x + depth; gx += step) {
      ctx.moveTo(gx, topY);
      ctx.lineTo(gx, topY + mouthHeight);
    }
    for (let gy = topY + step; gy < topY + mouthHeight; gy += step) {
      ctx.moveTo(x, gy);
      ctx.lineTo(x + depth, gy);
    }
    ctx.stroke();

    // Goal frame & threshold line
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = Math.max(2.5, scale * 4.5);
    ctx.beginPath();
    if (side === 'left') {
      ctx.moveTo(0, topY);
      ctx.lineTo(-depth, topY);
      ctx.lineTo(-depth, topY + mouthHeight);
      ctx.lineTo(0, topY + mouthHeight);
    } else {
      ctx.moveTo(fieldScreenWidth, topY);
      ctx.lineTo(fieldScreenWidth + depth, topY);
      ctx.lineTo(fieldScreenWidth + depth, topY + mouthHeight);
      ctx.lineTo(fieldScreenWidth, topY + mouthHeight);
    }
    ctx.stroke();

    ctx.strokeStyle = 'rgba(248, 250, 252, 0.55)';
    ctx.setLineDash([Math.max(3, scale * 6), Math.max(3, scale * 6)]);
    ctx.lineWidth = Math.max(1.5, scale * 2);
    ctx.beginPath();
    const lineX = side === 'left' ? 0 : fieldScreenWidth;
    ctx.moveTo(lineX, topY);
    ctx.lineTo(lineX, topY + mouthHeight);
    ctx.stroke();
    ctx.restore();
  }

  private drawGoalLabels(config: Readonly<ArenaConfig>, meta: RenderMeta): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.font = '600 11px Inter, system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(255,255,255,0.68)';

    const left = this.toScreen({ x: 22, y: config.leftGoal.centerY });
    const right = this.toScreen({ x: config.fieldLength - 22, y: config.rightGoal.centerY });
    const labels = formatGoalSideLabels(meta);

    ctx.save();
    ctx.translate(left.x, left.y);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText(labels.left, 0, 0);
    ctx.restore();

    ctx.save();
    ctx.translate(right.x, right.y);
    ctx.rotate(Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText(labels.right, 0, 0);
    ctx.restore();

    ctx.restore();
  }

  private drawTank(
    tank: Tank,
    command: { leftTrack: number; rightTrack: number } | undefined,
    frame: number,
    showHitboxes: boolean
  ): void {
    const ctx = this.ctx;
    const center = this.toScreen(tank.position);
    const unitScale = this.transform.scale * tank.spec.geometryScale;
    const geom = REFERENCE_TANK_GEOMETRY;

    ctx.save();
    ctx.translate(center.x, center.y);
    ctx.rotate(tank.angle);

    // 1. Ground shadow
    ctx.save();
    ctx.translate(2, 3);
    ctx.fillStyle = 'rgba(0, 0, 0, 0.30)';
    roundRect(
      ctx,
      geom.lidRearX * unitScale,
      -geom.lidHalfWidth * unitScale,
      (geom.lidFrontX - geom.lidRearX) * unitScale,
      geom.lidHalfWidth * 2 * unitScale,
      2 * unitScale
    );
    ctx.fill();
    drawPolygon(ctx, buildSoccerForkOutline(unitScale));
    ctx.fill();
    ctx.restore();

    // 2. Left & right rubber/PLA tracks (履带_左 / 履带_右: protruding slightly ahead of lid)
    const leftPower = command?.leftTrack ?? 0;
    const rightPower = command?.rightTrack ?? 0;
    const trackCenterY = ((geom.trackInnerY + geom.trackOuterY) * 0.5) * unitScale;
    const trackWidthPx = Math.max(4, (geom.trackOuterY - geom.trackInnerY) * unitScale);
    const trackLengthPx = (geom.trackFrontX - geom.trackRearX) * unitScale;
    this.drawTrack(geom.trackRearX * unitScale, -trackCenterY, trackLengthPx, trackWidthPx, leftPower, frame);
    this.drawTrack(geom.trackRearX * unitScale, trackCenterY, trackLengthPx, trackWidthPx, rightPower, frame);

    // 3. Front mounting bracket (前支架 - blue/slate)
    ctx.fillStyle = '#3b5998';
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.72)';
    ctx.lineWidth = Math.max(1, 0.9 * unitScale);
    roundRect(
      ctx,
      geom.bracketRearX * unitScale,
      -geom.bracketHalfWidth * unitScale,
      (geom.bracketFrontX - geom.bracketRearX) * unitScale,
      geom.bracketHalfWidth * 2 * unitScale,
      2 * unitScale
    );
    ctx.fill();
    ctx.stroke();

    // 4. Green parabolic crescent soccer fork (足球叉)
    const forkOutline = buildSoccerForkOutline(unitScale);
    ctx.fillStyle = '#2f855a';
    drawPolygon(ctx, forkOutline);
    ctx.fill();
    ctx.strokeStyle = '#1c4532';
    ctx.lineWidth = Math.max(1, 1.1 * unitScale);
    ctx.stroke();

    // Inner parabolic lip highlight on the fork
    ctx.strokeStyle = 'rgba(167, 243, 208, 0.45)';
    ctx.lineWidth = Math.max(1, 0.8 * unitScale);
    ctx.beginPath();
    for (let i = -16; i <= 16; i += 1) {
      const yMm = (i / 16) * 38.8;
      const xMm = geom.forkPocketCenterX + geom.forkParabolaA * yMm * yMm;
      const px = xMm * unitScale;
      const py = yMm * unitScale;
      if (i === -16) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();

    // 5. Square roof lid (盖子: 83.154 x 83.154 mm, team colored)
    const lidX = geom.lidRearX * unitScale;
    const lidY = -geom.lidHalfWidth * unitScale;
    const lidW = (geom.lidFrontX - geom.lidRearX) * unitScale;
    const lidH = geom.lidHalfWidth * 2 * unitScale;
    const lidRadius = Math.max(2, 2.0 * unitScale);

    ctx.fillStyle = TEAM_DARK[tank.team];
    roundRect(ctx, lidX, lidY, lidW, lidH, lidRadius);
    ctx.fill();

    const borderInset = Math.max(1.5, 2.2 * unitScale);
    ctx.fillStyle = TEAM_COLORS[tank.team];
    roundRect(
      ctx,
      lidX + borderInset,
      lidY + borderInset,
      Math.max(2, lidW - borderInset * 2),
      Math.max(2, lidH - borderInset * 2),
      Math.max(1, lidRadius * 0.7)
    );
    ctx.fill();

    // 6. Roof 50x50 mm ArUco marker (DICT_4X4_50 / ID 0) used by PetTank overhead camera
    this.drawRoofArucoMarker(geom.markerCenterX * unitScale, geom.markerEdge * unitScale);

    // 7. Optional debug overlay of the 10 convex SAT physics hitboxes
    if (showHitboxes) {
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.88)';
      ctx.lineWidth = 1.25;
      for (const part of REFERENCE_TANK_CONVEX_PARTS) {
        drawPolygon(
          ctx,
          part.map((pt) => ({ x: pt.x * unitScale, y: pt.y * unitScale }))
        );
        ctx.stroke();
      }
    }

    ctx.restore();
  }

  private drawRoofArucoMarker(centerX: number, edgePx: number): void {
    if (edgePx < 6) {
      return;
    }
    const ctx = this.ctx;
    const pad = Math.max(1, edgePx * 0.06);
    const x0 = centerX - edgePx / 2;
    const y0 = -edgePx / 2;

    // White quiet zone backing
    ctx.fillStyle = '#f8fafc';
    roundRect(ctx, x0 - pad, y0 - pad, edgePx + pad * 2, edgePx + pad * 2, Math.max(1, pad));
    ctx.fill();

    const gridSize = ROOF_ARUCO_BITS.length;
    const cell = edgePx / gridSize;
    ctx.fillStyle = '#0f172a';
    // Row 0 of ROOF_ARUCO_BITS is the top edge facing +localX (toward the fork)
    for (let row = 0; row < gridSize; row += 1) {
      const bits = ROOF_ARUCO_BITS[row];
      const cellX = x0 + (gridSize - 1 - row) * cell;
      for (let col = 0; col < gridSize; col += 1) {
        if (bits[col] === '#') {
          const cellY = y0 + col * cell;
          ctx.fillRect(cellX - 0.15, cellY - 0.15, cell + 0.3, cell + 0.3);
        }
      }
    }
  }

  private drawTrack(
    startX: number,
    centerY: number,
    length: number,
    thickness: number,
    power: number,
    phase: number
  ): void {
    const ctx = this.ctx;
    const patternWidth = Math.max(6, length * 0.114);
    const stripeWidth = Math.max(2.5, patternWidth * 0.44);
    const speed = patternWidth * 0.075;
    const offset = power === 0 ? 0 : positiveModulo(phase * speed * power, patternWidth);

    ctx.fillStyle = '#1f2937';
    roundRect(ctx, startX, centerY - thickness / 2, length, thickness, Math.min(3, thickness * 0.4));
    ctx.fill();

    ctx.save();
    roundRect(ctx, startX, centerY - thickness / 2, length, thickness, Math.min(3, thickness * 0.4));
    ctx.clip();
    ctx.fillStyle = power === 0 ? 'rgba(148, 163, 184, 0.32)' : 'rgba(241, 245, 249, 0.85)';
    for (
      let stripeX = startX - patternWidth + offset;
      stripeX < startX + length + patternWidth;
      stripeX += patternWidth
    ) {
      ctx.fillRect(stripeX, centerY - thickness / 2, stripeWidth, thickness);
    }
    ctx.restore();

    ctx.strokeStyle = 'rgba(15, 23, 42, 0.85)';
    ctx.lineWidth = Math.max(1, thickness * 0.15);
    roundRect(ctx, startX, centerY - thickness / 2, length, thickness, Math.min(3, thickness * 0.4));
    ctx.stroke();
  }

  private drawBall(position: Vec2, radius: number): void {
    const ctx = this.ctx;
    const center = this.toScreen(position);
    const screenRadius = Math.max(2.5, radius * this.transform.scale);
    const gradient = ctx.createRadialGradient(
      center.x - screenRadius * 0.35,
      center.y - screenRadius * 0.35,
      screenRadius * 0.1,
      center.x,
      center.y,
      screenRadius
    );
    gradient.addColorStop(0, '#ffffff');
    gradient.addColorStop(0.5, '#f1f5f9');
    gradient.addColorStop(1, '#94a3b8');
    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.arc(center.x, center.y, screenRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = Math.max(1.2, screenRadius * 0.1);
    ctx.stroke();
  }

  private drawBallTrail(currentFrame: number, ballRadius: number): void {
    const ctx = this.ctx;
    for (let i = 1; i < this.ballTrail.length; i += 1) {
      const previous = this.ballTrail[i - 1];
      const point = this.ballTrail[i];
      if (Math.hypot(point.position.x - previous.position.x, point.position.y - previous.position.y) > 220) {
        continue;
      }
      const age = Math.min(1, (currentFrame - point.frame) / 90);
      const a = this.toScreen(previous.position);
      const b = this.toScreen(point.position);
      ctx.strokeStyle = `rgba(250, 204, 21, ${0.38 * (1 - age)})`;
      ctx.lineWidth = Math.max(1, this.transform.scale * ballRadius * (0.24 - age * 0.12));
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
  }

  private strokeCircle(x: number, y: number, radius: number): void {
    const ctx = this.ctx;
    const center = this.toLocalScreen({ x, y });
    ctx.beginPath();
    ctx.arc(center.x, center.y, radius * this.transform.scale, 0, Math.PI * 2);
    ctx.stroke();
  }

  private strokeBox(x: number, y: number, width: number, height: number): void {
    const ctx = this.ctx;
    const point = this.toLocalScreen({ x, y });
    ctx.strokeRect(point.x, point.y, width * this.transform.scale, height * this.transform.scale);
  }

  private toScreen(point: Vec2): Vec2 {
    return {
      x: this.transform.offsetX + point.x * this.transform.scale,
      y: this.transform.offsetY + point.y * this.transform.scale
    };
  }

  private toLocalScreen(point: Vec2): Vec2 {
    return {
      x: point.x * this.transform.scale,
      y: point.y * this.transform.scale
    };
  }
}

export function makeTransform(
  canvasWidth: number,
  canvasHeight: number,
  config: Readonly<ArenaConfig> = DEFAULT_ARENA_CONFIG
): Transform {
  const padding = Math.max(16, Math.min(canvasWidth, canvasHeight) * 0.04);
  const totalWorldWidth = config.fieldLength + config.leftGoal.depth + config.rightGoal.depth;
  const scale = Math.min(
    Math.max(0.01, (canvasWidth - padding * 2) / totalWorldWidth),
    Math.max(0.01, (canvasHeight - padding * 2) / config.fieldWidth)
  );
  const renderedTotalWidth = totalWorldWidth * scale;
  const renderedFieldHeight = config.fieldWidth * scale;
  return {
    scale,
    offsetX: (canvasWidth - renderedTotalWidth) / 2 + config.leftGoal.depth * scale,
    offsetY: (canvasHeight - renderedFieldHeight) / 2
  };
}

/**
 * Builds a smooth 2D polygon outline of `足球叉` in scaled canvas pixels, matching the
 * top-down orthographic silhouette of `E:\tank\model\claw\soccer_fork_assembly.blend`.
 */
export function buildSoccerForkOutline(unitScale: number): Vec2[] {
  const g = REFERENCE_TANK_GEOMETRY;
  const points: Vec2[] = [];

  // Rear left of solid base block -> left shoulder -> left outer wing tip
  points.push({ x: g.forkBaseRearX * unitScale, y: -g.forkBaseHalfWidth * unitScale });
  points.push({ x: 56.2 * unitScale, y: -g.forkBaseHalfWidth * unitScale });
  points.push({ x: 62.95 * unitScale, y: -33.0 * unitScale });
  points.push({ x: 68.95 * unitScale, y: -39.04 * unitScale });
  points.push({ x: g.forkTipOuterX * unitScale, y: -g.forkHalfWidth * unitScale });
  points.push({ x: g.forkTipFrontX * unitScale, y: -g.forkTipCrestY * unitScale });

  // Parabolic concave ball-cradling front curve from y = -38 to y = +38
  const samples = 18;
  for (let i = -samples; i <= samples; i += 1) {
    const y = (i / samples) * 38.0;
    const x = g.forkPocketCenterX + g.forkParabolaA * y * y;
    points.push({ x: x * unitScale, y: y * unitScale });
  }

  // Right outer wing tip -> right shoulder -> rear right of solid base block
  points.push({ x: g.forkTipFrontX * unitScale, y: g.forkTipCrestY * unitScale });
  points.push({ x: g.forkTipOuterX * unitScale, y: g.forkHalfWidth * unitScale });
  points.push({ x: 68.95 * unitScale, y: 39.04 * unitScale });
  points.push({ x: 62.95 * unitScale, y: 33.0 * unitScale });
  points.push({ x: 56.2 * unitScale, y: g.forkBaseHalfWidth * unitScale });
  points.push({ x: g.forkBaseRearX * unitScale, y: g.forkBaseHalfWidth * unitScale });

  return points;
}

function arenaTransformKey(config: Readonly<ArenaConfig>, w: number, h: number): string {
  return `${Math.round(w)}x${Math.round(h)}:${config.fieldLength}x${config.fieldWidth}:${config.leftGoal.depth}:${config.rightGoal.depth}`;
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number
): void {
  const r = Math.max(0, Math.min(radius, width / 2, height / 2));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

function positiveModulo(value: number, divisor: number): number {
  return ((value % divisor) + divisor) % divisor;
}

function drawPolygon(ctx: CanvasRenderingContext2D, points: readonly Vec2[]): void {
  if (points.length === 0) {
    return;
  }
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let index = 1; index < points.length; index += 1) {
    ctx.lineTo(points[index].x, points[index].y);
  }
  ctx.closePath();
}
