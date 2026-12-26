import {
  Activity,
  createIcons,
  Gauge,
  Pause,
  Play,
  RotateCcw,
  Ruler,
  StepForward,
  Target
} from 'lucide';
import './styles.css';
import { createNeuralStrategy } from './ai/neuralStrategy';
import { traditionalStrategy } from './ai/traditionalStrategy';
import { humanCommandForTeam, HUMAN_CONTROL_SCHEMES } from './game/manualControl';
import { AI_HZ, FIXED_DT, PHYSICS_HZ } from './game/match';
import {
  DEFAULT_ARENA_CONFIG,
  REFERENCE_TANK_GEOMETRY,
  ballDampingForFriction,
  createInitialState,
  resolveArenaConfig,
  type ArenaConfig,
  type Team
} from './game/model';
import { stepGame } from './game/simulation';
import { AiClock, idleCommands, type CommandMap, type Strategy } from './game/strategy';
import { FieldRenderer } from './ui/renderer';

type ControlMode = 'none' | 'idle' | 'traditional' | 'neural' | 'human';
type ControlSelections = Record<Team, ControlMode>;

const idleStrategy: Strategy = {
  name: 'idle',
  decide: idleCommands
};

const MODE_LABELS: Record<ControlMode, string> = {
  none: 'Absent (1v0)',
  idle: 'Parked',
  traditional: 'FSM Baseline',
  neural: 'Neural MPC AI',
  human: 'Human (You)'
};

const MAX_FRAME_STEPS_PER_RENDER = 8;

const HUMAN_CONTROL_KEYS = new Set([
  ' ',
  ...Object.values(HUMAN_CONTROL_SCHEMES).flatMap((scheme) => [
    scheme.forward,
    scheme.backward,
    scheme.left,
    scheme.right
  ])
]);

const app = document.querySelector<HTMLDivElement>('#app');
if (!app) {
  throw new Error('Missing app root');
}

app.innerHTML = `
  <main class="app-shell">
    <header class="topbar">
      <div class="strategy-name red" id="red-name"></div>
      <div class="scoreboard" aria-label="Scoreboard">
        <span class="score red" id="red-score">0</span>
        <span class="clock" id="clock">00:00</span>
        <span class="score blue" id="blue-score">0</span>
      </div>
      <div class="strategy-name blue" id="blue-name"></div>
    </header>
    <section class="workspace">
      <div class="field-stage">
        <canvas id="game-canvas"></canvas>
        <div class="status-strip">
          <span class="chip"><i data-lucide="activity"></i><span id="run-state">Running</span></span>
          <span class="chip"><i data-lucide="ruler"></i><span>Tank ${REFERENCE_TANK_GEOMETRY.totalLength.toFixed(1)}×${REFERENCE_TANK_GEOMETRY.chassisWidth.toFixed(1)} mm</span></span>
          <span class="chip"><i data-lucide="gauge"></i><span>${PHYSICS_HZ} Hz sim</span></span>
          <span class="chip"><i data-lucide="target"></i><span>${AI_HZ} Hz cmd</span></span>
        </div>
      </div>
      <aside class="side-panel">
        <section>
          <h2 class="section-title">Match</h2>
          <div class="button-row">
            <button class="icon-button" id="toggle-run" type="button" title="Pause">
              <i data-lucide="pause"></i>
            </button>
            <button class="icon-button" id="step" type="button" title="Step one frame">
              <i data-lucide="step-forward"></i>
            </button>
            <button class="icon-button" id="reset" type="button" title="Reset">
              <i data-lucide="rotate-ccw"></i>
            </button>
          </div>
          <div class="toggle-row">
            <label class="toggle">
              <span>Ball trail</span>
              <input id="toggle-trails" type="checkbox" checked />
            </label>
            <label class="toggle">
              <span>Fork SAT hitboxes</span>
              <input id="toggle-hitboxes" type="checkbox" />
            </label>
          </div>
        </section>

        <section>
          <h2 class="section-title">Control (5-Action Drive)</h2>
          <div class="control-stack">
            <label class="team-mode">
              <span class="team-label red">Red</span>
              <select class="control-select" id="red-control-mode">
                <option value="human">Human (You)</option>
                <option value="neural">Neural MPC AI</option>
                <option value="traditional">FSM Baseline</option>
                <option value="idle">Parked</option>
                <option value="none">Absent (1v0)</option>
              </select>
            </label>
            <label class="team-mode">
              <span class="team-label blue">Blue</span>
              <select class="control-select" id="blue-control-mode">
                <option value="neural">Neural MPC AI</option>
                <option value="traditional">FSM Baseline</option>
                <option value="human">Human (You)</option>
                <option value="idle">Parked</option>
                <option value="none">Absent (1v0)</option>
              </select>
            </label>
            <div class="manual-keys" aria-label="Human control keys">
              <div class="key-row red">
                <span>Drive</span>
                <span><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> 或 <kbd>↑</kbd><kbd>←</kbd><kbd>↓</kbd><kbd>→</kbd> · <kbd>Space</kbd> 停</span>
              </div>
            </div>
          </div>
        </section>

        <section>
          <h2 class="section-title">Arena &amp; Vehicle (mm)</h2>
          <div class="param-grid">
            <label class="param-field">
              <span>Length (mm)</span>
              <input id="cfg-length" type="number" min="400" max="2400" step="50" value="${DEFAULT_ARENA_CONFIG.fieldLength}" />
            </label>
            <label class="param-field">
              <span>Width (mm)</span>
              <input id="cfg-width" type="number" min="300" max="1800" step="50" value="${DEFAULT_ARENA_CONFIG.fieldWidth}" />
            </label>
            <label class="param-field">
              <span>Goal width (mm)</span>
              <input id="cfg-goal-width" type="number" min="80" max="500" step="10" value="${DEFAULT_ARENA_CONFIG.leftGoal.width}" />
            </label>
            <label class="param-field">
              <span>Goal Y offset (mm)</span>
              <input id="cfg-goal-offset" type="number" min="-400" max="400" step="10" value="0" />
            </label>
            <label class="param-field">
              <span>Ball Ø (mm)</span>
              <input id="cfg-ball-diam" type="number" min="24" max="100" step="2" value="${DEFAULT_ARENA_CONFIG.ballRadius * 2}" />
            </label>
            <label class="param-field" title="15-35: 光滑硬地 · 100-150: 毛绒球场 · 200+: 长绒厚毯">
              <span>Turf drag (mm/s²)</span>
              <input id="cfg-friction" type="number" min="15" max="350" step="10" value="${DEFAULT_ARENA_CONFIG.ballRollingFriction}" />
            </label>
            <label class="param-field">
              <span>Speed (mm/s)</span>
              <input id="cfg-speed" type="number" min="40" max="400" step="10" value="${DEFAULT_ARENA_CONFIG.redVehicle.forwardSpeed}" />
            </label>
            <label class="param-field">
              <span>Turn (rad/s)</span>
              <input id="cfg-turn" type="number" min="0.6" max="5.5" step="0.1" value="${DEFAULT_ARENA_CONFIG.redVehicle.turnRate}" />
            </label>
          </div>
          <button class="wide-button" id="apply-arena" type="button">Apply Arena &amp; Reset</button>
        </section>

        <section>
          <h2 class="section-title">Telemetry</h2>
          <div class="metrics">
            <div class="metric">
              <span class="metric-label">Ball speed</span>
              <span class="metric-value" id="ball-speed">0 mm/s</span>
            </div>
            <div class="metric">
              <span class="metric-label">Arena</span>
              <span class="metric-value" id="arena-size">${DEFAULT_ARENA_CONFIG.fieldLength}×${DEFAULT_ARENA_CONFIG.fieldWidth}</span>
            </div>
            <div class="metric">
              <span class="metric-label">Red motor duty</span>
              <span class="metric-value" id="red-duty">0%</span>
            </div>
            <div class="metric">
              <span class="metric-label">Blue motor duty</span>
              <span class="metric-value" id="blue-duty">0%</span>
            </div>
            <div class="metric">
              <span class="metric-label">Cmd switches</span>
              <span class="metric-value" id="cmd-switches">0 / 0</span>
            </div>
            <div class="metric">
              <span class="metric-label">Tank collisions</span>
              <span class="metric-value" id="tank-collisions">0</span>
            </div>
          </div>
        </section>

        <section class="log" id="event-log" aria-label="Event log"></section>
      </aside>
    </section>
  </main>
`;

createIcons({
  icons: {
    Activity,
    Gauge,
    Pause,
    Play,
    RotateCcw,
    Ruler,
    StepForward,
    Target
  }
});

const canvas = requiredElement<HTMLCanvasElement>('game-canvas');
const renderer = new FieldRenderer(canvas);
const toggleRun = requiredElement<HTMLButtonElement>('toggle-run');
const stepButton = requiredElement<HTMLButtonElement>('step');
const resetButton = requiredElement<HTMLButtonElement>('reset');
const applyArenaButton = requiredElement<HTMLButtonElement>('apply-arena');
const trailsToggle = requiredElement<HTMLInputElement>('toggle-trails');
const hitboxesToggle = requiredElement<HTMLInputElement>('toggle-hitboxes');
const redControlMode = requiredElement<HTMLSelectElement>('red-control-mode');
const blueControlMode = requiredElement<HTMLSelectElement>('blue-control-mode');

const cfgLengthInput = requiredElement<HTMLInputElement>('cfg-length');
const cfgWidthInput = requiredElement<HTMLInputElement>('cfg-width');
const cfgGoalWidthInput = requiredElement<HTMLInputElement>('cfg-goal-width');
const cfgGoalOffsetInput = requiredElement<HTMLInputElement>('cfg-goal-offset');
const cfgBallDiamInput = requiredElement<HTMLInputElement>('cfg-ball-diam');
const cfgFrictionInput = requiredElement<HTMLInputElement>('cfg-friction');
const cfgSpeedInput = requiredElement<HTMLInputElement>('cfg-speed');
const cfgTurnInput = requiredElement<HTMLInputElement>('cfg-turn');

const runState = requiredElement<HTMLSpanElement>('run-state');
const redName = requiredElement<HTMLDivElement>('red-name');
const blueName = requiredElement<HTMLDivElement>('blue-name');
const redScore = requiredElement<HTMLSpanElement>('red-score');
const blueScore = requiredElement<HTMLSpanElement>('blue-score');
const clockLabel = requiredElement<HTMLSpanElement>('clock');
const ballSpeed = requiredElement<HTMLSpanElement>('ball-speed');
const arenaSize = requiredElement<HTMLSpanElement>('arena-size');
const redDuty = requiredElement<HTMLSpanElement>('red-duty');
const blueDuty = requiredElement<HTMLSpanElement>('blue-duty');
const cmdSwitches = requiredElement<HTMLSpanElement>('cmd-switches');
const tankCollisions = requiredElement<HTMLSpanElement>('tank-collisions');
const eventLog = requiredElement<HTMLElement>('event-log');

let controlModes: ControlSelections = { red: 'human', blue: 'neural' };
let currentConfig: ArenaConfig = resolveArenaConfig({
  redPresent: true,
  bluePresent: true
});
let strategies = makeStrategyPair(controlModes);
let state = createInitialState(currentConfig);
let aiClock = new AiClock(strategies.red, strategies.blue, PHYSICS_HZ, AI_HZ);
let commands: CommandMap = {};
const pressedKeys = new Set<string>();
let running = true;
let accumulator = 0;
let lastTimestamp = performance.now();
let lastLoggedGoalFrame = -1;

const resizeObserver = new ResizeObserver(() => {
  renderer.resize(state.config);
  render();
});
resizeObserver.observe(canvas);
window.addEventListener('resize', () => {
  renderer.resize(state.config);
  render();
});

toggleRun.addEventListener('click', () => {
  running = !running;
  setRunButton();
  render();
});

stepButton.addEventListener('click', () => {
  running = false;
  setRunButton();
  advanceFrame();
  render();
});

resetButton.addEventListener('click', () => {
  resetMatch();
});

applyArenaButton.addEventListener('click', () => {
  currentConfig = readArenaInputs();
  syncArenaInputs(currentConfig);
  resetMatch();
  appendLog(
    'Arena',
    `Field ${Math.round(currentConfig.fieldLength)}×${Math.round(currentConfig.fieldWidth)} mm, ` +
      `goal ${Math.round(currentConfig.leftGoal.width)} mm (Y=${Math.round(currentConfig.leftGoal.centerY)}), ` +
      `turf drag ${Math.round(currentConfig.ballRollingFriction)} mm/s², speed ${Math.round(currentConfig.redVehicle.forwardSpeed)} mm/s.`
  );
});

redControlMode.addEventListener('change', () => {
  setControlMode('red', readControlMode(redControlMode));
});

blueControlMode.addEventListener('change', () => {
  setControlMode('blue', readControlMode(blueControlMode));
});

trailsToggle.addEventListener('change', render);
hitboxesToggle.addEventListener('change', render);

window.addEventListener('keydown', (event) => {
  if (isFormControl(event.target)) {
    return;
  }
  const key = event.key.toLowerCase();
  if (!HUMAN_CONTROL_KEYS.has(key)) {
    return;
  }
  pressedKeys.add(key);
  event.preventDefault();
});

window.addEventListener('keyup', (event) => {
  const key = event.key.toLowerCase();
  if (HUMAN_CONTROL_KEYS.has(key)) {
    pressedKeys.delete(key);
    event.preventDefault();
  }
});

window.addEventListener('blur', () => {
  pressedKeys.clear();
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    pressedKeys.clear();
  }
});

syncControlSelects();
setRunButton();
appendLog(
  'Sim-to-Real',
  `3D tank silhouette loaded (${REFERENCE_TANK_GEOMETRY.totalLength.toFixed(1)}×${REFERENCE_TANK_GEOMETRY.chassisWidth.toFixed(1)} mm with parabolic soccer fork).`
);
renderer.resize(state.config);
requestAnimationFrame(loop);

function loop(timestamp: number): void {
  const elapsed = Math.min(0.25, (timestamp - lastTimestamp) / 1000);
  lastTimestamp = timestamp;

  if (running) {
    accumulator += elapsed;
    let steps = 0;
    while (accumulator >= FIXED_DT && steps < MAX_FRAME_STEPS_PER_RENDER) {
      advanceFrame();
      accumulator -= FIXED_DT;
      steps += 1;
    }
    if (accumulator >= FIXED_DT) {
      accumulator = 0;
    }
  } else {
    accumulator = 0;
  }

  render();
  requestAnimationFrame(loop);
}

function advanceFrame(): void {
  const singleHuman = (controlModes.red === 'human') !== (controlModes.blue === 'human');
  commands = {
    ...aiClock.update(state),
    ...(controlModes.red === 'human' ? humanCommandForTeam('red', pressedKeys, singleHuman) : {}),
    ...(controlModes.blue === 'human' ? humanCommandForTeam('blue', pressedKeys, singleHuman) : {})
  };

  stepGame(state, commands, FIXED_DT);

  if (state.lastGoal && state.lastGoal.frame !== lastLoggedGoalFrame) {
    lastLoggedGoalFrame = state.lastGoal.frame;
    appendLog('Goal', `${capitalize(state.lastGoal.team)} scored at ${formatTime(state.time)}.`);
  }
}

function render(): void {
  const redModeName = MODE_LABELS[controlModes.red];
  const blueModeName = MODE_LABELS[controlModes.blue];

  renderer.render(state, {
    redName: redModeName,
    blueName: blueModeName,
    commands,
    showTrails: trailsToggle.checked,
    showHitboxes: hitboxesToggle.checked
  });

  redName.textContent = `Red: ${redModeName}`;
  blueName.textContent = `Blue: ${blueModeName}`;
  redScore.textContent = String(state.score.red);
  blueScore.textContent = String(state.score.blue);
  clockLabel.textContent = formatTime(state.time);
  runState.textContent = running ? 'Running' : 'Paused';
  ballSpeed.textContent = `${Math.round(Math.hypot(state.ball.velocity.x, state.ball.velocity.y))} mm/s`;
  arenaSize.textContent = `${Math.round(state.config.fieldLength)}×${Math.round(state.config.fieldWidth)}`;

  const elapsed = Math.max(FIXED_DT, state.time);
  const redTank = state.tanks.find((t) => t.team === 'red');
  const blueTank = state.tanks.find((t) => t.team === 'blue');
  const redDutyPct = redTank ? Math.min(100, Math.round((redTank.telemetry.activeMotorSeconds / elapsed) * 100)) : 0;
  const blueDutyPct = blueTank ? Math.min(100, Math.round((blueTank.telemetry.activeMotorSeconds / elapsed) * 100)) : 0;
  redDuty.textContent = redTank ? `${redDutyPct}%` : '—';
  blueDuty.textContent = blueTank ? `${blueDutyPct}%` : '—';
  cmdSwitches.textContent = `${redTank?.telemetry.commandSwitches ?? 0} / ${blueTank?.telemetry.commandSwitches ?? 0}`;
  const collisions = redTank?.telemetry.opponentCollisions ?? blueTank?.telemetry.opponentCollisions ?? 0;
  tankCollisions.textContent = String(collisions);
}

function readArenaInputs(): ArenaConfig {
  const fieldLength = Number(cfgLengthInput.value) || DEFAULT_ARENA_CONFIG.fieldLength;
  const fieldWidth = Number(cfgWidthInput.value) || DEFAULT_ARENA_CONFIG.fieldWidth;
  const goalWidth = Number(cfgGoalWidthInput.value) || DEFAULT_ARENA_CONFIG.leftGoal.width;
  const goalOffset = Number(cfgGoalOffsetInput.value) || 0;
  const ballDiam = Number(cfgBallDiamInput.value) || DEFAULT_ARENA_CONFIG.ballRadius * 2;
  const ballRollingFriction =
    Number(cfgFrictionInput.value) || DEFAULT_ARENA_CONFIG.ballRollingFriction;
  const forwardSpeed = Number(cfgSpeedInput.value) || DEFAULT_ARENA_CONFIG.redVehicle.forwardSpeed;
  const turnRate = Number(cfgTurnInput.value) || DEFAULT_ARENA_CONFIG.redVehicle.turnRate;
  const speedRatio = forwardSpeed / DEFAULT_ARENA_CONFIG.redVehicle.forwardSpeed;
  const turnRatio = turnRate / DEFAULT_ARENA_CONFIG.redVehicle.turnRate;

  const centerY = fieldWidth / 2 + goalOffset;
  const vehicle = {
    forwardSpeed,
    reverseSpeed: DEFAULT_ARENA_CONFIG.redVehicle.reverseSpeed * speedRatio,
    turnRate,
    linearAcceleration: DEFAULT_ARENA_CONFIG.redVehicle.linearAcceleration * speedRatio,
    linearDeceleration: DEFAULT_ARENA_CONFIG.redVehicle.linearDeceleration * speedRatio,
    angularAcceleration: DEFAULT_ARENA_CONFIG.redVehicle.angularAcceleration * turnRatio,
    angularDeceleration: DEFAULT_ARENA_CONFIG.redVehicle.angularDeceleration * turnRatio
  };

  return resolveArenaConfig({
    fieldLength,
    fieldWidth,
    leftGoal: { width: goalWidth, centerY },
    rightGoal: { width: goalWidth, centerY },
    ballRadius: ballDiam / 2,
    ballRollingFriction,
    ballDampingPerSecond: ballDampingForFriction(ballRollingFriction),
    redPresent: controlModes.red !== 'none',
    bluePresent: controlModes.blue !== 'none',
    redVehicle: vehicle,
    blueVehicle: vehicle
  });
}

function syncArenaInputs(config: Readonly<ArenaConfig>): void {
  cfgLengthInput.value = String(Math.round(config.fieldLength));
  cfgWidthInput.value = String(Math.round(config.fieldWidth));
  cfgGoalWidthInput.value = String(Math.round(config.leftGoal.width));
  cfgGoalOffsetInput.value = String(Math.round(config.leftGoal.centerY - config.fieldWidth / 2));
  cfgBallDiamInput.value = String(Math.round(config.ballRadius * 2));
  cfgFrictionInput.value = String(Math.round(config.ballRollingFriction));
  cfgSpeedInput.value = String(Math.round(config.redVehicle.forwardSpeed));
  cfgTurnInput.value = String(Number(config.redVehicle.turnRate.toFixed(2)));
}

function resetMatch(): void {
  strategies = makeStrategyPair(controlModes);
  state = createInitialState(currentConfig);
  aiClock = new AiClock(strategies.red, strategies.blue, PHYSICS_HZ, AI_HZ);
  commands = {};
  accumulator = 0;
  lastLoggedGoalFrame = -1;
  renderer.resize(state.config);
  render();
}

function setControlMode(team: Team, mode: ControlMode): void {
  const prevWasNone = controlModes[team] === 'none';
  const nextIsNone = mode === 'none';
  controlModes = { ...controlModes, [team]: mode };
  currentConfig = resolveArenaConfig({
    ...currentConfig,
    redPresent: controlModes.red !== 'none',
    bluePresent: controlModes.blue !== 'none'
  });
  if (prevWasNone !== nextIsNone) {
    resetMatch();
  } else {
    strategies = makeStrategyPair(controlModes);
    aiClock = new AiClock(strategies.red, strategies.blue, PHYSICS_HZ, AI_HZ);
    commands = {};
  }
  syncControlSelects();
  appendLog('Control', `${capitalize(team)} changed to ${MODE_LABELS[mode]}.`);
  render();
}

function makeStrategyPair(modes: ControlSelections): Record<Team, Strategy> {
  return {
    red: strategyForMode(modes.red),
    blue: strategyForMode(modes.blue)
  };
}

function strategyForMode(mode: ControlMode): Strategy {
  if (mode === 'human' || mode === 'idle' || mode === 'none') {
    return idleStrategy;
  }
  if (mode === 'traditional') {
    return traditionalStrategy;
  }
  return createNeuralStrategy();
}

function syncControlSelects(): void {
  redControlMode.value = controlModes.red;
  blueControlMode.value = controlModes.blue;
}

function readControlMode(select: HTMLSelectElement): ControlMode {
  const value = select.value;
  if (
    value === 'none' ||
    value === 'idle' ||
    value === 'traditional' ||
    value === 'neural' ||
    value === 'human'
  ) {
    return value;
  }
  return 'idle';
}

function setRunButton(): void {
  toggleRun.title = running ? 'Pause' : 'Run';
  toggleRun.innerHTML = running ? '<i data-lucide="pause"></i>' : '<i data-lucide="play"></i>';
  createIcons({ icons: { Pause, Play } });
}

function appendLog(title: string, body: string): void {
  const entry = document.createElement('div');
  entry.className = 'log-entry';
  entry.innerHTML = `<strong>${title}</strong><br />${body}`;
  eventLog.prepend(entry);
  while (eventLog.childElementCount > 12) {
    eventLog.lastElementChild?.remove();
  }
}

function requiredElement<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) {
    throw new Error(`Missing #${id}`);
  }
  return element as T;
}

function formatTime(time: number): string {
  const totalSeconds = Math.floor(time);
  const minutes = Math.floor(totalSeconds / 60).toString().padStart(2, '0');
  const seconds = (totalSeconds % 60).toString().padStart(2, '0');
  return `${minutes}:${seconds}`;
}

function capitalize(value: string): string {
  return value.length === 0 ? value : `${value[0].toUpperCase()}${value.slice(1)}`;
}

function isFormControl(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLInputElement ||
    target instanceof HTMLSelectElement ||
    target instanceof HTMLTextAreaElement
  );
}
