import { OBSERVATION_INPUT_COUNT } from './observation';

/**
 * 6 High-Level Macro Tactical Intents output by the Tier-1 Hierarchical RL Commander:
 * - 0 DIRECT_STRIKE:      Carry/shoot along widest open goal-mouth ray
 * - 1 FLANK_LEFT:         Bypass blocker via Attacking-Left wing (-attackSign * Y) & cut into corner
 * - 2 FLANK_RIGHT:        Bypass blocker via Attacking-Right wing (+attackSign * Y) & cut into corner
 * - 3 PRY_LEFT:           90-deg lateral shear hook toward Attacking-Left to break a fork clinch
 * - 4 PRY_RIGHT:          90-deg lateral shear hook toward Attacking-Right to break a fork clinch
 * - 5 GOALSIDE_INTERCEPT: Goal-side shot-line block & counter-tackle when opponent threatens goal
 */
export const TACTIC_DIRECT_STRIKE = 0;
export const TACTIC_FLANK_LEFT = 1;
export const TACTIC_FLANK_RIGHT = 2;
export const TACTIC_PRY_LEFT = 3;
export const TACTIC_PRY_RIGHT = 4;
export const TACTIC_GOALSIDE_INTERCEPT = 5;
export const TACTICAL_ACTION_COUNT = 6;

export const POLICY_INPUT_COUNT = OBSERVATION_INPUT_COUNT;
export const POLICY_HIDDEN_LAYER_SIZES = [128, 128] as const;
export const POLICY_OUTPUT_COUNT = TACTICAL_ACTION_COUNT;
const INV_SQRT2 = Math.SQRT1_2;

export const POLICY_LAYER_SIZES = [
  POLICY_INPUT_COUNT,
  ...POLICY_HIDDEN_LAYER_SIZES,
  POLICY_OUTPUT_COUNT
] as const;

export const POLICY_WEIGHT_COUNT = layerWeightCount(POLICY_LAYER_SIZES);

export type PolicyWeights = readonly number[];

export function createPolicyWeights(seed = 1): number[] {
  const random = createSeededRandom(seed);
  const weights: number[] = [];
  for (let layer = 0; layer < POLICY_LAYER_SIZES.length - 1; layer += 1) {
    const fanIn = POLICY_LAYER_SIZES[layer];
    const fanOut = POLICY_LAYER_SIZES[layer + 1];
    const scale = Math.sqrt(2 / (fanIn + fanOut)) * 0.35;
    for (let outIdx = 0; outIdx < fanOut; outIdx += 1) {
      for (let inIdx = 0; inIdx < fanIn; inIdx += 1) {
        weights.push((random() * 2 - 1) * scale);
      }
      weights.push(0);
    }
  }
  return weights;
}

/**
 * Residual 2-block Tactical MLP (`64 -> 128 -> 128 (+skip h1) -> 6 macro-tactical logits`):
 * - h1 = tanh(W1 * x + b1)
 * - h2 = (h1 + tanh(W2 * h1 + b2)) / sqrt(2)
 * - logits = W3 * h2 + b3
 */
export function evaluatePolicy(inputs: readonly number[], weights: PolicyWeights): number[] {
  if (inputs.length !== POLICY_INPUT_COUNT) {
    throw new Error(`Expected ${POLICY_INPUT_COUNT} policy inputs, received ${inputs.length}`);
  }
  if (weights.length !== POLICY_WEIGHT_COUNT) {
    throw new Error(`Expected ${POLICY_WEIGHT_COUNT} policy weights, received ${weights.length}`);
  }

  const hDim = POLICY_HIDDEN_LAYER_SIZES[0];
  const h1 = new Array<number>(hDim);
  let offset = 0;

  for (let o = 0; o < hDim; o += 1) {
    let sum = weights[offset + POLICY_INPUT_COUNT];
    for (let i = 0; i < POLICY_INPUT_COUNT; i += 1) {
      sum += inputs[i] * weights[offset + i];
    }
    h1[o] = Math.tanh(sum);
    offset += POLICY_INPUT_COUNT + 1;
  }

  const h2 = new Array<number>(hDim);
  for (let o = 0; o < hDim; o += 1) {
    let sum = weights[offset + hDim];
    for (let i = 0; i < hDim; i += 1) {
      sum += h1[i] * weights[offset + i];
    }
    h2[o] = (h1[o] + Math.tanh(sum)) * INV_SQRT2;
    offset += hDim + 1;
  }

  const logits = new Array<number>(POLICY_OUTPUT_COUNT);
  for (let o = 0; o < POLICY_OUTPUT_COUNT; o += 1) {
    let sum = weights[offset + hDim];
    for (let i = 0; i < hDim; i += 1) {
      sum += h2[i] * weights[offset + i];
    }
    logits[o] = sum;
    offset += hDim + 1;
  }

  return logits;
}

export function policyArgmax(logits: readonly number[]): number {
  if (logits.length !== POLICY_OUTPUT_COUNT) {
    throw new Error(`Expected ${POLICY_OUTPUT_COUNT} policy logits, received ${logits.length}`);
  }
  let bestIndex = 0;
  let bestScore = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < logits.length; index += 1) {
    if (logits[index] > bestScore) {
      bestScore = logits[index];
      bestIndex = index;
    }
  }
  return bestIndex;
}

export function policyProbabilities(logits: readonly number[]): number[] {
  if (logits.length !== POLICY_OUTPUT_COUNT) {
    throw new Error(`Expected ${POLICY_OUTPUT_COUNT} policy logits, received ${logits.length}`);
  }
  const max = Math.max(...logits);
  const exps = logits.map((value) => Math.exp(value - max));
  const sum = exps.reduce((total, value) => total + value, 0) || 1;
  return exps.map((value) => value / sum);
}

function layerWeightCount(sizes: readonly number[]): number {
  let count = 0;
  for (let index = 0; index < sizes.length - 1; index += 1) {
    count += sizes[index + 1] * (sizes[index] + 1);
  }
  return count;
}

function createSeededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}
