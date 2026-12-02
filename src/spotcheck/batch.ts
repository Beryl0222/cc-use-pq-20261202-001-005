import { exactLineCost, processTopKLine, TopKCandidate } from "../cpu/topk.js";
import { axisLayout } from "../cpu/layout.js";
import { DType } from "../graph/tensor.js";
import { demand, WorkbenchError } from "../graph/wire.js";

export interface SpotLimits {
  /** 元素访问单位额度（按每条切片的保守全量成本预扣）。 */
  maxVisits: number;
  /** 指数计算次数额度。 */
  maxExps: number;
  /** 流式工作区字节额度（只计 O(轴长) 的行缓冲，绝不物化整根概率张量）。 */
  maxWorkspaceBytes: number;
}

export const DEFAULT_SPOT_LIMITS: SpotLimits = {
  maxVisits: 50_000_000,
  maxExps: 50_000_000,
  maxWorkspaceBytes: 256 * 2 ** 20,
};

/** 独立参考路径沿用小图范围：最多 50 万轴元素、200 万访问单位。 */
export const SPOT_REFERENCE_MAX_ELEMENTS = 500_000;
export const SPOT_REFERENCE_MAX_VISITS = 2_000_000;

export type SpotSliceStatus = "confirmed" | "pending";
export type SpotPendingReason = "quota";
export type SpotPath = "exact" | "approx" | null;

export interface SpotSliceUsage {
  reads: number;
  visits: number;
  exps: number;
  chargedVisits: number;
  chargedExps: number;
  workspaceBytes: number;
}

export interface SpotSliceResult {
  /** 切片序号：沿其余所有轴展开的整根线编号（outer*inner 中的行号）。 */
  slice: number;
  /** 该切片在“非 softmax 轴”上的坐标，按原轴顺序排列。 */
  coordinates: number[];
  priority: boolean;
  status: SpotSliceStatus;
  reason: SpotPendingReason | null;
  path: SpotPath;
  /** 已确认切片的前 K 候选（名次序）；待核切片为空，不得被下游当作已确认。 */
  candidates: TopKCandidate[];
  /** 名次序的原轴索引别名，等价于 candidates.map(c => c.index)。 */
  indices: number[];
  /** 名次序的交付概率别名，等价于 candidates.map(c => c.probability)。 */
  probabilities: number[];
  /** 榜首候选是否达到门槛；待核切片为 null。 */
  topPassed: boolean | null;
  usage: SpotSliceUsage;
  errorBoundMax: number | null;
}

export interface SpotUsage {
  requestedSlices: number;
  confirmedSlices: number;
  pendingSlices: number;
  prioritySlices: number;
  priorityConfirmed: number;
  exactSlices: number;
  approxSlices: number;
  elementReads: number;
  visits: number;
  /** visits 的别名，便于质检流程按常用字段名读取实际访问量。 */
  visitCount: number;
  exps: number;
  /** exps 的别名：实际指数计算次数。 */
  expCount: number;
  exactExpsIfAllExact: number;
  reducedExps: number;
  scratchBytes: number;
  resultBytes: number;
  quotaCharged: { bytes: number; visits: number; exps: number };
  quotaRemaining: { bytes: number; visits: number; exps: number };
  reservedPriority: { visits: number; exps: number };
}

export interface SpotBatchResult {
  dtype: DType;
  axis: number;
  axisRaw: number;
  k: number;
  width: number;
  outer: number;
  inner: number;
  lineCount: number;
  threshold: number;
  toleranceAbsolute: number;
  mode: "auto" | "exact";
  reference: boolean;
  limits: SpotLimits;
  requestedSlices: number[];
  priority: number[];
  slices: SpotSliceResult[];
  pendingSlices: number[];
  deliverableSlices: number[];
  status: "complete" | "partial";
  quotaExhausted: boolean;
  usage: SpotUsage;
}

export interface SpotBatchOptions {
  threshold: number;
  toleranceAbsolute: number;
  mode?: "auto" | "exact";
  priority: number[];
  requestedSlices: number[];
  limits: SpotLimits;
  /** 独立参考路径：全部精确、不受批次额度截断（调用方先做小图范围校验）。 */
  reference?: boolean;
}

function coordinatesOf(slice: number, shape: readonly number[], axis: number, inner: number): number[] {
  const before = Math.floor(slice / inner);
  const after = slice % inner;
  const coords: number[] = [];
  const prefix = shape.slice(0, axis);
  const prefixCoords = new Array<number>(prefix.length);
  let q = before;
  for (let i = prefix.length - 1; i >= 0; i--) {
    prefixCoords[i] = q % prefix[i]!;
    q = Math.floor(q / prefix[i]!);
  }
  coords.push(...prefixCoords);
  const suffix = shape.slice(axis + 1);
  const suffixCoords = new Array<number>(suffix.length);
  q = after;
  for (let i = suffix.length - 1; i >= 0; i--) {
    suffixCoords[i] = q % suffix[i]!;
    q = Math.floor(q / suffix[i]!);
  }
  coords.push(...suffixCoords);
  return coords;
}

function pendingSlice(slice: number, coordinates: number[], priority: boolean,
  workspaceBytes: number): SpotSliceResult {
  return {
    slice, coordinates, priority, status: "pending", reason: "quota", path: null,
    candidates: [], indices: [], probabilities: [], topPassed: null,
    usage: { reads: 0, visits: 0, exps: 0, chargedVisits: 0, chargedExps: 0, workspaceBytes },
    errorBoundMax: null,
  };
}

/**
 * 一次抽查办理：优先切片先按完整精确路径核对，并在额度中预先留出全部成本；
 * 其余切片按轴序号先后，在剩余额度内处理，误差限内可认证时使用减少指数的近似路径；
 * 额度不足或无法可靠认证的切片留为 pending，不交付候选。
 */
export function runSpotBatch(source: ArrayLike<number>, shape: readonly number[], axisRaw: number,
  k: number, dtype: DType, options: SpotBatchOptions): SpotBatchResult {
  const layout = axisLayout(shape, axisRaw);
  const axis = axisRaw < 0 ? shape.length + axisRaw : axisRaw;
  const { outer, width, inner } = layout;
  const lineCount = outer * inner;
  demand(Number.isSafeInteger(k) && k >= 1 && k <= width, "SHAPE",
    `TopK 的 K=${k} 必须是 1 到绑定轴长 ${width} 之间的整数`);
  const cost = exactLineCost(width, k);
  const scratchBytes = cost.workspaceBytes;
  const reference = options.reference === true;
  const mode = options.mode ?? "auto";

  const requested = [...new Set(options.requestedSlices)].sort((a, b) => a - b);
  for (const slice of requested) {
    if (!Number.isSafeInteger(slice) || slice < 0 || slice >= lineCount) {
      throw new WorkbenchError("FORMAT", `切片序号 ${slice} 超出 0..${lineCount - 1}`);
    }
  }
  const priority = [...new Set(options.priority)].sort((a, b) => a - b);
  const requestedSet = new Set(requested);
  for (const slice of priority) {
    if (!requestedSet.has(slice)) {
      throw new WorkbenchError("FORMAT", `优先切片 ${slice} 不在本次办理的切片集合中`);
    }
  }
  const prioritySet = new Set(priority);

  const limits = options.limits;
  const charged = { bytes: scratchBytes, visits: 0, exps: 0 };
  const remaining = { bytes: limits.maxWorkspaceBytes - scratchBytes, visits: limits.maxVisits, exps: limits.maxExps };
  if (remaining.bytes < 0 && !reference) {
    throw new WorkbenchError("BUDGET",
      `TopK 流式工作区需要 ${scratchBytes} 字节，工作区额度仅 ${limits.maxWorkspaceBytes} 字节`,
      { requiredBytes: scratchBytes, budgetBytes: limits.maxWorkspaceBytes });
  }

  // 为当班必须先确认的优先切片预留完整核对成本，较早遇到的低优先切片不能动用这部分额度。
  const reservedPriority = { visits: priority.length * cost.visits, exps: priority.length * cost.exps };
  if (!reference) {
    if (charged.visits + reservedPriority.visits > limits.maxVisits
      || charged.exps + reservedPriority.exps > limits.maxExps) {
      throw new WorkbenchError("BUDGET",
        `优先切片完整核对需要 ${reservedPriority.visits} 访问单位、${reservedPriority.exps} 次指数，超过办理额度`,
        {
          prioritySlices: priority.length,
          required: { visits: reservedPriority.visits, exps: reservedPriority.exps, bytes: scratchBytes },
          quota: limits,
        });
    }
    charged.visits += reservedPriority.visits;
    charged.exps += reservedPriority.exps;
    remaining.visits -= reservedPriority.visits;
    remaining.exps -= reservedPriority.exps;
  }

  const scratch = {
    logits: new Float64Array(width),
    work: new Float64Array(width),
  };
  const results = new Map<number, SpotSliceResult>();
  let quotaExhausted = false;

  const runLine = (slice: number, isPriority: boolean): SpotSliceResult => {
    const coordinates = coordinatesOf(slice, shape, axis, inner);
    const before = Math.floor(slice / inner);
    const after = slice % inner;
    const origin = before * width * inner + after;
    const allowApprox = !reference && mode === "auto" && options.toleranceAbsolute > 0 && !isPriority;
    const line = processTopKLine(
      source, origin, inner, width, dtype, k, options.threshold,
      options.toleranceAbsolute, scratch, allowApprox,
    );
    const chargedVisits = cost.visits;
    const chargedExps = cost.exps;
    const errorBoundMax = line.maxErrorBound === undefined
      ? null
      : line.candidates.reduce((max, candidate) => Math.max(max, candidate.errorBound ?? 0), 0);
    return {
      slice, coordinates, priority: isPriority, status: "confirmed", reason: null, path: line.path,
      candidates: line.candidates,
      indices: line.candidates.map(candidate => candidate.index),
      probabilities: line.candidates.map(candidate => candidate.probability),
      topPassed: line.candidates[0]?.meets ?? null,
      usage: {
        reads: line.usage.reads, visits: line.usage.visits, exps: line.usage.exps,
        chargedVisits, chargedExps, workspaceBytes: scratchBytes,
      },
      errorBoundMax,
    };
  };

  // 优先切片先办理（即使其轴序号更靠后），全部走完整精确核对。
  for (const slice of priority) {
    results.set(slice, runLine(slice, true));
  }

  // 其余切片按轴序号先后，在剩余额度内办理。
  const lowSlices = requested.filter(slice => !prioritySet.has(slice));
  let stopped = false;
  for (const slice of lowSlices) {
    if (stopped) {
      results.set(slice, pendingSlice(slice, coordinatesOf(slice, shape, axis, inner), false, scratchBytes));
      continue;
    }
    if (!reference && (remaining.visits < cost.visits || remaining.exps < cost.exps)) {
      quotaExhausted = true;
      stopped = true;
      results.set(slice, pendingSlice(slice, coordinatesOf(slice, shape, axis, inner), false, scratchBytes));
      continue;
    }
    if (!reference) {
      charged.visits += cost.visits;
      charged.exps += cost.exps;
      remaining.visits -= cost.visits;
      remaining.exps -= cost.exps;
    }
    results.set(slice, runLine(slice, false));
  }

  const slices = requested.map(slice => results.get(slice)!);
  const confirmed = slices.filter(item => item.status === "confirmed");
  const pending = slices.filter(item => item.status === "pending");
  const deliverableSlices = confirmed.map(item => item.slice);
  const pendingSlices = pending.map(item => item.slice);
  const priorityConfirmed = confirmed.filter(item => item.priority).length;
  const exactSlices = confirmed.filter(item => item.path === "exact").length;
  const approxSlices = confirmed.filter(item => item.path === "approx").length;
  const elementReads = confirmed.reduce((sum, item) => sum + item.usage.reads, 0);
  const visits = confirmed.reduce((sum, item) => sum + item.usage.visits, 0);
  const exps = confirmed.reduce((sum, item) => sum + item.usage.exps, 0);
  const exactExpsIfAllExact = confirmed.length * width;
  const resultBytes = confirmed.length * k * 24;

  return {
    dtype, axis, axisRaw, k, width, outer, inner, lineCount,
    threshold: options.threshold,
    toleranceAbsolute: options.toleranceAbsolute,
    mode, reference, limits,
    requestedSlices: requested, priority,
    slices, pendingSlices, deliverableSlices,
    status: pending.length > 0 ? "partial" : "complete",
    quotaExhausted,
    usage: {
      requestedSlices: requested.length,
      confirmedSlices: confirmed.length,
      pendingSlices: pending.length,
      prioritySlices: priority.length,
      priorityConfirmed,
      exactSlices, approxSlices,
      elementReads, visits, visitCount: visits, exps, expCount: exps,
      exactExpsIfAllExact,
      reducedExps: Math.max(0, exactExpsIfAllExact - exps),
      scratchBytes, resultBytes,
      quotaCharged: { ...charged },
      quotaRemaining: { bytes: remaining.bytes, visits: remaining.visits, exps: remaining.exps },
      reservedPriority: { ...reservedPriority },
    },
  };
}
