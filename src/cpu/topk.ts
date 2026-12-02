import { DType, round } from "../graph/tensor.js";

/**
 * 轴上 Top-K + softmax 的共享数值核。
 *
 * 排序的唯一参考是“原图 softmax 按既有契约计算、逐元素写回声明浮点类型后”
 * 得到的概率：先减最大值，再以 Number 中间值求指数与分母，最后按声明精度舍入。
 * 名次按舍入后的概率降序；概率相同（即使原始 logits 略有差异）取较小的原轴索引。
 */

export interface TopKCandidate {
  /** 选中后的名次，从 0 开始。 */
  rank: number;
  /** 原轴索引，从零起、按整根轴解释。 */
  index: number;
  /** 该位置参与 softmax 的原始 logits。 */
  logit: number;
  /**
   * 交付概率。精确路径下是写回声明类型后的参考概率；
   * 近似路径下是误差限内的中心估计，其名次/索引/门槛判断已经过证书保证。
   */
  probability: number;
  /** 是否达到置信门槛（以同一参考概率为准，等于门槛也算达到）。 */
  meets: boolean;
  /** 近似路径下，交付概率相对参考舍入概率的认证误差上界。 */
  errorBound?: number;
}

export interface TopKLineUsage {
  /** 本行读取的源张量元素数（一次整行收集）。 */
  reads: number;
  /** 实际发生的元素访问单位（用于用量核对，额度按保守全量成本预扣）。 */
  visits: number;
  /** 实际调用 Math.exp 的次数；近似路径被采纳时严格小于轴长。 */
  exps: number;
}

export interface TopKLineResult {
  path: "exact" | "approx";
  candidates: TopKCandidate[];
  usage: TopKLineUsage;
  /** 近似路径最终使用的指数前缀长度。 */
  prefixSize?: number;
  /** 选中项的最大认证概率误差。 */
  maxErrorBound?: number;
}

export interface TopKScratch {
  /** 收集后的本行 logits，长度为轴长。 */
  logits: Float64Array;
  /** 指数/概率工作区，长度为轴长。 */
  work: Float64Array;
}

export function createTopKScratch(width: number): TopKScratch {
  return { logits: new Float64Array(width), work: new Float64Array(width) };
}

/** 一条完整切片的保守额度成本（与 softmax 内核的 width*3 访问约定一致，另计 K 个写出）。 */
export function exactLineCost(width: number, k: number): { visits: number; exps: number; workspaceBytes: number } {
  return { visits: 3 * width + k, exps: width, workspaceBytes: 2 * width * 8 };
}

function rounded(value: number, dtype: DType): number {
  return round(Math.max(0, Math.min(1, value)), dtype);
}

/**
 * 精确参考路径：与 cpu/reference.ts 的 softmax 切片完全同序，
 * 只保留前 K 个位置，不物化整根概率张量。
 * 输入 `logits` 为已按轴跨步收集好的一行。
 */
export function exactTopKLine(logits: Float64Array, dtype: DType, k: number, threshold: number,
  work: Float64Array): TopKLineResult {
  const width = logits.length;
  let max = -Infinity;
  for (let i = 0; i < width; i++) {
    const value = logits[i];
    if (value > max) max = value;
  }
  let total = 0;
  let exps = 0;
  for (let i = 0; i < width; i++) {
    const value = Math.exp(logits[i] - max);
    work[i] = value;
    total += value;
    exps++;
  }
  for (let i = 0; i < width; i++) {
    work[i] = round(work[i] / total, dtype);
  }
  const order = Array.from({ length: width }, (_, i) => i);
  order.sort((a, b) => work[b] - work[a] || a - b);
  const candidates: TopKCandidate[] = [];
  for (let rank = 0; rank < k; rank++) {
    const index = order[rank]!;
    const probability = work[index]!;
    candidates.push({ rank, index, logit: logits[index]!, probability, meets: probability >= threshold });
  }
  return {
    path: "exact",
    candidates,
    usage: { reads: width, visits: 3 * width + k, exps },
  };
}

/** 把跨步源行收集到工作区，返回行内最大值。 */
export function gatherLine(source: ArrayLike<number>, origin: number, stride: number, width: number,
  scratch: TopKScratch): number {
  let max = -Infinity;
  for (let i = 0; i < width; i++) {
    const value = source[origin + i * stride]!;
    scratch.logits[i] = value;
    if (value > max) max = value;
  }
  return max;
}

/**
 * 认证近似路径。
 *
 * 思路：按 logits 降序维护一个指数前缀 E，尾部 T 不逐个调用 exp，
 * 而用尾部最大 logit 给出尾部求和的严格上界 Rhi = |T|·exp(max_T(x-m))。
 * 于是每个概率都落在可计算的区间内；再计入声明浮点类型的舍入与少量浮点保护带。
 * 只有当区间能够唯一确定“按舍入概率降序、同概率取小索引”的前 K 名次、
 * K/K+1 边界以及每个门槛判断，交付概率的误差上界不超过 eps，
 * 并且实际指数调用严格少于精确路径（轴长）时才采纳；
 * 否则返回 `certified: false`，由调用方回退精确路径。
 */
const CERT_GUARD = 1e-12;

export interface FastTopKAttempt extends TopKLineResult {
  certified: boolean;
}

export function certifiedFastTopKLine(scratch: TopKScratch, dtype: DType, k: number, threshold: number,
  eps: number): FastTopKAttempt {
  const logits = scratch.logits;
  const work = scratch.work;
  const width = logits.length;
  let exps = 0;

  let max = -Infinity;
  for (let i = 0; i < width; i++) {
    if (logits[i]! > max) max = logits[i]!;
  }

  // 候选短名单按 logits 降序（单调，等价于未舍入概率序）；logit 相同取小索引。
  const order = Array.from({ length: width }, (_, i) => i);
  order.sort((a, b) => logits[b]! - logits[a]! || a - b);

  let computed = 0;
  let prefixSum = 0;
  let r = Math.min(k, width);

  while (r < width) {
    while (computed < r) {
      const axis = order[computed]!;
      const value = Math.exp(logits[axis]! - max);
      work[axis] = value;
      prefixSum += value;
      exps++;
      computed++;
    }
    const tailGap = logits[order[r]!]! - max;
    const tailTopExp = Math.exp(tailGap);
    exps++; // 尾部上界只需一次指数
    const tailCount = width - r;
    const tailBound = tailCount * tailTopExp;
    const denominatorHigh = prefixSum + tailBound;

    const pLo = new Float64Array(r);
    const pHi = new Float64Array(r);
    const pEst = new Float64Array(r);
    const axisToJ = new Int32Array(width).fill(-1);
    for (let j = 0; j < r; j++) {
      const axis = order[j]!;
      axisToJ[axis] = j;
      const e = work[axis]!;
      const qLow = e / denominatorHigh;
      const qHigh = e / prefixSum;
      const center = (qLow + qHigh) / 2;
      pLo[j] = rounded(qLow - CERT_GUARD, dtype);
      pHi[j] = rounded(qHigh + CERT_GUARD, dtype);
      pEst[j] = rounded(center, dtype);
    }
    const tailHigh = rounded(tailTopExp / prefixSum + CERT_GUARD, dtype);

    const intervalOf = (axis: number): [number, number] => {
      const j = axisToJ[axis]!;
      return j >= 0 ? [pLo[j]!, pHi[j]!] : [0, tailHigh];
    };
    // 参考次序 a 在 b 前：舍入概率严格更大；或区间在同一值相切且索引更小（同概率 tie-break）。
    const certifiedBefore = (a: number, b: number): boolean => {
      const [loA] = intervalOf(a);
      const [, hiB] = intervalOf(b);
      return loA > hiB || (loA === hiB && a < b);
    };

    // 以前缀中心估计提出名次。
    const proposal = Array.from({ length: r }, (_, j) => j);
    proposal.sort((ja, jb) => pEst[jb]! - pEst[ja]! || order[ja]! - order[jb]!);
    const proposed: number[] = proposal.slice(0, k).map(j => order[j]!);
    const inAnswer = new Uint8Array(width);
    for (const axis of proposed) inAnswer[axis] = 1;

    let certified = true;
    // 1) 入选 K 个内部的相邻次序必须被区间唯一确定。
    for (let rank = 0; rank < k - 1 && certified; rank++) {
      if (!certifiedBefore(proposed[rank]!, proposed[rank + 1]!)) certified = false;
    }
    // 2) 第 K 名必须压过所有前缀挑战者。
    if (certified) {
      const last = proposed[k - 1]!;
      for (let j = 0; j < r; j++) {
        const axis = order[j]!;
        if (!inAnswer[axis] && !certifiedBefore(last, axis)) { certified = false; break; }
      }
    }
    // 3) 第 K 名必须压过尾部；尾部区间相同，最小轴索引是 tie-break 下最危险的一个。
    let tailMinIndex = width;
    for (let j = r; j < width; j++) {
      if (order[j]! < tailMinIndex) tailMinIndex = order[j]!;
    }
    if (certified && !certifiedBefore(proposed[k - 1]!, tailMinIndex)) certified = false;

    const candidates: TopKCandidate[] = [];
    let maxErrorBound = 0;
    if (certified) {
      for (let rank = 0; rank < k; rank++) {
        const axis = proposed[rank]!;
        const j = axisToJ[axis]!;
        const [lo, hi] = [pLo[j]!, pHi[j]!];
        const estimate = pEst[j]!;
        const errorBound = Math.max(estimate - lo, hi - estimate);
        if (errorBound > eps + 1e-15) { certified = false; break; }
        const meetsForced = lo >= threshold ? true : hi < threshold ? false : null;
        if (meetsForced === null) { certified = false; break; }
        maxErrorBound = Math.max(maxErrorBound, errorBound);
        candidates.push({
          rank, index: axis, logit: logits[axis]!, probability: estimate,
          meets: meetsForced, errorBound,
        });
      }
    }

    // 只有确实减少指数计算时才交付近似结果。
    if (certified && exps < width) {
      return {
        certified: true, path: "approx", candidates,
        usage: { reads: width, visits: 2 * width + r + k, exps },
        prefixSize: r, maxErrorBound,
      };
    }

    // 扩大指数前缀，收紧区间后重试。
    if (r >= width - 1) break;
    r = Math.min(width - 1, r + Math.max(1, Math.ceil(r / 2)));
  }

  return {
    certified: false, path: "exact", candidates: [],
    usage: { reads: width, visits: 3 * width + k, exps },
  };
}

/**
 * 处理一行：误差限内可可靠近似且确实减少指数时走认证快速路径，
 * 否则回退与参考完全一致的精确路径。
 */
export function processTopKLine(source: ArrayLike<number>, origin: number, stride: number, width: number,
  dtype: DType, k: number, threshold: number, toleranceAbsolute: number,
  scratch: TopKScratch, allowApprox: boolean): TopKLineResult {
  gatherLine(source, origin, stride, width, scratch);
  if (allowApprox && toleranceAbsolute > 0) {
    const fast = certifiedFastTopKLine(scratch, dtype, k, threshold, toleranceAbsolute);
    if (fast.certified) {
      return {
        path: "approx", candidates: fast.candidates, usage: fast.usage,
        prefixSize: fast.prefixSize, maxErrorBound: fast.maxErrorBound,
      };
    }
  }
  return exactTopKLine(scratch.logits, dtype, k, threshold, scratch.work);
}

/** 便于按领域名称导入的别名。 */
export const softmaxTopKLine = exactTopKLine;
export const topKSoftmaxLine = processTopKLine;
