import { performance } from "node:perf_hooks";
import { isTopKOp, Graph, Node } from "../graph/contract.js";
import { bindGraph, BoundGraph } from "../graph/bind.js";
import { TensorLiteral } from "../graph/tensor.js";
import { array, demand, finite, identifier, integer, object, WorkbenchError } from "../graph/wire.js";
import { digestId } from "../ledger/digest.js";
import { InputRevision } from "../ledger/evidence.js";
import { MAX_BYTES, MAX_VISITS, Plan } from "../planning/plan.js";
import { axisLayout } from "../cpu/layout.js";
import {
  DEFAULT_SPOT_LIMITS, runSpotBatch, SPOT_REFERENCE_MAX_ELEMENTS, SPOT_REFERENCE_MAX_VISITS,
  SpotBatchResult, SpotLimits,
} from "./batch.js";
import { SpotCheckEvidence } from "./evidence.js";
import { materializeValue, PrefixMaterialization } from "./prefix.js";
import { exactLineCost } from "../cpu/topk.js";

export type TopKNode = Extract<Node, { k: number }>;

export interface SpotHost {
  getInput(id: unknown): InputRevision;
  getGraph(value: unknown): { graph: Graph; graphHash: string };
  getPlan(id: unknown): Omit<Plan, "id">;
  saveSpotCheck(value: SpotCheckEvidence): { id: string; value: SpotCheckEvidence };
  getSpotCheckRecord(id: string): SpotCheckEvidence;
}

interface ParsedSpotRequest {
  inputId: string;
  node?: string;
  planId?: string;
  threshold: number;
  toleranceAbsolute: number;
  mode: "auto" | "exact";
  priorityRefs: unknown[];
  sliceRefs?: unknown[];
  limits: SpotLimits;
  config?: unknown;
  previousId?: string;
}

function pick(raw: Record<string, unknown>, ...keys: string[]): unknown {
  for (const key of keys) {
    if (Object.hasOwn(raw, key) && raw[key] !== undefined) return raw[key];
  }
  return undefined;
}

function firstPresent(...values: unknown[]): unknown {
  return values.find(value => value !== undefined);
}

function readOptionalIdentifier(value: unknown, path: string): string | undefined {
  if (value === undefined || value === null) return undefined;
  return identifier(value, path);
}

function readThreshold(root: Record<string, unknown>): number {
  const value = pick(root, "threshold", "confidenceThreshold", "confidence", "minProbability", "minConfidence", "cutoff");
  if (value === undefined) return 0;
  const number = finite(value, "threshold");
  demand(number >= 0 && number <= 1, "FORMAT", "置信门槛应为 0 到 1 之间的概率");
  return number;
}

function readTolerance(root: Record<string, unknown>): number {
  const value = pick(root, "tolerance", "errorTolerance", "probabilityTolerance", "epsilon", "eps", "tol");
  if (value === undefined) return 0;
  if (typeof value === "number") {
    const number = finite(value, "tolerance");
    demand(number >= 0 && number <= 1, "FORMAT", "概率误差限应为 0 到 1 之间的非负数");
    return number;
  }
  if (value !== null && typeof value === "object" && !Array.isArray(value)) {
    const record = value as Record<string, unknown>;
    const absolute = pick(record, "absolute", "abs", "error");
    if (absolute === undefined) return 0;
    const number = finite(absolute, "tolerance.absolute");
    demand(number >= 0 && number <= 1, "FORMAT", "概率误差限应为 0 到 1 之间的非负数");
    return number;
  }
  throw new WorkbenchError("FORMAT", "tolerance 应为非负数字或 {absolute} 对象");
}

function readLimits(root: Record<string, unknown>): SpotLimits {
  const quotaRaw = pick(root, "quota", "limits", "limit", "budget");
  const quota = quotaRaw !== undefined && quotaRaw !== null && typeof quotaRaw === "object" && !Array.isArray(quotaRaw)
    ? quotaRaw as Record<string, unknown>
    : {};
  const maxVisits = firstPresent(
    pick(quota, "maxVisits", "visits", "maxAccess", "accessUnits", "maxElementAccesses"),
    pick(root, "maxVisits", "maxAccess", "maxAccesses", "visits"),
  );
  const maxExps = firstPresent(
    pick(quota, "maxExps", "exps", "maxExponentials", "exponentials"),
    pick(root, "maxExps", "maxExponentials", "exps"),
  );
  const maxWorkspaceBytes = firstPresent(
    pick(quota, "maxWorkspaceBytes", "workspaceBytes", "maxBytes", "bytes", "budgetBytes"),
    pick(root, "maxWorkspaceBytes", "workspaceBytes", "maxBytes", "budgetBytes"),
  );
  return {
    maxVisits: maxVisits === undefined ? DEFAULT_SPOT_LIMITS.maxVisits
      : integer(maxVisits, "quota.maxVisits", 1, MAX_VISITS),
    maxExps: maxExps === undefined ? DEFAULT_SPOT_LIMITS.maxExps
      : integer(maxExps, "quota.maxExps", 1, MAX_VISITS),
    maxWorkspaceBytes: maxWorkspaceBytes === undefined ? DEFAULT_SPOT_LIMITS.maxWorkspaceBytes
      : integer(maxWorkspaceBytes, "quota.maxWorkspaceBytes", 1, MAX_BYTES),
  };
}

function readMode(root: Record<string, unknown>): "auto" | "exact" {
  if (root.forceExact === true || root.exact === true || root.full === true) return "exact";
  const value = pick(root, "mode", "precision", "path", "compute");
  if (value === undefined) return "auto";
  demand(typeof value === "string", "FORMAT", "mode 应为字符串");
  const mode = value.toLowerCase();
  if (mode === "exact" || mode === "full" || mode === "reference") return "exact";
  if (mode === "auto" || mode === "approx" || mode === "fast" || mode === "certified") return "auto";
  throw new WorkbenchError("FORMAT", `未知办理模式 ${value}，支持 auto 或 exact`);
}

function readRefList(root: Record<string, unknown>, keys: string[], path: string): unknown[] | undefined {
  const value = pick(root, ...keys);
  if (value === undefined) return undefined;
  return array(value, path, 1_048_576);
}

export function readSpotRequest(raw: unknown): ParsedSpotRequest {
  const root = object(raw, "spot-check");
  const inputIdRaw = pick(root, "inputId", "input");
  demand(inputIdRaw !== undefined, "FORMAT", "spot-check 请求需要 inputId");
  const inputId = digestId(inputIdRaw, "inputId");
  const planIdRaw = pick(root, "planId");
  const planId = planIdRaw === undefined || planIdRaw === null
    ? undefined
    : digestId(planIdRaw, "planId");
  return {
    inputId,
    node: readOptionalIdentifier(pick(root, "node", "nodeId", "topkNode"), "node"),
    planId,
    threshold: readThreshold(root),
    toleranceAbsolute: readTolerance(root),
    mode: readMode(root),
    priorityRefs: readRefList(root,
      ["priority", "prioritySlices", "priorityList", "priorityCoordinates", "priorities", "mustConfirm", "urgent"],
      "priority") ?? [],
    sliceRefs: readRefList(root,
      ["slices", "sliceIds", "sliceIndices", "targetSlices", "targets", "lines"], "slices"),
    limits: readLimits(root),
    config: pick(root, "config"),
    previousId: typeof root.previousId === "string" ? root.previousId : undefined,
  };
}

function coordinatesToSlice(coords: number[], shape: readonly number[], axis: number, inner: number): number {
  const prefixDims = shape.slice(0, axis);
  const suffixDims = shape.slice(axis + 1);
  demand(coords.length === prefixDims.length + suffixDims.length, "FORMAT",
    `切片坐标应有 ${prefixDims.length + suffixDims.length} 个非轴坐标，实际为 ${coords.length}`);
  let before = 0;
  for (let i = 0; i < prefixDims.length; i++) {
    const coordinate = coords[i]!;
    const dim = prefixDims[i]!;
    demand(Number.isSafeInteger(coordinate) && coordinate >= 0 && coordinate < dim, "FORMAT",
      `切片坐标 ${coordinate} 超出轴长度 ${dim}`);
    before = before * dim + coordinate;
  }
  let after = 0;
  for (let i = 0; i < suffixDims.length; i++) {
    const coordinate = coords[prefixDims.length + i]!;
    const dim = suffixDims[i]!;
    demand(Number.isSafeInteger(coordinate) && coordinate >= 0 && coordinate < dim, "FORMAT",
      `切片坐标 ${coordinate} 超出轴长度 ${dim}`);
    after = after * dim + coordinate;
  }
  return before * inner + after;
}

function normalizeSliceRef(ref: unknown, shape: readonly number[], axis: number, inner: number,
  lineCount: number, path: string): number {
  if (typeof ref === "number") {
    return integer(ref, path, 0, lineCount - 1);
  }
  if (Array.isArray(ref)) {
    const coords = array(ref, path, 6).map(entry => integer(entry, path, 0, 1_048_576));
    return coordinatesToSlice(coords, shape, axis, inner);
  }
  if (ref !== null && typeof ref === "object") {
    const record = ref as Record<string, unknown>;
    const ordinal = pick(record, "slice", "index", "id");
    if (ordinal !== undefined) return integer(ordinal, `${path}.slice`, 0, lineCount - 1);
    const coordinates = pick(record, "coordinates", "coords", "position");
    if (coordinates !== undefined) {
      const coords = array(coordinates, `${path}.coordinates`, 6)
        .map(entry => integer(entry, `${path}.coordinates`, 0, 1_048_576));
      return coordinatesToSlice(coords, shape, axis, inner);
    }
  }
  throw new WorkbenchError("FORMAT", `${path} 应为切片序号、坐标数组或 {slice|coordinates}`);
}

function refsToOrdinals(refs: unknown[] | undefined, shape: readonly number[], axis: number, inner: number,
  lineCount: number, path: string): number[] {
  if (refs === undefined) return Array.from({ length: lineCount }, (_, index) => index);
  return refs.map((ref, index) => normalizeSliceRef(ref, shape, axis, inner, lineCount, `${path}[${index}]`));
}

interface ResolvedSpot {
  graph: Graph;
  graphHash: string;
  bound: BoundGraph;
  node: TopKNode;
  logits: TensorLiteral;
  upstream?: PrefixMaterialization;
}

function resolveSpot(host: SpotHost, req: ParsedSpotRequest): ResolvedSpot {
  const revision = host.getInput(req.inputId);
  const version = host.getGraph(revision.graph);
  const bound = bindGraph(version.graph, revision.feed);
  const topNodes = bound.nodes
    .map(boundNode => boundNode.node)
    .filter((node): node is TopKNode => isTopKOp(node.op));
  let node: TopKNode;
  if (req.node !== undefined) {
    const found = topNodes.find(candidate => candidate.id === req.node);
    demand(found !== undefined, "GRAPH", `图 ${version.graph.id} 中没有 TopK 节点 ${req.node}`);
    node = found;
  } else if (topNodes.length === 1) {
    node = topNodes[0]!;
  } else if (topNodes.length === 0) {
    throw new WorkbenchError("GRAPH", `图 ${version.graph.id} 没有声明 topk 节点，无法办理抽查`);
  } else {
    throw new WorkbenchError("GRAPH",
      `图 ${version.graph.id} 声明了 ${topNodes.length} 个 TopK 节点，请在请求中用 node 指定`);
  }
  if (req.planId !== undefined) {
    const plan = host.getPlan(req.planId);
    demand(plan.graphHash === version.graphHash, "PLAN_MISMATCH", "计划与输入所属的图版本不同");
  }
  const upstream = materializeValue(bound, node.args[0], req.config);
  const logits = upstream.tensor;
  const inputSpec = bound.specs.get(node.args[0]!);
  demand(inputSpec !== undefined && inputSpec.dtype === logits.dtype
    && inputSpec.shape.length === logits.shape.length
    && inputSpec.shape.every((dim, i) => dim === logits.shape[i]),
  "PLAN", `TopK 节点 ${node.id} 的输入张量合同与绑定结果不符`);
  return { graph: version.graph, graphHash: version.graphHash, bound, node, logits, upstream };
}

function buildEvidence(req: ParsedSpotRequest, resolved: ResolvedSpot, batch: SpotBatchResult,
  durationMs: number): SpotCheckEvidence {
  return {
    schemaVersion: 1,
    engine: "cpu-spotcheck-v1",
    kind: "spot-check",
    graph: { id: resolved.graph.id, version: resolved.graph.version },
    graphHash: resolved.graphHash,
    inputId: req.inputId,
    node: resolved.node.id,
    op: resolved.node.op,
    durationMs,
    ...(req.previousId !== undefined ? { previousId: req.previousId } : {}),
    ...(resolved.upstream !== undefined ? {
      upstream: {
        visits: resolved.upstream.visits,
        requiredBytes: resolved.upstream.requiredBytes,
        steps: resolved.upstream.steps,
      },
    } : {}),
    ...batch,
  };
}

export function runSpotCheckRequest(host: SpotHost, raw: unknown, previousId?: string): {
  id: string; value: SpotCheckEvidence;
} {
  const req = readSpotRequest(raw);
  if (previousId !== undefined) req.previousId = previousId;
  const resolved = resolveSpot(host, req);
  const { node, logits } = resolved;
  const layout = axisLayout(logits.shape, node.axis);
  const axis = node.axis < 0 ? logits.shape.length + node.axis : node.axis;
  const lineCount = layout.outer * layout.inner;
  const requestedSlices = refsToOrdinals(req.sliceRefs, logits.shape, axis, layout.inner, lineCount, "slices");
  const priority = refsToOrdinals(req.priorityRefs, logits.shape, axis, layout.inner, lineCount, "priority");
  const started = performance.now();
  const batch = runSpotBatch(logits.data, logits.shape, node.axis, node.k, logits.dtype, {
    threshold: req.threshold,
    toleranceAbsolute: req.toleranceAbsolute,
    mode: req.mode,
    priority,
    requestedSlices,
    limits: req.limits,
  });
  const durationMs = performance.now() - started;
  const evidence = buildEvidence(req, resolved, batch, durationMs);
  return host.saveSpotCheck(evidence);
}

export interface SpotReferenceResult extends SpotBatchResult {
  inputId: string;
  graph: { id: string; version: string };
  graphHash: string;
  node: string;
  op: string;
  upstream?: PrefixMaterialization;
}

export function runSpotReferenceRequest(host: SpotHost, raw: unknown): SpotReferenceResult {
  const req = readSpotRequest(raw);
  const resolved = resolveSpot(host, req);
  const { node, logits } = resolved;
  const layout = axisLayout(logits.shape, node.axis);
  const axis = node.axis < 0 ? logits.shape.length + node.axis : node.axis;
  const lineCount = layout.outer * layout.inner;
  const requestedSlices = refsToOrdinals(req.sliceRefs, logits.shape, axis, layout.inner, lineCount, "slices");
  const totalElements = lineCount * layout.width;
  const gateVisits = lineCount * exactLineCost(layout.width, node.k).visits;
  demand(totalElements <= SPOT_REFERENCE_MAX_ELEMENTS && gateVisits <= SPOT_REFERENCE_MAX_VISITS,
    "REFERENCE_LIMIT",
    `抽查独立参考路径限于 ${SPOT_REFERENCE_MAX_ELEMENTS} 个轴元素和 ${SPOT_REFERENCE_MAX_VISITS} 访问单位，`
      + `本次为 ${totalElements} 元素、${gateVisits} 访问单位`);
  const batch = runSpotBatch(logits.data, logits.shape, node.axis, node.k, logits.dtype, {
    threshold: req.threshold,
    toleranceAbsolute: 0,
    mode: "exact",
    priority: [],
    requestedSlices,
    limits: DEFAULT_SPOT_LIMITS,
    reference: true,
  });
  return {
    inputId: req.inputId,
    graph: { id: resolved.graph.id, version: resolved.graph.version },
    graphHash: resolved.graphHash,
    node: node.id,
    op: node.op,
    ...(resolved.upstream !== undefined ? { upstream: resolved.upstream } : {}),
    ...batch,
  };
}

export function readSpotCheckId(key: unknown): string {
  if (typeof key === "string") return digestId(key, "spotCheckId");
  if (key !== null && typeof key === "object" && !Array.isArray(key)) {
    const record = key as Record<string, unknown>;
    const value = pick(record, "spotCheckId", "id");
    if (typeof value === "string") return digestId(value, "spotCheckId");
  }
  throw new WorkbenchError("FORMAT", "需要 64 位十六进制 spotCheckId");
}

export function continueSpotCheckRequest(host: SpotHost, raw: unknown): {
  id: string; value: SpotCheckEvidence;
} {
  const root = object(raw, "continue-spot-check");
  const spotCheckId = readSpotCheckId(root);
  const previous = host.getSpotCheckRecord(spotCheckId);
  demand(previous.pendingSlices.length > 0, "CONFLICT", "该抽查记录没有待核切片，无需继续办理");
  const synthesized: Record<string, unknown> = {
    inputId: previous.inputId,
    node: previous.node,
    slices: previous.pendingSlices,
    threshold: pick(root, "threshold", "confidenceThreshold") ?? previous.threshold,
    tolerance: pick(root, "tolerance", "errorTolerance") ?? previous.toleranceAbsolute,
    mode: pick(root, "mode") ?? previous.mode,
    priority: pick(root, "priority", "prioritySlices") ?? [],
    config: pick(root, "config"),
  };
  const quota = pick(root, "quota", "limits");
  if (quota !== undefined) synthesized.quota = quota;
  return runSpotCheckRequest(host, synthesized, spotCheckId);
}

export function claimSpotCheckView(host: SpotHost, key: unknown) {
  const spotCheckId = readSpotCheckId(key);
  const record = host.getSpotCheckRecord(spotCheckId);
  return {
    spotCheckId,
    status: record.status,
    quotaExhausted: record.quotaExhausted,
    deliverableSlices: record.deliverableSlices,
    pendingSlices: record.pendingSlices,
    slices: record.slices
      .filter(slice => slice.status === "confirmed")
      .map(slice => ({
        slice: slice.slice,
        coordinates: slice.coordinates,
        priority: slice.priority,
        path: slice.path,
        candidates: slice.candidates,
      })),
  };
}
