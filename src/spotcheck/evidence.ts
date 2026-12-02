import { GraphRef } from "../ledger/evidence.js";
import { DType, DTYPES } from "../graph/tensor.js";
import { demand } from "../graph/wire.js";
import { SpotBatchResult, SpotSliceResult } from "./batch.js";

export interface SpotCheckEvidence extends SpotBatchResult {
  schemaVersion: 1;
  engine: "cpu-spotcheck-v1";
  kind: "spot-check";
  graph: GraphRef;
  graphHash: string;
  inputId: string;
  node: string;
  op: string;
  durationMs: number;
  previousId?: string;
  /** 上游子图执行用量，便于复核整条办理链路。 */
  upstream?: { visits: number; requiredBytes: number; steps: number };
}

function asRecord(value: unknown, path: string): Record<string, unknown> {
  demand(value !== null && typeof value === "object" && !Array.isArray(value), "CORRUPT", `${path} 应为对象`);
  return value as Record<string, unknown>;
}

function readSlice(value: unknown, index: number): SpotSliceResult {
  const raw = asRecord(value, `slices[${index}]`);
  demand(typeof raw.slice === "number" && Number.isSafeInteger(raw.slice), "CORRUPT", "切片序号无效");
  demand(Array.isArray(raw.coordinates) && raw.coordinates.every(c => typeof c === "number"),
    "CORRUPT", "切片坐标无效");
  demand(raw.status === "confirmed" || raw.status === "pending", "CORRUPT", "切片状态无效");
  demand(Array.isArray(raw.candidates), "CORRUPT", "切片候选列表无效");
  return raw as unknown as SpotSliceResult;
}

/** 读取并粗略校验归档的抽查证据；Ledger 信封已校验内容指纹。 */
export function readSpotCheckEvidence(value: unknown): SpotCheckEvidence {
  const raw = asRecord(value, "spotCheck");
  demand(raw.schemaVersion === 1, "CORRUPT", "抽查证据协议版本不受支持");
  demand(raw.engine === "cpu-spotcheck-v1" && raw.kind === "spot-check", "CORRUPT", "抽查证据引擎不符");
  const graph = asRecord(raw.graph, "graph");
  demand(typeof graph.id === "string" && typeof graph.version === "string", "CORRUPT", "抽查证据图引用无效");
  demand(typeof raw.graphHash === "string" && /^[a-f0-9]{64}$/.test(raw.graphHash as string),
    "CORRUPT", "抽查证据图指纹无效");
  demand(typeof raw.inputId === "string" && /^[a-f0-9]{64}$/.test(raw.inputId as string),
    "CORRUPT", "抽查证据输入标识无效");
  demand(typeof raw.node === "string" && typeof raw.k === "number" && typeof raw.width === "number",
    "CORRUPT", "抽查证据的 TopK 声明无效");
  demand(DTYPES.includes(raw.dtype as DType), "CORRUPT", "抽查证据精度无效");
  demand(Array.isArray(raw.slices), "CORRUPT", "抽查证据缺少切片结果");
  const slices = (raw.slices as unknown[]).map(readSlice);
  demand(Array.isArray(raw.pendingSlices) && Array.isArray(raw.deliverableSlices)
    && typeof raw.usage === "object" && raw.usage !== null, "CORRUPT", "抽查证据汇总无效");
  return { ...(raw as unknown as SpotBatchResult), slices } as SpotCheckEvidence;
}
