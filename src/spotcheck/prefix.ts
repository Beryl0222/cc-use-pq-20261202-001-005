import { BoundGraph } from "../graph/bind.js";
import { TensorLiteral } from "../graph/tensor.js";
import { WorkbenchError } from "../graph/wire.js";
import { tracePlan, verifyStats } from "../planning/audit.js";
import { Plan, planGraph, readConfiguration } from "../planning/plan.js";
import { runPlan } from "../planning/run.js";

export interface PrefixMaterialization {
  tensor: TensorLiteral;
  visits: number;
  requiredBytes: number;
  steps: number;
}

/**
 * 执行到 TopK 节点的输入值为止的上游子图，取回 logits 张量。
 * 复用既有计划、缓冲预算、内核与审计统计；TopK 本身的流式批次不在此执行。
 */
export function materializeValue(bound: BoundGraph, targetId: string, config: unknown): PrefixMaterialization {
  const synthetic: BoundGraph = {
    ...bound,
    graph: { ...bound.graph, outputs: { spotInput: targetId } },
  };
  const plan: Plan = planGraph(synthetic, readConfiguration(config ?? {}));
  const trace = tracePlan(synthetic, plan);
  const execution = runPlan(synthetic, plan);
  verifyStats(trace, execution.stats);
  const tensor = execution.outputs.spotInput;
  if (tensor === undefined) {
    throw new WorkbenchError("PLAN", `抽查所需的图值 ${targetId} 未能执行产出`);
  }
  return {
    tensor,
    visits: execution.stats.visits,
    requiredBytes: execution.stats.requiredBytes,
    steps: execution.stats.steps.length,
  };
}
