import assert from "node:assert/strict";
import test from "node:test";
import { once } from "node:events";
import { spawnSync } from "node:child_process";
import { readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { Workbench } from "../src/workbench/workbench.js";
import { workbenchServer } from "../src/workbench/http.js";
import { bindGraph } from "../src/graph/bind.js";
import { activeValues, planGraph, readConfiguration } from "../src/planning/plan.js";
import { runPlan } from "../src/planning/run.js";
import { executeReference } from "../src/cpu/reference.js";
import { runSpotBatch } from "../src/spotcheck/batch.js";
import { createTopKScratch, exactTopKLine } from "../src/cpu/topk.js";
import { code, graph, literal, temporary } from "./support.js";
import type { DType } from "../src/graph/tensor.js";
import type { TopKOp } from "../src/graph/contract.js";

/** 测试侧独立参考：与 README 契约一致的 softmax→声明类型舍入→TopK。 */
function referenceLine(values: readonly number[], dtype: DType, k: number, threshold: number) {
  const max = Math.max(...values);
  const exp = values.map(value => Math.exp(value - max));
  const total = exp.reduce((sum, value) => sum + value, 0);
  const round = (value: number) => (dtype === "f32" ? Math.fround(value) : value);
  const probability = exp.map(value => round(value / total));
  const order = values.map((_, index) => index)
    .sort((a, b) => probability[b]! - probability[a]! || a - b);
  return order.slice(0, k).map((index, rank) => ({
    rank, index, probability: probability[index]!, meets: probability[index]! >= threshold,
  }));
}

function spotGraph(nodeOp: TopKOp = "topk", axis = -1, k = 3, dtype: DType = "f32",
  shape: (number | string)[] = [6, 32]) {
  return graph([
    { id: "top", op: nodeOp, args: ["logits"], axis, k },
  ], { candidates: "top" }, {
    logits: { dtype, shape },
  });
}

function deterministicRows(slices: number, width: number, seed = 7): number[][] {
  let state = seed >>> 0;
  const rand = () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
  return Array.from({ length: slices }, (_, s) =>
    Array.from({ length: width }, (_, i) => {
      let value = (rand() - 0.5) * 2.2 - i * 0.03;
      if (s === 0 && i === 4) value = 7.2;
      if (s === 1 && i === 10) value = 6.1;
      if (s === 2 && i === 0) value = 0;
      if (s === 2 && i === 1) value = 0; // 完全相同 logits → 舍入后概率相同
      if (s === 3 && i === width - 1) value = 8.1;
      return Math.fround(value);
    }));
}

test("精确路径与独立 softmax 参考逐候选一致，同概率按小索引，等于门槛算达到", () => {
  const rows = deterministicRows(5, 16);
  const source = rows.flat();
  const result = runSpotBatch(source, [5, 16], -1, 3, "f32", {
    threshold: 0.4, toleranceAbsolute: 0, mode: "exact", priority: [],
    requestedSlices: [0, 1, 2, 3, 4], limits: { maxVisits: 50_000_000, maxExps: 50_000_000, maxWorkspaceBytes: 256 * 2 ** 20 },
  });
  assert.equal(result.status, "complete");
  for (const slice of result.slices) {
    const line = rows[slice.slice]!;
    const wanted = referenceLine(line, "f32", 3, 0.4);
    assert.deepEqual(slice.candidates.map(c => [c.index, c.probability, c.meets]),
      wanted.map(c => [c.index, c.probability, c.meets]));
  }
  // 全同行（s=2 的前两个 logit 相同且其余随机）中，完全并列的位置按小索引排列。
  const tieBatch = runSpotBatch([0, 0, 0, 0], [4], 0, 3, "f32", {
    threshold: 0, toleranceAbsolute: 0, mode: "exact", priority: [],
    requestedSlices: [0], limits: { maxVisits: 1e9, maxExps: 1e9, maxWorkspaceBytes: 1 << 20 },
  });
  assert.deepEqual(tieBatch.slices[0]!.candidates.map(c => c.index), [0, 1, 2]);
  assert.ok(tieBatch.slices[0]!.candidates.every(c => c.probability === Math.fround(0.25)));
  // 门槛取参考概率本身时，等于门槛必须判达到。
  const line = deterministicRows(1, 8)[0]!;
  const wanted = referenceLine(line, "f32", 1, 0)[0]!;
  const scratch = createTopKScratch(8);
  scratch.logits.set(line);
  const exact = exactTopKLine(scratch.logits, "f32", 1, wanted.probability, scratch.work);
  assert.equal(exact.candidates[0]!.meets, true);
  const above = exactTopKLine(scratch.logits, "f32", 1, wanted.probability + 1e-9, scratch.work);
  assert.equal(above.candidates[0]!.meets, false);
});

test("非末轴与负轴按整根轴解释索引，坐标与跨步正确", () => {
  const shape = [2, 3, 4];
  const data: number[] = [];
  for (let b = 0; b < 2; b++) for (let a = 0; a < 3; a++) for (let c = 0; c < 4; c++) {
    data.push(Math.fround(b * 10 + a * 2 + c * 0.25 - a));
  }
  for (const axisRaw of [1, -2]) {
    const result = runSpotBatch(data, shape, axisRaw, 2, "f64", {
      threshold: 0, toleranceAbsolute: 0, mode: "exact", priority: [],
      requestedSlices: Array.from({ length: 8 }, (_, i) => i),
      limits: { maxVisits: 1e9, maxExps: 1e9, maxWorkspaceBytes: 1 << 20 },
    });
    assert.equal(result.lineCount, 8);
    for (const slice of result.slices) {
      const before = Math.floor(slice.slice / result.inner);
      const after = slice.slice % result.inner;
      const origin = before * result.width * result.inner + after;
      const line = [0, 1, 2].map(along => data[origin + along * result.inner]!);
      const wanted = referenceLine(line, "f64", 2, 0);
      assert.deepEqual(slice.coordinates, [before, after]); // 非轴坐标 = 批轴坐标 + 末轴坐标
      assert.deepEqual(slice.candidates.map(c => c.index), wanted.map(c => c.index));
      assert.deepEqual(slice.candidates.map(c => c.probability), wanted.map(c => c.probability));
      for (const candidate of slice.candidates) {
        assert.ok(candidate.index >= 0 && candidate.index < 3);
      }
    }
  }
});

test("K 由图声明并按绑定后的轴长校验，符号轴不影响 K", t => {
  const home = temporary(t);
  const bench = new Workbench(home);
  const graphDef = spotGraph("topk", -1, 4, "f32", ["B", 16]);
  bench.registerGraph(graphDef);
  const ref = { id: graphDef.id, version: graphDef.version };
  const ok = bench.registerInput(ref, {
    logits: literal([3, 16], Array.from({ length: 48 }, (_, i) => (i % 5) * 0.1)),
  });
  assert.deepEqual(ok.value.feed.logits.shape, [3, 16]);
  // K 超过绑定轴长
  const tooBig = spotGraph("topk", -1, 17);
  tooBig.id = "too-big";
  bench.registerGraph(tooBig);
  assert.throws(() => bench.registerInput({ id: "too-big", version: "v1" }, {
    logits: literal([2, 8], Array(16).fill(0.1)),
  }), code("SHAPE"));
  // 登记期拒绝非法 K
  assert.throws(() => bench.registerGraph({ ...spotGraph("topk", -1, 0), id: "k0" }), code("FORMAT"));
  // 描述合同把轴替换为声明的 K，符号批轴保持符号
  const described = bench.describeGraph(ref);
  assert.deepEqual(described.outputs.candidates.shape, ["B", 4]);
  // 多 TopK 节点且未指定 node 时拒绝
  const multi = graph([
    { id: "a", op: "topk", args: ["logits"], axis: -1, k: 2 },
    { id: "b", op: "topk", args: ["logits"], axis: -1, k: 3 },
  ], { a: "a", b: "b" }, { logits: { dtype: "f32", shape: [2, 16] } });
  multi.id = "multi";
  bench.registerGraph(multi);
  const multiInput = bench.registerInput({ id: "multi", version: "v1" }, {
    logits: literal([2, 16], Array(32).fill(0.2)),
  });
  assert.throws(() => bench.spotCheck({ inputId: multiInput.id }), code("GRAPH"));
  const chosen = bench.spotCheck({ inputId: multiInput.id, node: "b", tolerance: 0 });
  assert.equal(chosen.value.k, 3);
  assert.equal(chosen.value.node, "b");
});

test("误差限内认证近似减少指数，且名次/索引/门槛与精确路径完全一致", () => {
  const rows = Array.from({ length: 4 }, (_, s) =>
    Array.from({ length: 256 }, (_, i) => -i * 0.37 + ((s + i) % 7) * 1e-6));
  const source = rows.flat();
  const base = {
    threshold: 0.5, priority: [] as number[],
    requestedSlices: [0, 1, 2, 3],
    limits: { maxVisits: 50_000_000, maxExps: 50_000_000, maxWorkspaceBytes: 256 * 2 ** 20 },
  };
  const exact = runSpotBatch(source, [4, 256], -1, 4, "f64", { ...base, toleranceAbsolute: 0, mode: "exact" });
  assert.equal(exact.usage.exps, 4 * 256);
  const approx = runSpotBatch(source, [4, 256], -1, 4, "f64", { ...base, toleranceAbsolute: 1e-3, mode: "auto" });
  assert.ok(approx.usage.approxSlices >= 1, "至少一个切片走近似路径");
  assert.ok(approx.usage.reducedExps > 0, "实际指数计算应减少");
  assert.ok(approx.usage.exps < 4 * 256);
  for (const slice of approx.slices) {
    const exactSlice = exact.slices[slice.slice]!;
    assert.deepEqual(slice.candidates.map(c => c.index), exactSlice.candidates.map(c => c.index));
    assert.deepEqual(slice.candidates.map(c => c.meets), exactSlice.candidates.map(c => c.meets));
    for (const candidate of slice.candidates) {
      const reference = exactSlice.candidates.find(c => c.index === candidate.index)!;
      assert.ok(Math.abs(candidate.probability - reference.probability) <= 1e-3 + 1e-12);
    }
  }
  // 混入完全并列的困难切片时，该切片必须回退精确路径且结果仍正确。
  const mixed = runSpotBatch([...rows[0]!, ...Array(64).fill(0)], [2, 256], -1, 4, "f64", {
    ...base, requestedSlices: [0, 1], toleranceAbsolute: 1e-3,
  });
  const hard = mixed.slices[1]!;
  assert.equal(hard.path, "exact");
  assert.deepEqual(hard.candidates.map(c => c.index), [0, 1, 2, 3]);
});

test("额度按优先切片预留，低优先按序号消耗；超额拒绝且不留记录", t => {
  const home = temporary(t);
  const bench = new Workbench(home);
  const rows = deterministicRows(6, 32);
  const graphDef = spotGraph("topk", -1, 3, "f32", [6, 32]);
  bench.registerGraph(graphDef);
  const input = bench.registerInput({ id: graphDef.id, version: graphDef.version }, {
    logits: literal([6, 32], rows.flat(), "f32"),
  });
  const cost = 3 * 32 + 3;
  // 优先切片 [5] 预留一份完整成本，剩余额度只够最早的低优先切片 0。
  const partial = bench.spotCheck({
    inputId: input.id, threshold: 0.3, tolerance: 0, priority: [5],
    limits: { maxVisits: 2 * cost, maxExps: 100_000, maxWorkspaceBytes: 1 << 20 },
  });
  assert.deepEqual(partial.value.deliverableSlices, [0, 5]);
  assert.deepEqual(partial.value.pendingSlices, [1, 2, 3, 4]);
  assert.equal(partial.value.usage.reservedPriority.visits, cost);
  assert.equal(partial.value.usage.quotaCharged.visits, 2 * cost);
  assert.ok(partial.value.slices.find(s => s.slice === 5)!.priority);
  assert.equal(partial.value.slices.find(s => s.slice === 5)!.path, "exact");
  // 额度只够优先切片时，高序号优先也先完成，低优先全部待核。
  const priorityOnly = bench.spotCheck({
    inputId: input.id, tolerance: 0, priority: [4, 5],
    limits: { maxVisits: 2 * cost, maxExps: 100_000, maxWorkspaceBytes: 1 << 20 },
  });
  assert.deepEqual(priorityOnly.value.deliverableSlices, [4, 5]);
  assert.deepEqual(priorityOnly.value.pendingSlices, [0, 1, 2, 3]);
  // 优先完整核对成本超过额度：办理前拒绝（BUDGET），不产生记录。
  assert.throws(() => bench.spotCheck({
    inputId: input.id, priority: [0],
    limits: { maxVisits: 10, maxExps: 100, maxWorkspaceBytes: 1 << 20 },
  }), (error: unknown) => code("BUDGET")(error)
    && (error as { details: { required: { visits: number } } }).details.required.visits === cost);
  assert.equal(readdirSync(join(home, "spotchecks")).length, 2);
});

test("抽查记录可回读、领取、续办，独立参考路径与批次一致", t => {
  const home = temporary(t);
  const bench = new Workbench(home);
  const rows = deterministicRows(6, 32, 11);
  const graphDef = spotGraph("topk", -1, 3, "f32", [6, 32]);
  bench.registerGraph(graphDef);
  const input = bench.registerInput({ id: graphDef.id, version: graphDef.version }, {
    logits: literal([6, 32], rows.flat(), "f32"),
  });
  const cost = 3 * 32 + 3;
  const first = bench.spotCheck({
    inputId: input.id, threshold: 0.3, tolerance: 0,
    limits: { maxVisits: cost, maxExps: 100_000, maxWorkspaceBytes: 1 << 20 },
  });
  assert.equal(first.value.status, "partial");
  assert.deepEqual(first.value.deliverableSlices, [0]);
  assert.equal(first.value.pendingSlices.length, 5);
  // 回读（字符串 id 与对象两种入口）
  assert.equal(bench.getSpotCheck(first.id).node, "top");
  assert.equal(bench.getSpotCheck({ spotCheckId: first.id }).node, "top");
  const reloaded = bench.getSpotCheckRecord(first.id);
  assert.equal(reloaded.graphHash, first.value.graphHash);
  // 领取视图只含已交付切片的候选
  const claim = bench.claimSpotCheck(first.id);
  assert.deepEqual(claim.deliverableSlices, [0]);
  assert.equal(claim.slices.length, 1);
  assert.equal(claim.slices[0]!.candidates.length, 3);
  // 续办使用新额度完成全部待核切片，并链接旧记录；旧记录保持不变。
  const cont = bench.continueSpotCheck({ spotCheckId: first.id, threshold: 0.3, tolerance: 0 });
  assert.equal(cont.value.status, "complete");
  assert.deepEqual(cont.value.deliverableSlices.sort((a, b) => a - b), [1, 2, 3, 4, 5]);
  assert.equal(cont.value.previousId, first.id);
  assert.equal(bench.getSpotCheck(first.id).status, "partial");
  // 独立参考路径：指定切片全部精确，指数用量等于轴长×切片数，结果与零容差批次一致。
  const reference = bench.referenceSpotCheck({ inputId: input.id, slices: [0, 2, 5], threshold: 0.3 });
  assert.equal(reference.reference, true);
  assert.equal(reference.usage.exps, 3 * 32);
  const batchSame = bench.spotCheck({ inputId: input.id, slices: [0, 2, 5], threshold: 0.3, tolerance: 0 });
  for (const slice of reference.slices) {
    const other = batchSame.value.slices.find(item => item.slice === slice.slice)!;
    assert.deepEqual(slice.candidates, other.candidates);
    const wanted = referenceLine(rows[slice.slice]!, "f32", 3, 0.3);
    assert.deepEqual(slice.candidates.map(c => [c.index, c.probability, c.meets]),
      wanted.map(c => [c.index, c.probability, c.meets]));
  }
});

test("TopK 作为普通图节点接入计划/运行/参考/校准，别名算子同样可用", t => {
  const home = temporary(t);
  const bench = new Workbench(home);
  const rows = deterministicRows(4, 16, 23);
  const graphDef = spotGraph("topk", -1, 3, "f32", [4, 16]);
  bench.registerGraph(graphDef);
  const input = bench.registerInput({ id: graphDef.id, version: graphDef.version }, {
    logits: literal([4, 16], rows.flat(), "f32"),
  });
  const plan = bench.registerPlan(input.id, { kernels: "scalar" });
  const run = bench.run(input.id, plan.id);
  assert.deepEqual(run.value.outputs.candidates.shape, [4, 3]);
  assert.equal(run.value.stats.steps[0]!.kernel, "topk-axis");
  assert.equal(run.value.stats.visits, 4 * 16 * 3);
  for (let s = 0; s < 4; s++) {
    const wanted = referenceLine(rows[s]!, "f32", 3, 0);
    for (let k = 0; k < 3; k++) {
      // 输出按 [outer, K, inner=1] 行主序：第 s 行第 k 名位于 s*3+k
      assert.equal(run.value.outputs.candidates.data[s * 3 + k], wanted[k]!.probability);
    }
  }
  const reference = bench.reference(input.id, plan.id);
  assert.deepEqual(reference.outputs.candidates, run.value.outputs.candidates);
  const calibration = bench.calibrate(input.id, plan.id, { absolute: 0, relative: 0 });
  assert.equal(calibration.value.passed, true);
  const audit = bench.auditRun(run.id);
  assert.equal(audit.verified, true);
  const replay = bench.replayRun(run.id);
  assert.equal(replay.matched, true);
  // 直接绑定 + 参考执行也覆盖 topk 分支
  const bound = bindGraph(graphDef, { logits: literal([4, 16], rows.flat(), "f32") });
  const directPlan = planGraph(bound, readConfiguration({}));
  const directRun = runPlan(bound, directPlan);
  const directRef = executeReference(bound, activeValues(bound));
  assert.deepEqual(directRun.outputs.candidates, directRef.candidates);
  // 别名 op 名可登记并通过抽查服务办理
  const aliasGraph = spotGraph("softmax-topk", -1, 2, "f64", [2, 8]);
  aliasGraph.id = "alias";
  bench.registerGraph(aliasGraph);
  const aliasInput = bench.registerInput({ id: "alias", version: "v1" }, {
    logits: literal([2, 8], Array.from({ length: 16 }, (_, i) => (i % 8) * 0.4 - 2), "f64"),
  });
  const aliasResult = bench.spotCheck({ inputId: aliasInput.id, tolerance: 0 });
  assert.equal(aliasResult.value.k, 2);
  assert.equal(aliasResult.value.slices.length, 2);
});

test("HTTP 与 CLI 使用同一抽查契约和操作别名", async t => {
  const home = temporary(t);
  const bench = new Workbench(home);
  const rows = deterministicRows(2, 12, 31);
  const graphDef = spotGraph("topk", -1, 2, "f32", [2, 12]);
  bench.registerGraph(graphDef);
  const input = bench.registerInput({ id: graphDef.id, version: graphDef.version }, {
    logits: literal([2, 12], rows.flat(), "f32"),
  });
  const server = workbenchServer(home);
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise<void>(resolve => server.close(() => resolve())));
  const address = server.address();
  assert.ok(address && typeof address === "object");
  const base = `http://127.0.0.1:${address!.port}`;
  const post = async (action: string, body: unknown) => {
    const reply = await fetch(`${base}/v1/${action}`, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
    });
    return { status: reply.status, body: await reply.json() as Record<string, unknown> };
  };
  const viaAlias = await post("topk", { inputId: input.id, tolerance: 0 });
  assert.equal(viaAlias.status, 200);
  const envelope = viaAlias.body as unknown as { id: string; value: { node: string; status: string } };
  assert.equal(envelope.value.node, "top");
  assert.equal(envelope.value.status, "complete");
  const fetched = await post("get-spot-check", { spotCheckId: envelope.id });
  assert.equal(fetched.status, 200);
  assert.equal((fetched.body as { node: string }).node, "top");
  const bad = await post("spot-check", { inputId: input.id, priority: [0],
    limits: { maxVisits: 1, maxExps: 1, maxWorkspaceBytes: 1 << 20 } });
  assert.equal(bad.status, 422);
  assert.equal((bad.body as { error: { code: string } }).error.code, "BUDGET");

  // CLI 新进程通过 stdin 调用规范操作名
  const cli = fileURLToPath(new URL("../src/cli.js", import.meta.url));
  const child = spawnSync(process.execPath, [cli, "spot-check", "-"], {
    input: JSON.stringify({ inputId: input.id, tolerance: 0 }),
    encoding: "utf8", env: { ...process.env, TENSOR_HOME: home },
  });
  assert.equal(child.status, 0, child.stderr);
  const cliResult = JSON.parse(child.stdout) as { value: { slices: unknown[] } };
  assert.equal(cliResult.value.slices.length, 2);
});
