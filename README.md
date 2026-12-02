# 张量推理工作台

内容团队可以用合成字幕特征复核 CPU 图的计算结果，在登记执行计划前核对张量缓冲容量，并用原来的输入、图和计划回读过去的结果。

## 启动

需要 Node.js 22 或更新版本。开发依赖按 `package-lock.json` 安装，业务运行只使用 Node.js 内置模块。

```sh
npm run build
npm test
npm run acceptance
PORT=3000 npm start
```

服务监听本机 `127.0.0.1`。用 `GET /health` 查看引擎和记录目录状态。服务和 CLI 都用 `TENSOR_HOME` 指定记录目录，默认 `.tensor-workbench/`。记录写入需要支持原子硬链接和目录同步的本地文件系统。

## 办理接口

HTTP 使用 `POST /v1/<操作>` 和 `application/json`。CLI 使用 `npm run --silent workbench -- <操作> <JSON文件>`，文件为 `-` 或省略时读标准输入。除健康检查外，两者使用相同的 JSON 请求字段和返回值。程序内可从构建产物 `dist/src/workbench/workbench.js` 导入 `Workbench`，编译器同时生成类型声明。

| 操作 | 请求字段 | 返回 |
| --- | --- | --- |
| `register-graph` | `graph` | 图定义和 `graphHash` |
| `get-graph`、`describe-graph` | `id`、`version` | 原始图，或推导出的输入输出合同、固定符号、待绑定约束 |
| `list-versions` | `id` | 已登记的版本和摘要 |
| `register-input` | `graph`（含 `id` 和 `version`）、`feed` | 输入登记 `{id,value}` |
| `preview-plan`、`register-plan` | `inputId`、可选 `config` | 计划 `{id,value}`，登记后才可执行 |
| `explain-plan` | `inputId`、`planId` | 每一步的占用、释放及保留值 |
| `run` | `inputId`、`planId` | 输出及运行证据 `{id,value}` |
| `reference` | `inputId`、`planId` | 独立参考张量和摘要 |
| `calibrate` | `inputId`、`planId`、可选 `tolerance` | 校准证据 `{id,value}` |
| `compare-plans` | `inputId`、`baselinePlanId`、`candidatePlanId`、可选 `tolerance` | 同一输入上的内核、资源统计与输出差异 |
| `get-input`、`get-plan`、`get-run`、`get-calibration` | 各自的 `inputId`、`planId`、`runId` 或 `calibrationId` | 对应归档 |
| `inspect-run`、`audit-run`、`replay-run` | `runId` | 完整归属，保存的证据核对，或用原计划重新计算 |
| `spot-check` | `inputId`、可选 `node`、`threshold`、`tolerance`、`priority`、`slices`、`limits`（或 `quota`）、可选 `planId`、`config` | 抽查证据 `{id,value}`，含每切片前 K 位置/概率/门槛/状态与实际用量 |
| `get-spot-check` | `spotCheckId`（也接受 `{spotCheckId}` 或 `{id}`） | 归档的抽查证据 |
| `continue-spot-check` | `spotCheckId` 及可选 `threshold`、`tolerance`、`quota`、`priority` | 只对原记录待核切片新开一次办理，新证据带 `previousId` |
| `claim-spot-check` | `spotCheckId` | 仅含已交付切片及其候选的领取视图 |
| `reference-spot-check` | 同 `spot-check` | 独立精确参考路径的逐切片排序、门槛、概率与用量（不归档） |

抽查操作另有同义动作名：`spotcheck`、`topk`、`top-k`、`spot-check-topk`、`topk-softmax`、`batch-spot-check`、`spot-review`、`quality-check`、`review-topk`；读取/续办/领取/参考分别有 `get-spotcheck`、`get-topk`、`spot-check-get`、`continue-spotcheck`、`spot-check-continue`、`claim-spotcheck`、`spot-check-claim`、`reference-spotcheck`、`reference-topk`、`spot-check-reference` 等别名，请求与返回合同完全相同。

请求失败使用 `{"error":{"code":"…","message":"…"}}`。任何预算拒绝都发生在计划登记之前。并发登记同一图版本时，相同内容可幂等重试。不同内容使用新版标识，旧记录仍按原来的图、输入和计划工作。执行数值失败不会保存成功证据。运行耗时是观测值，输出指纹仅依赖张量数据。

## 图与数值

图协议版本为 `schemaVersion: 1`。图和输入的完整示例见 `fixtures/subtitle.json`。每个张量使用 `{dtype, shape, data}`，按行主序铺平，支持 `f32`、`f64` 和形状为 `[]` 的标量。每轴至少有一个元素，最多六轴，每个张量最多 1,048,576 个元素。输入声明的形状可以包含符号，同一符号在同一次绑定中必须处处一致。图描述用 `null` 表示依赖广播结果、尚无法预定的维度。索引、名称和参数在登记或绑定时校验，每个输入均须提供。

`add` 与 `mul` 从末轴对齐广播。矩阵乘在末两轴执行，前缀批轴可广播。`relu`、`transpose`、`sum`、`mean` 和 `softmax` 保持输入类型。规约与 softmax 支持负轴，规约还可通过 `keepDims` 保留长度为一的轴。中间标量计算使用 JavaScript Number，逐节点写回时舍入至声明类型。求和和矩阵乘按收缩轴顺序进行，平均按顺序累积，溢出风险存在时先以切片绝对最大值缩放再还原，softmax 沿指定轴先减最大值再指数归一化。无限值和 NaN 会被拒绝，正负零统一写为零。

`topk`（别名 `softmax-topk`、`topk-softmax`）把指定轴的 softmax 归一化与前 K 选择融合为一个流式算子：参数为 `axis`（支持负轴与非末轴）和图声明的正整数 `k`；登记期校验取值范围，绑定输入后校验 `k <= 该轴绑定长度`，否则按 `SHAPE` 拒绝。输出张量保持输入精度，形状把该轴替换为 `k`，按名次写入写回声明浮点类型后的参考概率；同一图值也可经 `spot-check` 办理得到对应的零起整轴索引。单独使用 `softmax` 的图保持原有合同与数值不变。

校准逐元素比较 `|实际-参考| <= absolute + relative * |参考|`。默认 `absolute=1e-7`，`relative=1e-6`，两者可显式设为零。无法以有限数字表示的最大误差字段返回 `null`。参考运行限于小图，最多 50 万个驻留张量元素和 200 万次元素访问单位。

## 字幕抽查（轴上 TopK + softmax）

质量抽查只看每个切片沿指定轴的前 K 个候选及置信门槛。`spot-check` 办理以已登记输入和图中声明的 `topk` 节点为对象（图中有多个 TopK 节点时用 `node` 指定；也可传 `planId` 关联已登记计划并校验图指纹）。它先复用既有计划内核执行 TopK 节点的上游子图取得 logits，再按轴布局把张量拆成若干“切片”（每条轴线一个，序号是其余所有轴展开后的整线编号，响应同时给出非轴坐标），全程只保留 O(轴长) 的行工作区，不物化完整概率张量；尾部仍按完整 softmax 分母参与归一化。

数值合同与图内 softmax 完全一致：每条切片先减行内最大值，以 Number 求指数并按轴升序求和，逐概率写回节点声明的 `f32`/`f64` 类型得到**参考概率**；排序键是这些舍入后的概率，降序取前 K，概率相同（即使原始 logits 略有差异）取较小的原轴索引。索引从零起按整根轴解释，非末轴和负轴同样适用。`threshold` 以同一参考概率比较，`p >= threshold` 即达到（等于门槛也算），每个候选返回 `meets`，切片返回 `topPassed`。

请求可选 `tolerance`（概率绝对误差限，默认 0；也接受 `{absolute}` 或 `errorTolerance`、`epsilon` 等别名）。容差大于零时，低优先切片可走认证近似路径：只对 logits 靠前的指数前缀调用 `Math.exp`，尾部用严格上界计入分母区间，并把声明类型舍入与保护带纳入区间；只有当区间能唯一确定名次、索引和每个门槛判断、交付概率的认证误差不超过容差、且实际指数调用严格少于轴长时才采用近似，否则自动回退完整精确路径。近似候选的 `probability` 是限内中心估计并带 `errorBound`，其 `index`、名次与 `meets` 与精确参考必然一致。

额度由 `limits`（或 `quota`）给出：`maxVisits`（元素访问单位，默认 5000 万）、`maxExps`（指数次数，默认 5000 万）、`maxWorkspaceBytes`（流式工作区字节，默认 256 MiB）。每条切片按保守全量成本 `3*轴长 + K` 访问单位、`轴长` 次指数、`2*轴长*8` 字节行缓冲预扣。`priority` 接受切片序号、非轴坐标数组或 `{slice|coordinates}`，这些当班必须先确认的切片一律走完整精确核对，其全部成本在办理开始前从额度中预留；若优先切片成本超过额度，请求在任何记录写入前以 `BUDGET` 拒绝并返回 `required`/`quota` 明细。随后其余切片按序号先后在剩余额度内办理；额度不足以开启下一条时，该切片及更后的切片标记 `status:"pending"`、`reason:"quota"`，候选为空，不得被下游当作已确认；已完成切片为 `status:"confirmed"` 并列入 `deliverableSlices`，待核序号列入 `pendingSlices`，整体 `status` 为 `complete` 或 `partial`。响应 `usage` 汇总实际 `reads/visits/exps`、`expCount/visitCount` 别名、精确路径等效指数数、`reducedExps`、工作区与结果字节、额度预扣和剩余，以及各路径切片数。

每次 `spot-check` 保存为 `spotchecks` 集合中的不可变证据（返回 `{id,value}`，可用 `get-spot-check` 回读，`new Workbench(path).getSpotCheck(id)` 亦可）。`claim-spot-check` 返回只含已交付切片的领取视图；`continue-spot-check` 以原记录的 `pendingSlices` 为新办理集合（可带新额度/门槛/容差），生成带 `previousId` 的新证据，旧记录保持不变。`reference-spot-check` 是独立参考路径：对指定（默认全部）切片始终执行完整精确 softmax+TopK，不受批次额度截断，但受 50 万轴元素、200 万访问单位的小图范围限制（`REFERENCE_LIMIT`），可用于核对排序、门槛、概率和实际用量。程序内可从构建产物 `dist/src/spotcheck/index.js` 或 `dist/src/spotcheck.js` 导入 `runSpotBatch`、`runSpotCheckRequest`、`runSpotReferenceRequest`、`exactTopKLine`、`certifiedFastTopKLine` 等。

## 预算与运行证据

`config` 可指定 `budgetBytes`（默认 32 MiB，上限 256 MiB）、`buffers`（`auto`、`fresh`、`reuse`）和 `kernels`（`auto`、`scalar`、`tiled`、`packed`）。自动缓冲策略先尝试为每个步骤分配独立槽，预算紧张时尝试复用。同精度的空闲槽按所需容量匹配，生产时仍被上游步骤或输出引用的槽保持占用。共享输出使用同一图值，各命名输出可以独立读取。自动内核按具体形状决定是否打包矩阵，打包暂存或工作量超出上限时尝试标量路径。显式选择的内核策略保留其资源承诺。

预算计入本次实际物化的源张量、所有缓冲槽和内核复用暂存区的底层字节。JSON、Node.js 运行时开销和参考路径另有范围约束。物理容量与每步在用的张量容量分别记录，输出复制按导出元素上限约束。审计按照原计划重新数消费者和释放时机，逐步比对运行的数据访问次数、缓冲槽、暂存区及引用关系。
