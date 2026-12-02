// 工作台层的抽查办理入口别名，便于按 workbench 模块路径导入。
export {
  runSpotCheckRequest as spotCheck,
  runSpotReferenceRequest as referenceSpotCheck,
  continueSpotCheckRequest as continueSpotCheck,
  claimSpotCheckView as claimSpotCheck,
  readSpotCheckId,
  readSpotRequest,
} from "../spotcheck/service.js";
export {
  runSpotBatch,
  DEFAULT_SPOT_LIMITS,
} from "../spotcheck/batch.js";
export type {
  SpotCheckEvidence,
  SpotBatchResult,
  SpotSliceResult,
  SpotLimits,
} from "../spotcheck/index.js";
