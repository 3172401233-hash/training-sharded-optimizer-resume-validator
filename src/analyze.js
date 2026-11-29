import { buildCoverage, resolveScalarSources } from './coverage.js';
import { compareGroups } from './groups.js';
import { buildPlan, summarizeMissing } from './plan.js';
import {
  SHARDING_CHUNK,
  buildParamLayout,
  validateSharding,
} from './sharding.js';
import {
  CURRENT_FORMAT_VERSION,
  checkCheckpointVersion,
  checkOptimizerCompatibility,
  resolveMoments,
} from './versions.js';

const keyOf = (param, moment) => `${param}\u0000${moment}`;

export function analyzeResume(input) {
  const checkpoint = input?.checkpoint;
  const current = input?.current;
  assertObject(checkpoint, 'checkpoint');
  assertObject(current, 'current');
  assertObject(checkpoint.config, 'checkpoint.config');
  assertObject(current.config, 'current.config');
  if (!Array.isArray(checkpoint.shards)) {
    throw new TypeError('checkpoint.shards 必须是数组');
  }

  const oldWorldSize = requirePositiveInt(checkpoint.worldSize, 'checkpoint.worldSize');
  const newWorldSize = requirePositiveInt(current.worldSize, 'current.worldSize');
  const sharding = validateSharding(input.sharding ?? checkpoint.sharding ?? SHARDING_CHUNK);

  const { layout, total } = buildParamLayout(current.params);

  const versionCheck = checkCheckpointVersion(checkpoint);
  const optimizerCheck = checkOptimizerCompatibility(checkpoint, current);
  const { tensorMoments, scalarMoments } = input.moments
    ? resolveMoments(current, input.moments)
    : optimizerCheck.fatal
      ? { tensorMoments: [], scalarMoments: [] }
      : resolveMoments(current);
  const groupDiff = compareGroups({ checkpoint, current, currentLayout: layout });

  const runLevelRestartReasons = [];
  if (versionCheck.fatal) {
    runLevelRestartReasons.push({ scope: 'run', reason: versionCheck.reason, detail: versionCheck.message });
  }
  if (optimizerCheck.fatal) {
    runLevelRestartReasons.push({ scope: 'run', reason: optimizerCheck.reason, detail: optimizerCheck.message });
  }

  const coverage = buildCoverage({
    checkpoint,
    layout,
    tensorMoments,
    scalarMoments,
    sharding,
    oldWorldSize,
    ignoredParams: groupDiff.removedParams.map((item) => item.param),
  });
  const scalarResolution = resolveScalarSources(coverage.scalarSources);

  const { planItems, missingStates } = buildPlan({
    layout,
    intervals: coverage.intervals,
    tensorMoments,
    newWorldSize,
    oldWorldSize,
    sharding,
  });

  const scalarPlan = buildScalarPlan({
    layout,
    scalarMoments,
    resolved: scalarResolution.resolved,
    newWorldSize,
  });

  const shapeChangedParams = new Set(groupDiff.shapeChanges.map((change) => change.param));
  const removedParamNames = new Set(groupDiff.removedParams.map((change) => change.param));

  const missingSummary = summarizeMissing(missingStates);
  const missingByParam = new Map(missingSummary.map((item) => [keyOf(item.param, item.moment), item]));

  const conflictParams = new Set(coverage.overlapConflicts.map((conflict) => conflict.param));
  for (const conflict of scalarResolution.conflicts) {
    conflictParams.add(conflict.param);
  }

  const malformedParams = new Set(
    coverage.malformed
      .filter((defect) => typeof defect.param === 'string')
      .map((defect) => defect.param),
  );

  const paramStatus = layout.map((param) => {
    const expectedElements = param.numel * tensorMoments.length;
    const missingElements = tensorMoments.reduce((sum, moment) => {
      const item = missingByParam.get(keyOf(param.name, moment));
      return sum + (item?.missingElements ?? 0);
    }, 0);
    const reasons = [];
    if (shapeChangedParams.has(param.name)) reasons.push('shape_changed');
    if (groupDiff.addedParams.some((item) => item.param === param.name)) reasons.push('new_param_no_state');
    if (conflictParams.has(param.name)) reasons.push('overlap_conflict');
    if (malformedParams.has(param.name)) reasons.push('malformed_shard_entry');
    if (missingElements > 0 && !reasons.includes('shape_changed')) {
      reasons.push('partial_missing_state');
    }

    const fullyRecoverable = reasons.length === 0 && missingElements === 0;
    const partialRecovery = !shapeChangedParams.has(param.name) && missingElements > 0 && missingElements < expectedElements;
    return {
      param: param.name,
      shape: param.shape,
      numel: param.numel,
      fullyRecoverable,
      partialRecovery,
      missingElements,
      expectedElements,
      reasons,
    };
  });

  const recoverableParams = paramStatus
    .filter((status) => status.fullyRecoverable || status.partialRecovery)
    .map((status) => status.param);

  const resetRequiredParams = paramStatus
    .filter((status) => !status.fullyRecoverable)
    .map((status) => ({ param: status.param, reasons: status.reasons }));

  const restartRequired = [...runLevelRestartReasons];
  for (const status of paramStatus) {
    if (status.reasons.includes('shape_changed')) {
      restartRequired.push({
        scope: 'param',
        param: status.param,
        reason: 'shape_changed',
        detail: '参数坐标语义已变化，该参数的优化器状态必须从零初始化，其余参数仍可 resume',
      });
    }
  }

  const warnings = buildWarnings({
    coverage,
    scalarConflicts: scalarResolution.conflicts,
    groupDiff,
    optimizerCheck,
    versionCheck,
    removedParamNames,
  });

  const stats = {
    totalParams: layout.length,
    fullyRecoverableParams: paramStatus.filter((status) => status.fullyRecoverable).length,
    partialRecoveryParams: paramStatus.filter((status) => status.partialRecovery).length,
    resetRequiredParams: resetRequiredParams.length,
    planItemCount: planItems.length,
    scalarPlanItemCount: scalarPlan.length,
    missingRanges: missingStates.length,
    missingElements: missingStates.reduce((sum, item) => sum + (item.globalEnd - item.globalStart), 0),
    lostShardCount: coverage.lostShardRanks.length,
    overlapConflictCount: coverage.overlapConflicts.length,
    malformedEntryCount: coverage.malformed.length,
    totalFlatElements: total,
  };

  return {
    decision: runLevelRestartReasons.length > 0
      ? 'restart_training'
      : resetRequiredParams.length === 0
        ? 'resume_with_reshard'
        : 'resume_with_partial_state_reset',
    inputs: {
      oldWorldSize,
      newWorldSize,
      sharding,
      tensorMoments,
      scalarMoments,
      currentFormatVersion: CURRENT_FORMAT_VERSION,
      checkpointFormatVersion: checkpoint.formatVersion ?? null,
      oldOptimizer: checkpoint.config.optimizer ?? null,
      newOptimizer: current.config.optimizer ?? null,
    },
    versionCheck,
    optimizerCheck,
    groupDiff,
    shardHealth: {
      lostShardRanks: coverage.lostShardRanks,
      duplicateShards: coverage.duplicateShards,
      overlapConflicts: coverage.overlapConflicts,
      scalarConflicts: scalarResolution.conflicts,
      malformed: coverage.malformed,
      seenRanks: [...coverage.seenRanks].sort((a, b) => a - b),
    },
    reshardPlan: {
      tensorMomentItems: planItems,
      scalarMomentItems: scalarPlan,
    },
    missingStates,
    missingSummary,
    recoverableParams,
    paramStatus,
    resetRequiredParams,
    restartRequired,
    warnings,
    stats,
  };
}

function buildScalarPlan({ layout, scalarMoments, resolved, newWorldSize }) {
  const items = [];
  for (const param of layout) {
    for (const moment of scalarMoments) {
      const resolution = resolved.get(keyOf(param.name, moment));
      for (let targetRank = 0; targetRank < newWorldSize; targetRank += 1) {
        items.push({
          param: param.name,
          moment,
          targetRank,
          sourceRank: resolution?.status === 'usable' ? resolution.sourceRank : null,
          status: resolution?.status ?? 'missing',
          checksum: resolution?.status === 'usable' ? resolution.checksum : null,
        });
      }
    }
  }
  return items;
}

function buildWarnings({ coverage, scalarConflicts, groupDiff, optimizerCheck, versionCheck, removedParamNames }) {
  const warnings = [];
  if (coverage.lostShardRanks.length > 0) {
    warnings.push({
      reason: 'lost_shards',
      detail: `旧 shard 缺失: rank ${coverage.lostShardRanks.join(', ')}，对应坐标的 moment 将被零初始化`,
    });
  }
  if (coverage.duplicateShards.length > 0) {
    warnings.push({
      reason: 'duplicate_shards',
      detail: `存在重复 shard rank: ${[...new Set(coverage.duplicateShards.map((item) => item.rank))].join(', ')}`,
    });
  }
  if (coverage.overlapConflicts.length > 0 || scalarConflicts.length > 0) {
    warnings.push({
      reason: 'overlap_conflict',
      detail: '分片重叠区域校验和不一致，冲突坐标的 moment 必须重置',
    });
  }
  if (groupDiff.movedParams.length > 0) {
    warnings.push({
      reason: 'params_moved_between_groups',
      detail: `${groupDiff.movedParams.length} 个参数迁移到新参数组，moment 可复用但需套用新超参`,
    });
  }
  if (groupDiff.optionChanges.length > 0) {
    warnings.push({
      reason: 'optimizer_option_changed',
      detail: `${groupDiff.optionChanges.length} 处参数组超参发生变化，moment 保留、超参按新配置生效`,
    });
  }
  if (groupDiff.addedParams.length > 0) {
    warnings.push({
      reason: 'new_params',
      detail: `${groupDiff.addedParams.length} 个新增参数没有历史状态，将零初始化`,
    });
  }
  if (removedParamNames.size > 0) {
    warnings.push({
      reason: 'removed_params',
      detail: `旧 checkpoint 中 ${removedParamNames.size} 个参数已从模型移除，其状态被忽略`,
    });
  }
  if (versionCheck.migrationAvailable) {
    warnings.push({
      reason: 'version_migration',
      detail: versionCheck.message,
    });
  }
  if (optimizerCheck.reason === 'same_family') {
    warnings.push({
      reason: 'optimizer_implementation_changed',
      detail: `${optimizerCheck.oldOptimizer} -> ${optimizerCheck.newOptimizer} 同属 ${optimizerCheck.family} 族，moment 可复用`,
    });
  }
  return warnings;
}

function assertObject(value, name) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new TypeError(`${name} 必须是对象`);
  }
}

function requirePositiveInt(value, name) {
  if (!Number.isInteger(value) || value <= 0) {
    throw new TypeError(`${name} 必须是正整数`);
  }
  return value;
}

