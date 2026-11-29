import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { analyzeResume } from '../src/analyze.js';
import {
  buildCheckpointConfig,
  buildCurrentConfig,
  buildDemoModel,
  buildSyntheticCheckpoint,
  addMalformedEntry,
  corruptChecksum,
  demoInput,
  dropShards,
  rotateShardRanks,
} from '../src/fixtures.js';
import {
  SHARDING_CHUNK,
  SHARDING_STRIDED,
  buildParamLayout,
  chunkSize,
  chunkRangeForRank,
} from '../src/sharding.js';

describe('32 -> 48 world size 重分片', () => {
  it('所有 moment 按全局坐标完整恢复，且新旧 rank 映射正确', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model, worldSize: 32 });
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.equal(report.decision, 'resume_with_reshard');
    assert.equal(report.stats.lostShardCount, 0);
    assert.equal(report.stats.missingElements, 0);
    assert.equal(report.stats.malformedEntryCount, 0);
    assert.equal(report.recoverableParams.length, model.params.length);
    assert.equal(report.restartRequired.length, 0);

    const { layout } = buildParamLayout(model.params);
    for (const param of layout) {
      const items = report.reshardPlan.tensorMomentItems.filter((item) => item.param === param.name);

      for (const moment of ['exp_avg', 'exp_avg_sq']) {
        const momentItems = items.filter((item) => item.moment === moment);
        const coveredElements = momentItems.reduce((sum, item) => sum + (item.globalEnd - item.globalStart), 0);
        assert.equal(coveredElements, param.numel);
      const globalPoints = new Set();
      for (const item of momentItems) {
        for (let globalIndex = item.globalStart; globalIndex < item.globalEnd; globalIndex += 1) {
          assert.equal(globalPoints.has(globalIndex), false);
          globalPoints.add(globalIndex);
        }
      }
      assert.equal(globalPoints.size, param.numel);

        for (const item of momentItems) {
          const expectedNew = chunkRangeForRank(item.targetRank, 48, param.numel);
          assert.ok(item.globalStart >= expectedNew.start && item.globalEnd <= expectedNew.end);
          const oldChunkSize = chunkSize(param.numel, 32);
          const expectedOldRank = Math.min(Math.floor(item.globalStart / oldChunkSize), 31);
          assert.equal(item.sourceRank, expectedOldRank);
          assert.equal(
            item.sourceLocalStart,
            item.globalStart - expectedOldRank * oldChunkSize,
          );
          const newChunkSize = chunkSize(param.numel, 48);
          assert.equal(
            item.targetLocalStart,
            item.globalStart - item.targetRank * newChunkSize,
          );
        }
      }
    }
  });

  it('标量 moment 会广播到全部新 rank 且来源确定', () => {
    const report = analyzeResume(demoInput());
    const model = buildDemoModel();
    const stepItems = report.reshardPlan.scalarMomentItems.filter((item) => item.moment === 'step');
    assert.equal(stepItems.length, model.params.length * 48);
    assert.ok(stepItems.every((item) => item.status === 'usable' && item.sourceRank !== null));
  });

  it('按旧 shard 序号错误拼接会被属主校验拦截，而不是静默错位', () => {
    const model = buildDemoModel();
    const checkpoint = rotateShardRanks(buildSyntheticCheckpoint({ model, worldSize: 32 }), 1);
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.ok(report.shardHealth.malformed.some((defect) => defect.reason === 'ownership_mismatch'));
    assert.ok(report.stats.malformedEntryCount > 0);
    assert.ok(report.stats.missingElements > 0);
    assert.notEqual(report.decision, 'resume_with_reshard');
  });

  it('strided 布局同样按全局坐标恢复', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({
      model,
      worldSize: 32,
      sharding: SHARDING_STRIDED,
    });
    const current = buildCurrentConfig({ worldSize: 48, model, sharding: SHARDING_STRIDED });

    const report = analyzeResume({ sharding: SHARDING_STRIDED, checkpoint, current });

    assert.equal(report.decision, 'resume_with_reshard');
    assert.equal(report.stats.missingElements, 0);
    const { layout } = buildParamLayout(model.params);
    for (const param of layout) {
      const items = report.reshardPlan.tensorMomentItems.filter(
        (item) => item.param === param.name && item.moment === 'exp_avg',
      );
      assert.equal(items.length, param.numel);
      for (const item of items) {
        assert.equal(item.sourceRank, item.globalStart % 32);
        assert.equal(item.targetRank, item.globalStart % 48);
        assert.equal(item.sharding, SHARDING_STRIDED);
      }
    }
  });
});

describe('分片丢失与重叠', () => {
  it('丢失旧 shard 时标记缺失坐标，决策为部分状态重置', () => {
    const model = buildDemoModel();
    const checkpoint = dropShards(buildSyntheticCheckpoint({ model, worldSize: 32 }), [7, 8]);
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.deepEqual(report.shardHealth.lostShardRanks, [7, 8]);
    assert.ok(report.stats.missingElements > 0);
    assert.equal(report.decision, 'resume_with_partial_state_reset');
    assert.ok(report.warnings.some((warning) => warning.reason === 'lost_shards'));

    const totalNumel = buildParamLayout(model.params).total;
    const expectedMissingElements = report.missingStates
      .reduce((sum, item) => sum + (item.globalEnd - item.globalStart), 0);
    assert.ok(expectedMissingElements <= totalNumel * 2);
    assert.ok(report.missingSummary.every((item) => item.missingElements > 0));
  });

  it('重叠区域校验和一致时安全去重，不产生冲突', () => {
    const model = buildDemoModel();
    const base = buildSyntheticCheckpoint({ model, worldSize: 32 });
    const checkpoint = structuredClone(base);
    const target = checkpoint.shards.find((shard) => shard.rank === 0);
    const donorEntries = base.shards
      .flatMap((shard) => shard.entries)
      .filter((entry) => entry.globalStart !== undefined && entry.globalStart === 0);
    target.entries.push(...donorEntries.map((entry) => ({ ...entry })));
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.equal(report.stats.overlapConflictCount, 0);
    assert.equal(report.stats.missingElements, 0);
    const duplicatedItems = report.reshardPlan.tensorMomentItems.filter((item) => item.duplicated);
    assert.ok(duplicatedItems.length > 0);
    assert.ok(duplicatedItems.every((item) => item.sourceRank === 0 || item.sourceRank === 1));
  });

  it('重叠区域校验和冲突时该坐标被排除并要求重置', () => {
    const model = buildDemoModel();
    const base = buildSyntheticCheckpoint({ model, worldSize: 32 });
    const target = base.shards.find((shard) => shard.rank === 0);
    const donorEntries = base.shards
      .flatMap((shard) => shard.entries)
      .filter((entry) => entry.globalStart !== undefined && entry.globalStart === 0 && entry.moment === 'exp_avg');
    target.entries.push(
      ...donorEntries
        .map((entry) => ({ ...entry, checksum: `${entry.checksum}#tampered` })),
    );
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint: base, current });

    assert.ok(report.stats.overlapConflictCount > 0);
    assert.ok(report.resetRequiredParams.some((item) => item.reasons.includes('overlap_conflict')));
    assert.notEqual(report.decision, 'resume_with_reshard');
  });

 it('篡改单个 shard 的校验和在无重叠时不触发冲突，但丢失覆盖会被检测', () => {
    const model = buildDemoModel();
    const checkpoint = corruptChecksum(
      buildSyntheticCheckpoint({ model, worldSize: 32 }),
      model.params[0].name,
      'exp_avg',
      0,
    );
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.equal(report.stats.overlapConflictCount, 0);
    assert.equal(report.stats.missingElements, 0);
    const tampered = report.reshardPlan.tensorMomentItems.find(
      (item) => item.param === model.params[0].name && item.moment === 'exp_avg' && item.sourceRank === 0,
    );
    assert.equal(tampered.checksum, 'corrupted-checksum');
  });

  it('重复 shard 文件会被记录为健康告警', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model, worldSize: 4 });
    checkpoint.shards.push({ ...checkpoint.shards[0], shardId: 'shard-0-copy.meta.json' });
    const current = buildCurrentConfig({ worldSize: 6, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.deepEqual(report.shardHealth.duplicateShards.map((item) => item.rank), [0]);
    assert.equal(report.stats.missingElements, 0);
  });

  it('越界/未知 entry 被标记为 malformed，不污染正常坐标', () => {
    const model = buildDemoModel();
    const checkpoint = addMalformedEntry(
      buildSyntheticCheckpoint({ model, worldSize: 32 }),
      0,
      { param: model.params[0].name, moment: 'exp_avg', globalStart: 0, globalEnd: model.params[0].shape[0] * model.params[0].shape[1] + 10, checksum: 'bad' },
    );
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.ok(report.shardHealth.malformed.some((defect) => defect.reason === 'range_out_of_bounds'));
    assert.ok(report.resetRequiredParams.some((item) => item.reasons.includes('malformed_shard_entry')));
  });

  it('checkpoint 配置引用保持稳定，便于测试直接构造', () => {
    const model = buildDemoModel();
    const config = buildCheckpointConfig(model);
    assert.equal(config.optimizer, 'adamw');
    assert.equal(config.groups.length, 3);
  });
});
