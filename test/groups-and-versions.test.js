import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { analyzeResume } from '../src/analyze.js';
import {
  buildCurrentConfig,
  buildDemoModel,
  buildSyntheticCheckpoint,
  dropShards,
} from '../src/fixtures.js';
import { SHARDING_CHUNK } from '../src/sharding.js';

describe('参数组变化', () => {
  it('参数迁移到新参数组：moment 可恢复，仅产生告警', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model, worldSize: 32 });
    const movedModel = {
      ...model,
      groups: model.groups.map((group) => {
        if (group.id !== 'g-no-decay') return group;
        return { ...group, params: group.params.filter((name) => name !== 'layers.0.linear.bias') };
      }).map((group) => {
        if (group.id !== 'g-decay') return group;
        return { ...group, params: [...group.params, 'layers.0.linear.bias'] };
      }),
    };
    const current = buildCurrentConfig({ worldSize: 48, model: movedModel });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.deepEqual(report.groupDiff.movedParams, [
      { param: 'layers.0.linear.bias', fromGroup: 'g-no-decay', toGroup: 'g-decay' },
    ]);
    assert.equal(report.decision, 'resume_with_reshard');
    assert.ok(report.warnings.some((warning) => warning.reason === 'params_moved_between_groups'));
  });

  it('参数组超参漂移：moment 保留、超参按新配置生效', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model, worldSize: 32 });
    const current = buildCurrentConfig({
      worldSize: 48,
      model,
      groupOverrides: {
        'g-decay': {
          id: 'g-decay',
          name: 'decay',
          params: model.groups.find((group) => group.id === 'g-decay').params,
          options: { lr: 0.0005, weight_decay: 0.1 },
        },
      },
    });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.ok(report.groupDiff.optionChanges.some((change) => change.option === 'lr'));
    assert.equal(report.decision, 'resume_with_reshard');
    assert.ok(report.warnings.some((warning) => warning.reason === 'optimizer_option_changed'));
  });

  it('新增参数无历史状态：零初始化，其余参数正常恢复', () => {
    const baseModel = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model: baseModel, worldSize: 32 });
    const grownModel = {
      params: [...baseModel.params, { name: 'head.bias', shape: [10] }],
      groups: baseModel.groups.map((group) => (
        group.id === 'g-no-decay'
          ? { ...group, params: [...group.params, 'head.bias'] }
          : group
      )),
    };
    const current = buildCurrentConfig({ worldSize: 48, model: grownModel });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.deepEqual(report.groupDiff.addedParams, [{ param: 'head.bias', groupId: 'g-no-decay' }]);
    const headBias = report.paramStatus.find((status) => status.param === 'head.bias');
    assert.equal(headBias.fullyRecoverable, false);
    assert.deepEqual(headBias.reasons, ['new_param_no_state', 'partial_missing_state']);
    assert.ok(report.recoverableParams.includes('embed.weight'));
    assert.ok(!report.recoverableParams.includes('head.bias'));
  });

  it('删除参数：旧状态被忽略，不阻塞其余参数恢复', () => {
    const baseModel = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model: baseModel, worldSize: 32 });
    const shrunkModel = {
      params: baseModel.params.filter((param) => param.name !== 'head.weight'),
      groups: baseModel.groups.map((group) => ({
        ...group,
        params: group.params.filter((name) => name !== 'head.weight'),
      })),
    };
    const current = buildCurrentConfig({ worldSize: 48, model: shrunkModel });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.deepEqual(report.groupDiff.removedParams, [{ param: 'head.weight', groupId: 'g-decay' }]);
    assert.equal(report.decision, 'resume_with_reshard');
    assert.ok(report.warnings.some((warning) => warning.reason === 'removed_params'));
  });

  it('参数形状变化：旧坐标失效，该参数必须重启状态', () => {
    const baseModel = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model: baseModel, worldSize: 32 });
    const reshapedModel = {
      ...baseModel,
      params: baseModel.params.map((param) => (
        param.name === 'head.weight' ? { name: 'head.weight', shape: [20, 32] } : param
      )),
    };
    const current = buildCurrentConfig({ worldSize: 48, model: reshapedModel });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.deepEqual(report.groupDiff.shapeChanges, [
      { param: 'head.weight', oldShape: [10, 32], newShape: [20, 32] },
    ]);
    assert.equal(report.decision, 'resume_with_partial_state_reset');
    assert.ok(report.restartRequired.some((item) => item.param === 'head.weight' && item.reason === 'shape_changed'));
    assert.ok(report.recoverableParams.includes('embed.weight'));
  });
});

describe('跨版本与优化器恢复', () => {
  it('checkpoint v1 到当前 v2：存在迁移规则，按兼容处理并告警', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model, worldSize: 32, formatVersion: '1.5.2' });
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.equal(report.versionCheck.fatal, false);
    assert.equal(report.versionCheck.migrationAvailable, true);
    assert.ok(report.warnings.some((warning) => warning.reason === 'version_migration'));
    assert.equal(report.decision, 'resume_with_reshard');
  });

  it('未知/损坏的格式版本：必须整体重启训练', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model, worldSize: 32, formatVersion: 'totally-unknown' });
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.equal(report.decision, 'restart_training');
    assert.ok(report.restartRequired.some((item) => item.reason === 'unparseable_checkpoint_version'));
  });

  it('不受支持的主版本：必须整体重启训练', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model, worldSize: 32, formatVersion: '9.0.0' });
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.equal(report.decision, 'restart_training');
    assert.ok(report.restartRequired.some((item) => item.reason === 'unsupported_major_version'));
  });

  it('adam -> adamw 同属 adam 族：moment 可复用', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model, worldSize: 32, optimizer: 'adam' });
    const current = buildCurrentConfig({ worldSize: 48, model, optimizer: 'adamw' });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.equal(report.optimizerCheck.compatible, true);
    assert.equal(report.decision, 'resume_with_reshard');
    assert.ok(report.warnings.some((warning) => warning.reason === 'optimizer_implementation_changed'));
  });

  it('adamw -> sgd 优化器族变化：必须整体重启', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model, worldSize: 32, optimizer: 'adamw' });
    const current = buildCurrentConfig({ worldSize: 48, model, optimizer: 'sgd' });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.equal(report.decision, 'restart_training');
    assert.ok(report.restartRequired.some((item) => item.reason === 'optimizer_family_change'));
  });

  it('未知优化器拒绝猜测 moment 语义', () => {
    const model = buildDemoModel();
    const checkpoint = buildSyntheticCheckpoint({ model, worldSize: 32 });
    checkpoint.config.optimizer = 'mystery-opt';
    const current = buildCurrentConfig({ worldSize: 48, model });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current, moments: undefined });

    assert.equal(report.decision, 'restart_training');
    assert.ok(report.restartRequired.some((item) => item.reason === 'unknown_optimizer'));
  });
});

describe('shard 丢失组合场景', () => {
  it('丢失 shard 叠加新增参数：分别给出部分重置与零初始化', () => {
    const baseModel = buildDemoModel();
    const checkpoint = dropShards(buildSyntheticCheckpoint({ model: baseModel, worldSize: 32 }), [3]);
    const grownModel = {
      params: [...baseModel.params, { name: 'head.bias', shape: [10] }],
      groups: baseModel.groups.map((group) => (
        group.id === 'g-no-decay'
          ? { ...group, params: [...group.params, 'head.bias'] }
          : group
      )),
    };
    const current = buildCurrentConfig({ worldSize: 48, model: grownModel });

    const report = analyzeResume({ sharding: SHARDING_CHUNK, checkpoint, current });

    assert.deepEqual(report.shardHealth.lostShardRanks, [3]);
    assert.equal(report.decision, 'resume_with_partial_state_reset');
    assert.ok(report.warnings.some((warning) => warning.reason === 'lost_shards'));
    assert.ok(report.warnings.some((warning) => warning.reason === 'new_params'));
    const headBias = report.paramStatus.find((status) => status.param === 'head.bias');
    assert.equal(headBias.fullyRecoverable, false);
  });
});
