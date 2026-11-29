import {
  SHARDING_CHUNK,
  SHARDING_STRIDED,
  buildParamLayout,
  chunkRangeForRank,
} from './sharding.js';

export const DEFAULT_MOMENTS = {
  tensor: ['exp_avg', 'exp_avg_sq'],
  scalar: ['step'],
};

export function buildDemoModel() {
  return {
    params: [
      { name: 'embed.weight', shape: [128, 64] },
      { name: 'layers.0.linear.weight', shape: [64, 64] },
      { name: 'layers.0.linear.bias', shape: [64] },
      { name: 'layers.1.linear.weight', shape: [64, 32] },
      { name: 'layers.1.linear.bias', shape: [32] },
      { name: 'head.weight', shape: [10, 32] },
    ],
    groups: [
      {
        id: 'g-embed',
        name: 'embedding',
        params: ['embed.weight'],
        options: { lr: 0.001, weight_decay: 0.0 },
      },
      {
        id: 'g-decay',
        name: 'decay',
        params: ['layers.0.linear.weight', 'layers.1.linear.weight', 'head.weight'],
        options: { lr: 0.001, weight_decay: 0.1 },
      },
      {
        id: 'g-no-decay',
        name: 'no-decay',
        params: ['layers.0.linear.bias', 'layers.1.linear.bias'],
        options: { lr: 0.001, weight_decay: 0.0 },
      },
    ],
  };
}

export function buildCurrentConfig({ worldSize, model, optimizer = 'adamw', sharding = SHARDING_CHUNK, groupOverrides }) {
  const groups = groupOverrides ? model.groups.map((group) => groupOverrides[group.id] ?? group) : model.groups;
  return {
    worldSize,
    sharding,
    config: {
      optimizer,
      groups,
    },
    params: model.params,
  };
}

export function buildCheckpointConfig(model, { optimizer = 'adamw', groupOverrides } = {}) {
  const groups = groupOverrides ? model.groups.map((group) => groupOverrides[group.id] ?? group) : model.groups;
  return {
    optimizer,
    groups,
  };
}

function checksumOf(paramName, moment, rank, globalStart, tag) {
  return `${tag ?? 'ckpt'}:${paramName}:${moment}:${rank}:${globalStart}`;
}

// 生成按全局坐标正确分片的合成 checkpoint（仅元数据）。
export function buildSyntheticCheckpoint({
  model,
  worldSize,
  optimizer = 'adamw',
  sharding = SHARDING_CHUNK,
  formatVersion = '2.0.0',
  moments = DEFAULT_MOMENTS,
  checksumTag,
}) {
  const { layout } = buildParamLayout(model.params);
  const shards = [];

  for (let rank = 0; rank < worldSize; rank += 1) {
    const entries = [];
    for (const param of layout) {
      const ranges = sharding === SHARDING_CHUNK
        ? [chunkRangeForRank(rank, worldSize, param.numel)].filter((range) => range.start < range.end)
        : buildStridedRanges(rank, worldSize, param.numel);

      for (const range of ranges) {
        for (const moment of moments.tensor) {
          entries.push({
            param: param.name,
            moment,
            globalStart: range.start,
            globalEnd: range.end,
            checksum: checksumOf(param.name, moment, rank, range.start, checksumTag),
          });
        }
      }
      for (const moment of moments.scalar) {
        entries.push({
          param: param.name,
          moment,
          checksum: `${checksumTag ?? 'ckpt'}:${param.name}:${moment}`,
          value: 42,
        });
      }
    }
    shards.push({ rank, shardId: `shard-${rank}.meta.json`, entries });
  }

  return {
    formatVersion,
    worldSize,
    sharding,
    config: buildCheckpointConfig(model, { optimizer }),
    params: model.params.map((param) => ({ name: param.name, shape: [...param.shape] })),
    shards,
  };
}

function buildStridedRanges(rank, worldSize, total) {
  const ranges = [];
  for (let globalIndex = rank; globalIndex < total; globalIndex += worldSize) {
    ranges.push({ start: globalIndex, end: globalIndex + 1 });
  }
  return ranges;
}

export function dropShards(checkpoint, ranks) {
  const removed = new Set(ranks);
  return {
    ...checkpoint,
    shards: checkpoint.shards.filter((shard) => !removed.has(shard.rank)),
  };
}

// 模拟“按旧 shard 序号错误拼接”：把条目搬到错误 rank 上，制造坐标/属主不一致。
export function rotateShardRanks(checkpoint, shift = 1) {
  return {
    ...checkpoint,
    shards: checkpoint.shards.map((shard) => ({
      ...shard,
      rank: (shard.rank + shift) % checkpoint.worldSize,
      entries: shard.entries.map((entry) => ({ ...entry })),
    })),
  };
}

export function corruptChecksum(checkpoint, paramName, moment, rank, replacement = 'corrupted-checksum') {
  return {
    ...checkpoint,
    shards: checkpoint.shards.map((shard) => {
      if (shard.rank !== rank) {
        return shard;
      }
      return {
        ...shard,
        entries: shard.entries.map((entry) => (
          entry.param === paramName && entry.moment === moment
            ? { ...entry, checksum: replacement }
            : entry
        )),
      };
    }),
  };
}

export function addMalformedEntry(checkpoint, rank, entry) {
  return {
    ...checkpoint,
    shards: checkpoint.shards.map((shard) => (
      shard.rank === rank ? { ...shard, entries: [...shard.entries, entry] } : shard
    )),
  };
}

export function demoInput(overrides = {}) {
  const model = buildDemoModel();
  const checkpoint = overrides.checkpoint ?? buildSyntheticCheckpoint({
    model,
    worldSize: overrides.oldWorldSize ?? 32,
    sharding: overrides.sharding ?? SHARDING_CHUNK,
  });
  const current = buildCurrentConfig({
    worldSize: overrides.newWorldSize ?? 48,
    model,
    sharding: overrides.sharding ?? SHARDING_CHUNK,
    groupOverrides: overrides.groupOverrides,
  });
  return {
    sharding: overrides.sharding ?? SHARDING_CHUNK,
    checkpoint,
    current,
    moments: DEFAULT_MOMENTS,
  };
}
