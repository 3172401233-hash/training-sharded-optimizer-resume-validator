// checkpoint 格式版本与优化器族兼容性判断（纯元数据，不反序列化任何张量）。

export const CURRENT_FORMAT_VERSION = '2.1.0';

const SUPPORTED_MAJOR_VERSIONS = new Set([1, 2]);

// 记录已知的跨版本 moment 重命名规则；未知优化器/版本组合走保守策略。
const MOMENT_RENAMES = {
  '1->2': {
    exp_avg: 'exp_avg',
    exp_avg_sq: 'exp_avg_sq',
  },
};

export function parseSemver(version) {
  if (typeof version !== 'string') {
    return null;
  }
  const match = /^v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$/.exec(version.trim());
  if (!match) {
    return null;
  }
  return {
    major: Number(match[1]),
    minor: Number(match[2]),
    patch: Number(match[3]),
    raw: version,
  };
}

export function checkCheckpointVersion(checkpoint) {
  const parsed = parseSemver(checkpoint?.formatVersion);
  if (!parsed) {
    return {
      compatible: false,
      fatal: true,
      reason: 'unparseable_checkpoint_version',
      message: `无法解析 checkpoint.formatVersion=${String(checkpoint?.formatVersion)}，必须重启训练`,
      checkpointVersion: checkpoint?.formatVersion ?? null,
      currentVersion: CURRENT_FORMAT_VERSION,
    };
  }

  if (!SUPPORTED_MAJOR_VERSIONS.has(parsed.major)) {
    return {
      compatible: false,
      fatal: true,
      reason: 'unsupported_major_version',
      message: `checkpoint 主版本 ${parsed.raw} 不受支持，无法安全恢复`,
      checkpointVersion: parsed.raw,
      currentVersion: CURRENT_FORMAT_VERSION,
    };
  }

  const current = parseSemver(CURRENT_FORMAT_VERSION);
  const compatible = parsed.major === current.major;
  return {
    compatible,
    fatal: false,
    reason: parsed.major < current.major ? 'major_upgrade_with_known_migration' : 'compatible',
    migrationAvailable: parsed.major < current.major,
    message: parsed.major < current.major
      ? `checkpoint v${parsed.major} -> v${current.major} 存在已知 moment 迁移规则`
      : '版本兼容',
    checkpointVersion: parsed.raw,
    currentVersion: CURRENT_FORMAT_VERSION,
    momentRenames: MOMENT_RENAMES[`${parsed.major}->${current.major}`] ?? null,
  };
}

const OPTIMIZER_FAMILIES = {
  adamw: { family: 'adam', tensorMoments: ['exp_avg', 'exp_avg_sq'], scalarMoments: ['step'] },
  adam: { family: 'adam', tensorMoments: ['exp_avg', 'exp_avg_sq'], scalarMoments: ['step'] },
  adamw8bit: { family: 'adam', tensorMoments: ['exp_avg', 'exp_avg_sq'], scalarMoments: ['step'] },
  sgd: { family: 'sgd', tensorMoments: ['momentum_buffer'], scalarMoments: ['step'] },
};

export function describeOptimizer(name) {
  if (typeof name !== 'string' || name.length === 0) {
    throw new TypeError('optimizer 名称必须是非空字符串');
  }
  return OPTIMIZER_FAMILIES[name.toLowerCase()] ?? null;
}

export function checkOptimizerCompatibility(checkpoint, current) {
  const oldName = checkpoint?.config?.optimizer;
  const newName = current?.config?.optimizer;
  const oldOptimizer = describeOptimizer(oldName);
  const newOptimizer = describeOptimizer(newName);

  if (!oldOptimizer || !newOptimizer) {
    return {
      compatible: false,
      fatal: true,
      reason: 'unknown_optimizer',
      oldOptimizer: oldName ?? null,
      newOptimizer: newName ?? null,
      message: '未知优化器类型，拒绝猜测 moment 语义，必须重启训练',
    };
  }

  if (oldOptimizer.family !== newOptimizer.family) {
    return {
      compatible: false,
      fatal: true,
      reason: 'optimizer_family_change',
      oldOptimizer: oldName,
      newOptimizer: newName,
      message: `优化器族 ${oldOptimizer.family} -> ${newOptimizer.family}，moment 语义不兼容`,
    };
  }

  return {
    compatible: true,
    fatal: false,
    reason: oldName === newName ? 'same_optimizer' : 'same_family',
    oldOptimizer: oldName,
    newOptimizer: newName,
    family: newOptimizer.family,
  };
}

export function resolveMoments(current, overrideMoments) {
  if (overrideMoments) {
    return {
      tensorMoments: [...new Set(overrideMoments.tensor ?? [])],
      scalarMoments: [...new Set(overrideMoments.scalar ?? [])],
    };
  }
  const optimizer = describeOptimizer(current?.config?.optimizer);
  if (!optimizer) {
    throw new TypeError(`无法推断优化器 ${current?.config?.optimizer} 的 moment 列表，请显式传入 moments`);
  }
  return {
    tensorMoments: [...optimizer.tensorMoments],
    scalarMoments: [...optimizer.scalarMoments],
  };
}
