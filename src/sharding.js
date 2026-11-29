// 分片坐标计算：所有重映射都基于参数在扁平缓冲中的全局坐标，
// 而不是按旧 shard 的序号拼接（按序号拼接正是 world size 变化时错位的根因）。

export const SHARDING_CHUNK = 'chunk';
export const SHARDING_STRIDED = 'strided';

export function numel(shape) {
  if (!Array.isArray(shape) || shape.length === 0) {
    throw new TypeError('shape 必须是非空整数数组');
  }
  return shape.reduce((product, dim) => {
    if (!Number.isInteger(dim) || dim <= 0) {
      throw new TypeError(`非法形状维度: ${String(dim)}`);
    }
    return product * dim;
  }, 1);
}

export function buildParamLayout(params) {
  if (!Array.isArray(params) || params.length === 0) {
    throw new TypeError('params 必须是非空数组');
  }
  const layout = [];
  let offset = 0;
  for (const [paramIndex, param] of params.entries()) {
    const name = param?.name;
    if (typeof name !== 'string' || name.length === 0) {
      throw new TypeError(`params[${paramIndex}].name 必须是非空字符串`);
    }
    if (layout.some((entry) => entry.name === name)) {
      throw new TypeError(`参数名重复: ${name}`);
    }
    const size = numel(param.shape);
    layout.push({
      name,
      shape: [...param.shape],
      numel: size,
      offset,
      end: offset + size,
      paramIndex,
    });
    offset += size;
  }
  return { layout, total: offset };
}

export function findParam(layout, name) {
  return layout.find((entry) => entry.name === name) ?? null;
}

// 连续等分（FSDP/ZeRO 常见布局）：rank r 拥有 [r*ceil(P/W), (r+1)*ceil(P/W))。
export function chunkSize(total, worldSize) {
  return Math.ceil(total / worldSize);
}

export function chunkRangeForRank(rank, worldSize, total) {
  const size = chunkSize(total, worldSize);
  const start = rank * size;
  return { start, end: Math.min(start + size, total) };
}

// 交错（strided）布局：rank r 拥有所有 globalIndex % W == r 的元素。
export function stridedOwner(globalIndex, worldSize) {
  return globalIndex % worldSize;
}

export function intersectRanges(startA, endA, startB, endB) {
  const start = Math.max(startA, startB);
  const end = Math.min(endA, endB);
  return start < end ? { start, end } : null;
}

export function validateSharding(value) {
  if (value === undefined) {
    return SHARDING_CHUNK;
  }
  if (value !== SHARDING_CHUNK && value !== SHARDING_STRIDED) {
    throw new TypeError(`未知 sharding 布局: ${String(value)}`);
  }
  return value;
}
