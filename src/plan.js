import {
  SHARDING_CHUNK,
  SHARDING_STRIDED,
  chunkSize,
  chunkRangeForRank,
  intersectRanges,
} from './sharding.js';

const keyOf = (param, moment) => `${param}\u0000${moment}`;

// 为每个新 rank 生成从旧 shard 拷贝/跳过的映射计划。
// chunk 布局：每个新 rank 拥有一个连续区间，按覆盖段切分即可。
// strided 布局：每个新 rank 拥有单元素运行段，逐点映射。
export function buildPlan({
  layout,
  intervals,
  tensorMoments,
  newWorldSize,
  oldWorldSize,
  sharding,
}) {
  const planItems = [];
  const missingStates = [];

  for (const param of layout) {
    for (const moment of tensorMoments) {
      const key = keyOf(param.name, moment);
      const segments = intervals.get(key) ?? [];
      const usable = segments.filter((segment) => segment.status === 'usable');

      if (sharding === SHARDING_CHUNK) {
        buildChunkItems(param, moment, usable, newWorldSize, planItems, missingStates);
      } else {
        buildStridedItems(param, moment, usable, newWorldSize, oldWorldSize, planItems, missingStates);
      }
    }
  }

  planItems.sort((a, b) => {
    if (a.param !== b.param) return a.param.localeCompare(b.param);
    if (a.moment !== b.moment) return a.moment.localeCompare(b.moment);
    if (a.targetRank !== b.targetRank) return a.targetRank - b.targetRank;
    return a.globalStart - b.globalStart;
  });

  missingStates.sort((a, b) => {
    if (a.param !== b.param) return a.param.localeCompare(b.param);
    if (a.moment !== b.moment) return a.moment.localeCompare(b.moment);
    return a.globalStart - b.globalStart;
  });

  return { planItems, missingStates };
}

function buildChunkItems(param, moment, usable, newWorldSize, planItems, missingStates) {
  for (let rank = 0; rank < newWorldSize; rank += 1) {
    const owned = chunkRangeForRank(rank, newWorldSize, param.numel);
    if (owned.start >= owned.end) {
      continue;
    }
    const targetChunkSize = chunkSize(param.numel, newWorldSize);
    const targetLocalStart = owned.start - rank * targetChunkSize;
    let coveredLength = 0;

    for (const segment of usable) {
      const overlap = intersectRanges(segment.start, segment.end, owned.start, owned.end);
      if (!overlap) {
        continue;
      }
      const localStart = targetLocalStart + (overlap.start - owned.start);
      planItems.push({
        param: param.name,
        moment,
        targetRank: rank,
        globalStart: overlap.start,
        globalEnd: overlap.end,
        sourceRank: segment.sourceRank,
          sourceLocalStart: segment.sourceLocalStart + (overlap.start - segment.start),
          sourceLocalEnd: segment.sourceLocalEnd - (segment.end - overlap.end),
        targetLocalStart: localStart,
        targetLocalEnd: localStart + (overlap.end - overlap.start),
        sharding: SHARDING_CHUNK,
        duplicated: segment.duplicated,
        checksum: segment.checksum,
      });
      coveredLength += overlap.end - overlap.start;
    }

    if (coveredLength < owned.end - owned.start) {
      collectMissing(usable, owned, param.name, moment, rank, missingStates);
    }
  }
}

function buildStridedItems(param, moment, usable, newWorldSize, oldWorldSize, planItems, missingStates) {
  // strided 旧布局中每个全局点唯一属于 rank = globalIndex % oldWorldSize，
  // 直接把可用段按起点建索引，避免对每个新 rank 线性扫描。
  const usableByStart = new Map();
  for (const segment of usable) {
    usableByStart.set(segment.start, segment);
  }

  for (let globalIndex = 0; globalIndex < param.numel; globalIndex += 1) {
    const targetRank = globalIndex % newWorldSize;
    const targetLocal = Math.floor(globalIndex / newWorldSize);
    const segment = usableByStart.get(globalIndex);
    if (!segment) {
      missingStates.push({
        param: param.name,
        moment,
        globalStart: globalIndex,
        globalEnd: globalIndex + 1,
        expectedOldRank: globalIndex % oldWorldSize,
        targetRank,
      });
      continue;
    }
    planItems.push({
      param: param.name,
      moment,
      targetRank,
      globalStart: globalIndex,
      globalEnd: globalIndex + 1,
      sourceRank: segment.sourceRank,
      sourceLocalStart: (globalIndex - segment.sourceRank) / oldWorldSize,
      sourceLocalEnd: (globalIndex - segment.sourceRank) / oldWorldSize + 1,
      targetLocalStart: targetLocal,
      targetLocalEnd: targetLocal + 1,
      sharding: SHARDING_STRIDED,
      duplicated: segment.duplicated,
      checksum: segment.checksum,
    });
  }
}

function collectMissing(usable, owned, paramName, moment, targetRank, missingStates) {
  let cursor = owned.start;
  const sorted = [...usable].sort((a, b) => a.start - b.start);
  for (const segment of sorted) {
    if (segment.end <= cursor) {
      continue;
    }
    if (segment.start > cursor) {
      const gapEnd = Math.min(segment.start, owned.end);
      if (gapEnd > cursor) {
        missingStates.push({
          param: paramName,
          moment,
          globalStart: cursor,
          globalEnd: gapEnd,
          targetRank,
        });
      }
    }
    cursor = Math.max(cursor, Math.min(segment.end, owned.end));
    if (cursor >= owned.end) {
      break;
    }
  }
  if (cursor < owned.end) {
    missingStates.push({
      param: paramName,
      moment,
      globalStart: cursor,
      globalEnd: owned.end,
      targetRank,
    });
  }
}

export function summarizeMissing(missingStates) {
  const byParam = new Map();
  for (const item of missingStates) {
    const key = keyOf(item.param, item.moment);
    const current = byParam.get(key) ?? { param: item.param, moment: item.moment, missingElements: 0, ranges: 0 };
    current.missingElements += item.globalEnd - item.globalStart;
    current.ranges += 1;
    byParam.set(key, current);
  }
  return [...byParam.values()].sort((a, b) => a.param.localeCompare(b.param) || a.moment.localeCompare(b.moment));
}
