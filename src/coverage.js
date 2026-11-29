import {
  SHARDING_CHUNK,
  SHARDING_STRIDED,
  chunkRangeForRank,
  findParam,
  intersectRanges,
} from './sharding.js';

const keyOf = (param, moment) => `${param}\u0000${moment}`;

function pushDefect(bucket, defect) {
  bucket.push(defect);
}

// 从旧 checkpoint 的 shard 条目构建每个 (参数, moment) 的全局覆盖段。
// 不读取任何张量数据，只消费元数据与校验和。
export function buildCoverage({ checkpoint, layout, tensorMoments, scalarMoments, sharding, oldWorldSize, ignoredParams }) {
  const intervals = new Map();
  const scalarSources = new Map();
  const pieces = new Map();
  const malformed = [];
  const duplicateShards = [];
  const overlapConflicts = [];
  const seenRanks = new Set();

  const tensorMomentSet = new Set(tensorMoments);
  const scalarMomentSet = new Set(scalarMoments);
  const ignored = new Set(ignoredParams ?? []);

  const recordPiece = (param, moment, start, end, source) => {
    const key = keyOf(param, moment);
    if (!pieces.has(key)) {
      pieces.set(key, []);
    }
    pieces.get(key).push({ start, end, ...source });
  };

  for (const shard of checkpoint.shards ?? []) {
    const rank = shard?.rank;
    if (!Number.isInteger(rank) || rank < 0 || rank >= oldWorldSize) {
      pushDefect(malformed, {
        reason: 'bad_shard_rank',
        rank,
        message: `shard rank 越界（oldWorldSize=${oldWorldSize}）`,
      });
      continue;
    }
    if (seenRanks.has(rank)) {
      pushDefect(duplicateShards, {
        reason: 'duplicate_shard',
        rank,
        message: `rank ${rank} 出现多个 shard 文件`,
      });
    }
    seenRanks.add(rank);

    for (const entry of shard.entries ?? []) {
      const param = findParam(layout, entry?.param);
      if (!param) {
        if (ignored.has(entry?.param)) {
          continue;
        }
        pushDefect(malformed, {
          reason: 'unknown_param',
          rank,
          param: entry?.param ?? null,
          moment: entry?.moment ?? null,
        });
        continue;
      }
      const moment = entry?.moment;
      const isScalar = scalarMomentSet.has(moment);
      const isTensor = tensorMomentSet.has(moment);
      if (!isScalar && !isTensor) {
        pushDefect(malformed, {
          reason: 'unknown_moment',
          rank,
          param: param.name,
          moment: moment ?? null,
        });
        continue;
      }

      if (isScalar) {
        const key = keyOf(param.name, moment);
        if (!scalarSources.has(key)) {
          scalarSources.set(key, []);
        }
        scalarSources.get(key).push({
          rank,
          checksum: entry.checksum ?? null,
          value: entry.value ?? null,
        });
        continue;
      }

      const start = entry.globalStart;
      const end = entry.globalEnd;
      if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start || end > param.numel) {
        pushDefect(malformed, {
          reason: 'range_out_of_bounds',
          rank,
          param: param.name,
          moment,
          globalStart: start,
          globalEnd: end,
          paramNumel: param.numel,
        });
        continue;
      }

      if (sharding === SHARDING_CHUNK) {
        const owned = chunkRangeForRank(rank, oldWorldSize, param.numel);
        const overlap = intersectRanges(start, end, owned.start, owned.end);
        if (!overlap || overlap.start !== start || overlap.end !== end) {
          pushDefect(malformed, {
            reason: 'ownership_mismatch',
            rank,
            param: param.name,
            moment,
            globalStart: start,
            globalEnd: end,
            expectedStart: owned.start,
            expectedEnd: owned.end,
          });
          continue;
        }
      } else if (sharding === SHARDING_STRIDED) {
        if (start % oldWorldSize !== rank || end - start !== 1) {
          pushDefect(malformed, {
            reason: 'ownership_mismatch',
            rank,
            param: param.name,
            moment,
            globalStart: start,
            globalEnd: end,
          });
          continue;
        }
      }

      const localStart = sharding === SHARDING_CHUNK
        ? start - rank * Math.ceil(param.numel / oldWorldSize)
        : (start - rank) / oldWorldSize;
      if (sharding === SHARDING_CHUNK) {
        // 正常情况下一个 entry 恰好落在单个 shard 边界内；防御性地按边界切段。
        const chunkSizeValue = Math.ceil(param.numel / oldWorldSize);
        let segmentStart = start;
        while (segmentStart < end) {
          const ownerRank = Math.min(Math.floor(segmentStart / chunkSizeValue), oldWorldSize - 1);
          const segmentEnd = Math.min(end, (ownerRank + 1) * chunkSizeValue);
          const pieceLocalStart = segmentStart - ownerRank * chunkSizeValue;
          recordPiece(param.name, moment, segmentStart, segmentEnd, {
            rank: ownerRank,
            checksum: entry.checksum ?? null,
            localStart: pieceLocalStart,
            localEnd: pieceLocalStart + (segmentEnd - segmentStart),
          });
          segmentStart = segmentEnd;
        }
      } else {
        recordPiece(param.name, moment, start, end, {
          rank,
          checksum: entry.checksum ?? null,
          localStart,
          localEnd: localStart + (end - start),
        });
      }
    }
  }

  // 原子切段（扫描线，O(n log n)）：重叠区域逐段比较校验和，一致才视为可安全复用的重复覆盖。
  for (const [key, keyPieces] of pieces) {
    const events = [];
    for (const piece of keyPieces) {
      events.push({ at: piece.start, type: 'start', piece });
      events.push({ at: piece.end, type: 'end', piece });
    }
    events.sort((a, b) => (a.at - b.at) || (a.type === b.type ? 0 : a.type === 'end' ? -1 : 1));
    const segments = [];
    let active = [];
    let cursor = null;
    for (const event of events) {
      if (cursor !== null && event.at > cursor && active.length > 0) {
        const start = cursor;
        const end = event.at;
        const checksums = active.map((piece) => piece.checksum);
        const allHaveChecksum = checksums.every((checksum) => checksum !== null);
        const allSame = allHaveChecksum && new Set(checksums).size === 1;
        if (active.length > 1 && !allSame) {
          const [param, moment] = key.split('\u0000');
          pushDefect(overlapConflicts, {
            reason: 'checksum_mismatch',
            param,
            moment,
            globalStart: start,
            globalEnd: end,
            ranks: active.map((piece) => piece.rank).sort((a, b) => a - b),
          });
          segments.push({ start, end, status: 'conflict' });
        } else {
          const source = [...active].sort((a, b) => a.rank - b.rank)[0];
          segments.push({
            start,
            end,
            status: 'usable',
            sourceRank: source.rank,
            checksum: source.checksum,
            sourceLocalStart: source.localStart + (start - source.start),
            sourceLocalEnd: source.localEnd - (source.end - end),
            duplicated: active.length > 1,
          });
        }
      }
      if (event.type === 'end') {
        active = active.filter((piece) => piece !== event.piece);
      } else {
        active.push(event.piece);
      }
      cursor = event.at;
    }
    const merged = mergeAdjacent(segments);
    intervals.set(key, merged);
  }

  const lostShardRanks = [];
  for (let rank = 0; rank < oldWorldSize; rank += 1) {
    if (!seenRanks.has(rank)) {
      lostShardRanks.push(rank);
    }
  }

  return {
    intervals,
    scalarSources,
    malformed,
    duplicateShards,
    overlapConflicts,
    lostShardRanks,
    seenRanks,
  };
}

function mergeAdjacent(segments) {
  const merged = [];
  for (const segment of segments) {
    const previous = merged[merged.length - 1];
    const sameSource = previous
      && previous.status === segment.status
      && previous.sourceRank === segment.sourceRank
      && previous.checksum === segment.checksum;
    if (previous && sameSource && previous.end === segment.start) {
      previous.end = segment.end;
      previous.sourceLocalEnd = segment.sourceLocalEnd;
      previous.duplicated = previous.duplicated || segment.duplicated;
    } else {
      merged.push({ ...segment });
    }
  }
  return merged;
}

// 标量 moment（如 step）可能在每个 shard 各存一份，校验和一致时取最小 rank。
export function resolveScalarSources(scalarSources) {
  const resolved = new Map();
  const conflicts = [];
  for (const [key, sources] of scalarSources) {
    const withChecksum = sources.filter((source) => source.checksum !== null);
    const checksums = new Set(withChecksum.map((source) => source.checksum));
    const [param, moment] = key.split('\u0000');
    if (sources.length > 1 && (withChecksum.length !== sources.length || checksums.size !== 1)) {
      conflicts.push({ reason: 'scalar_checksum_mismatch', param, moment, ranks: sources.map((s) => s.rank) });
      resolved.set(key, { status: 'conflict' });
    } else {
      const chosen = [...sources].sort((a, b) => a.rank - b.rank)[0];
      resolved.set(key, { status: 'usable', sourceRank: chosen.rank, checksum: chosen.checksum, value: chosen.value });
    }
  }
  return { resolved, conflicts };
}
