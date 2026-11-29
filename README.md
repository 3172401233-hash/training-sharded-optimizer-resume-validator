# 分片优化器恢复验证器（Sharded Optimizer Resume Validator）

纯元数据工具：当训练 world size 变化（例如 32 → 48）时，验证分片优化器
checkpoint 能否安全 resume，计算新的重分片（re-shard）映射、缺失状态与必须
重启训练的条件。零依赖，仅使用 Node.js 内置能力。

## 核心问题

优化器状态（Adam 的 `exp_avg` / `exp_avg_sq` 等）按 shard 保存。直接把旧
shard 按序号拼接是错误的：world size 从 32 变成 48 后，第 `i` 个旧 shard 与
第 `i` 个新 shard 覆盖的参数坐标完全不同，会导致 moment 与参数坐标错位。

本工具只依据**参数名、形状、shard 映射、全局坐标区间和校验和**计算恢复计划，
不读取、不拼接任何真实张量数据。

## 重要说明：不加载真实优化器状态

- 输入只需要 checkpoint 的**元数据**：每个 shard 中各 entry 的参数名、
  moment 名、参数内全局坐标区间 `[globalStart, globalEnd)` 与校验和。
- 工具**不会** `require`/反序列化优化器对象，也不读取 `exp_avg` 的实际数值。
- 报告中的 `reshardPlan` 描述“从哪个旧 rank 的哪个本地偏移，拷到哪个新 rank
  的哪个本地偏移”，供真正的恢复脚本按计划搬运字节；本工具本身只做验证与规划。
- 校验和仅用于判断重叠 shard 的内容是否一致，不还原数据。

## 输入结构

顶层输入：

```json
{
  "sharding": "chunk",
  "checkpoint": {
    "formatVersion": "2.0.0",
    "worldSize": 32,
    "sharding": "chunk",
    "config": { "optimizer": "adamw", "groups": [ ... ] },
    "params": [{ "name": "embed.weight", "shape": [128, 64] }],
    "shards": [
      {
        "rank": 0,
        "entries": [
          { "param": "embed.weight", "moment": "exp_avg",
            "globalStart": 0, "globalEnd": 256, "checksum": "..." },
          { "param": "embed.weight", "moment": "step",
            "checksum": "...", "value": 42 }
        ]
      }
    ]
  },
  "current": {
    "worldSize": 48,
    "sharding": "chunk",
    "config": { "optimizer": "adamw", "groups": [ ... ] },
    "params": [{ "name": "embed.weight", "shape": [128, 64] }]
  },
  "moments": { "tensor": ["exp_avg", "exp_avg_sq"], "scalar": ["step"] }
}
```

- `sharding`：`chunk`（连续等分，rank r 拥有 `[r*ceil(P/W), (r+1)*ceil(P/W))`）
  或 `strided`（交错，rank r 拥有所有 `globalIndex % W == r` 的元素）。
- `moments` 可省略：已知优化器（adam/adamw/sgd）会自动推断 moment 列表。
- 标量 moment（如 `step`）按全 rank 复制处理。

## 输出报告

- `decision`：
  - `resume_with_reshard`：全部参数可恢复，仅需按计划重分片；
  - `resume_with_partial_state_reset`：部分参数/坐标需零初始化（含形状变化、
    丢失 shard、新增参数、重叠冲突），其余仍可 resume；
  - `restart_training`：run 级致命问题（版本无法解析/不受支持、优化器族变化
    或未知优化器），无法安全复用任何优化器状态。
- `recoverableParams`：moment 可完整或部分恢复的参数。
- `reshardPlan.tensorMomentItems`：逐区间映射计划，包含
  `sourceRank`、`sourceLocalStart/End`、`targetRank`、`targetLocalStart/End`。
- `reshardPlan.scalarMomentItems`：标量 moment 到每个新 rank 的广播计划。
- `missingStates` / `missingSummary`：没有任何旧 shard 覆盖、必须零初始化的
  参数坐标。
- `restartRequired`：必须整体或按参数重启训练的项及原因。
- `shardHealth`：丢失 shard、重复 shard、重叠冲突、畸形 entry。
- `groupDiff` / `versionCheck` / `optimizerCheck`：参数组、格式版本、优化器
  兼容性结论。

## 处理的场景

- **world size 变化（32 → 48）**：按全局坐标重算新分片，跨 rank 重新映射。
- **参数组变化**：新增参数（零初始化）、删除参数（忽略旧状态）、参数跨组
  迁移（moment 保留、套用新超参）、超参漂移（moment 保留）。
- **分片重叠**：校验和一致 → 安全去重；不一致 → 冲突坐标必须重置。
- **丢失 shard**：精确计算缺失坐标区间，决策降级为部分状态重置。
- **错误拼接防护**：entry 与属主坐标不一致时标记 `ownership_mismatch`，
  拒绝静默错位。
- **跨版本恢复**：受支持主版本且存在迁移规则 → 兼容并告警；无法解析或主版本
  不受支持 → 必须重启。
- **优化器族变化**：同族（如 adam → adamw）可复用 moment；跨族
  （adamw → sgd）或未知优化器 → 必须重启。
- **参数形状变化**：旧坐标语义失效，该参数的优化器状态必须从零初始化，
  决策降级为部分状态重置，其余参数不受影响。

## 使用方式

```bash
# 内置合成示例（32 -> 48，完整可恢复）
node cli.js --demo

# 读取元数据输入文件
node cli.js examples/input-lost-shard.json

# 运行测试
node --test
```

程序退出码：`0` 可恢复（含部分重置），`2` 必须重启训练，`1` 输入错误。

## 代码结构

- `src/sharding.js`：形状/坐标、chunk 与 strided 分片数学。
- `src/coverage.js`：从 shard 元数据构建全局覆盖图，检测重叠冲突、畸形 entry、
  丢失 shard（O(n log n) 扫描线）。
- `src/plan.js`：按新 world size 生成重分片计划与缺失区间。
- `src/groups.js`：参数组快照对比。
- `src/versions.js`：checkpoint 格式版本与优化器族兼容性。
- `src/analyze.js`：主分析器，串联全部检查并产出报告。
- `src/fixtures.js`：合成 checkpoint/模型夹具（仅元数据，无真实张量）。
- `test/`：基于 `node:test` 的测试，覆盖 32→48、参数组变化、shard 丢失、
  重叠冲突、跨版本与优化器变化。
