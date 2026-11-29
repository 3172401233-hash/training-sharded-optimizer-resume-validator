#!/usr/bin/env node
import { readFile } from 'node:fs/promises';
import { analyzeResume } from './src/analyze.js';
import { demoInput } from './src/fixtures.js';

async function main() {
  const args = process.argv.slice(2);
  let input;

  if (args.includes('--demo') || args.length === 0) {
    input = demoInput();
  } else if (args[0] === '--help' || args[0] === '-h') {
    process.stdout.write(
      [
        '用法:',
        '  node cli.js --demo              运行内置 32 -> 48 合成示例',
        '  node cli.js <input.json>        读取分析输入并输出 JSON 报告',
        '',
        '该工具只消费分片元数据与校验和，不加载任何真实优化器张量。',
        '',
      ].join('\n'),
    );
    return;
  } else {
    const raw = await readFile(args[0], 'utf8');
    input = JSON.parse(raw);
  }

  const report = analyzeResume(input);
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  process.exitCode = report.decision === 'restart_training' ? 2 : 0;
}

main().catch((error) => {
  if (error?.code === 'EPIPE') {
    return;
  }
  process.stderr.write(`分析失败: ${error.message}\n`);
  process.exit(1);
});
