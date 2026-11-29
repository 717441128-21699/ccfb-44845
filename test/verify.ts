// verify.ts — 验收测试,在 Node 中跑与浏览器完全相同的 DSP 代码路径:
//   1) 力度加倍,反推力度误差 ≤ 20%(全部石种 × 刀型 × 力度点)
//   2) 三种石头的声音分类正确率 ≥ 85%
//   3) 麦克风距离变化后,重新标定即恢复精度
//   4) 每帧处理耗时 + hop 时长 < 100ms(延迟预算)

import {
  FeatureExtractor, fitForceModel, estimateForce, classify, classFeatures,
  ForceModel,
} from '../src/dsp.js';

declare const process: { exit(code: number): void };
import { synthesizeCarving, StoneId, KnifeId } from '../src/synth.js';
import { STONE_IDS, KNIFE_IDS, buildStonePriors, SYNTH_GATE, STONE_META } from '../src/stones.js';

const SR = 48000;
let failures = 0;

function avg(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

/** 过一遍特征提取,取有效帧的平均响度/高频比 */
function analyze(buf: Float32Array): { rms: number; hf: number; n: number } {
  const ext = new FeatureExtractor(SR);
  ext.noiseGate = SYNTH_GATE;
  const frames = ext.push(buf).filter((f) => f.active);
  return {
    rms: avg(frames.map((f) => f.rms)),
    hf: avg(frames.map((f) => f.hfRatio)),
    n: frames.length,
  };
}

/** 模拟学员标定:轻/中/重三档 × 三种推刀速度 */
function calibrate(stone: StoneId, knife: KnifeId, distance: number, seed: number): ForceModel {
  const pts = [];
  for (const force of [1, 2, 3]) {
    for (const speed of [0.85, 1.0, 1.25]) {
      const buf = synthesizeCarving({ stone, knife, force, speed, distance, duration: 0.8, sampleRate: SR, seed: seed++ });
      const a = analyze(buf);
      pts.push({ rms: a.rms, hfRatio: a.hf, force });
    }
  }
  return fitForceModel(pts);
}

function testForces(model: ForceModel, stone: StoneId, knife: KnifeId, distance: number, seed: number) {
  const errs: number[] = [];
  const ests: { f: number; est: number }[] = [];
  for (const f of [0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.4]) {
    const buf = synthesizeCarving({
      stone, knife, force: f, distance,
      speed: 0.8 + ((seed % 7) * 0.1), duration: 0.8, sampleRate: SR, seed: seed++,
    });
    const a = analyze(buf);
    const est = estimateForce(model, a.rms, a.hf);
    errs.push(Math.abs(est - f) / f);
    ests.push({ f, est });
  }
  return { errs, ests };
}

// ---------------------------------------------------------------- 1) 力度反推精度

console.log('== 测试 1:力度反推精度(要求:误差 ≤ 20%) ==');
let worst = 0;
for (const stone of STONE_IDS) {
  const allErrs: number[] = [];
  let doubling: number[] = [];
  for (const knife of KNIFE_IDS) {
    const model = calibrate(stone, knife, 1.0, 100 + knife.length);
    const { errs, ests } = testForces(model, stone, knife, 1.0, 500);
    allErrs.push(...errs);
    // 力度加倍的跟随性:F=1.6 vs 0.8、F=3.2≈3.4 vs 1.6
    const at = (f: number) => ests.find((e) => Math.abs(e.f - f) < 0.01)!.est;
    doubling = [at(1.6) / at(0.8), at(3.4) / at(1.6)];
  }
  const max = Math.max(...allErrs);
  worst = Math.max(worst, max);
  const ok = max <= 0.2;
  if (!ok) failures++;
  console.log(
    `  ${STONE_META[stone].name}: 平均误差 ${(avg(allErrs) * 100).toFixed(1)}%,` +
    ` 最大误差 ${(max * 100).toFixed(1)}%, 加倍跟随 ×${doubling.map((d) => d.toFixed(2)).join(' / ×')} ${ok ? '✓' : '✗'}`,
  );
}
console.log(`  → 全部石种最大误差 ${(worst * 100).toFixed(1)}% ${worst <= 0.2 ? '✓ 通过' : '✗ 未达标'}`);

// ---------------------------------------------------------------- 2) 石种判别

console.log('\n== 测试 2:石种判别(要求:正确率 ≥ 85%) ==');
const priors = buildStonePriors(SR);
let correct = 0, total = 0;
const confusion = new Map<string, number>();
for (const stone of STONE_IDS) {
  let c = 0;
  const N = 40;
  for (let i = 0; i < N; i++) {
    const seed = 9000 + i * 13;
    const knife = KNIFE_IDS[i % KNIFE_IDS.length];
    const buf = synthesizeCarving({
      stone, knife,
      force: 0.8 + ((seed % 26) / 10),          // 0.8 ~ 3.3
      speed: 0.8 + ((seed % 5) / 10),
      distance: 0.5 + ((seed % 10) / 10),        // 0.5 ~ 1.4
      duration: 0.8, sampleRate: SR, seed,
    });
    const ext = new FeatureExtractor(SR);
    ext.noiseGate = SYNTH_GATE;
    const frames = ext.push(buf).filter((f) => f.active);
    const dim = classFeatures(frames[0]).length;
    const v = new Array(dim).fill(0);
    for (const f of frames) {
      const fv = classFeatures(f);
      for (let d = 0; d < dim; d++) v[d] += fv[d];
    }
    for (let d = 0; d < dim; d++) v[d] /= frames.length;
    const got = classify(priors, v).id;
    confusion.set(`${stone}→${got}`, (confusion.get(`${stone}→${got}`) ?? 0) + 1);
    if (got === stone) c++;
  }
  correct += c;
  total += N;
  console.log(`  ${STONE_META[stone].name}: ${c}/${N} (${((c / N) * 100).toFixed(0)}%)`);
}
console.log('  混淆矩阵:', [...confusion.entries()].map(([k, n]) => `${k}:${n}`).join('  '));
const acc = correct / total;
if (acc < 0.85) failures++;
console.log(`  → 总正确率 ${(acc * 100).toFixed(1)}% ${acc >= 0.85 ? '✓ 通过' : '✗ 未达标'}`);

// ---------------------------------------------------------------- 3) 麦克距离变化 + 重新标定

console.log('\n== 测试 3:麦克风距离变化后重新标定恢复精度 ==');
for (const stone of STONE_IDS) {
  const m1 = calibrate(stone, 'flat', 1.0, 300);
  const moved = testForces(m1, stone, 'flat', 0.45, 700);   // 麦克风挪远,不重新标定
  const m2 = calibrate(stone, 'flat', 0.45, 400);           // 重新标定
  const fixed = testForces(m2, stone, 'flat', 0.45, 700);
  const before = Math.max(...moved.errs), after = Math.max(...fixed.errs);
  const ok = after <= 0.2;
  if (!ok) failures++;
  console.log(
    `  ${STONE_META[stone].name}: 挪远后(未标定)最大误差 ${(before * 100).toFixed(0)}%` +
    ` → 重新标定后 ${(after * 100).toFixed(1)}% ${ok ? '✓' : '✗'}`,
  );
}

// ---------------------------------------------------------------- 4) 延迟预算

console.log('\n== 测试 4:实时性(要求:力气变化 → 曲线更新 < 100ms) ==');
{
  const buf = synthesizeCarving({ stone: 'qingtian', force: 2, duration: 5, sampleRate: SR, seed: 1 });
  const ext = new FeatureExtractor(SR);
  const t0 = performance.now();
  const frames = ext.push(buf);
  const dt = (performance.now() - t0) / frames.length;
  const hopMs = (ext.hop / SR) * 1000;
  const blockMs = (128 / SR) * 1000; // AudioWorklet 渲染块
  const budget = hopMs + blockMs + dt;
  const ok = budget < 100;
  if (!ok) failures++;
  console.log(`  hop ${hopMs.toFixed(1)}ms + worklet 块 ${blockMs.toFixed(1)}ms + 每帧计算 ${dt.toFixed(3)}ms = ${budget.toFixed(1)}ms ${ok ? '✓ 通过' : '✗ 超标'}`);
}

console.log(failures === 0 ? '\n全部验收项通过 ✓' : `\n${failures} 项未达标 ✗`);
process.exit(failures === 0 ? 0 : 1);
