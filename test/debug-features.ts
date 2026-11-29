// debug-features.ts — 打印各石种训练先验的均值/方差与若干测试样本的特征向量
import { FeatureExtractor, classFeatures } from '../src/dsp.js';
import { synthesizeCarving, StoneId } from '../src/synth.js';
import { STONE_IDS, KNIFE_IDS, buildStonePriors, SYNTH_GATE } from '../src/stones.js';

const SR = 48000;
const priors = buildStonePriors(SR);
const NAMES = ['logCentroid', 'hfRatio', 'lowRatio', 'midRatio', 'roughness'];
for (const p of priors) {
  console.log(p.id);
  p.mean.forEach((m, i) => console.log(`  ${NAMES[i]}: mean ${m.toFixed(3)}  std ${p.std[i].toFixed(3)}`));
}

function vec(stone: StoneId, force: number, seed: number): number[] {
  const buf = synthesizeCarving({
    stone, knife: KNIFE_IDS[seed % 3], force,
    speed: 0.8 + (seed % 5) / 10, distance: 0.5 + (seed % 10) / 10,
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
  return v.map((x) => x / frames.length);
}

console.log('\n测试样本(力度 1 / 3.3):');
for (const s of STONE_IDS) {
  for (const f of [1, 3.3]) {
    const v = vec(s, f, 9000 + Math.round(f * 10));
    console.log(`  ${s} F=${f}: ${v.map((x) => x.toFixed(2)).join('  ')}`);
  }
}
