// stones.ts — 石种元数据与"合成预训练"的石种判别先验模型。
// 没有真实录音,先验模型在启动时用合成语料训练:3 石种 × 3 刀型 × 3 档力度 × 2 种麦克距离,
// 与验收测试走的是同一条代码路径。

import { FeatureExtractor, StoneClassModel, classFeatures, trainClassModel } from './dsp.js';
import { synthesizeCarving, StoneId, KNIVES, KnifeId } from './synth.js';

export const STONE_META: Record<StoneId, { name: string; color: string; desc: string }> = {
  qingtian: { name: '青田石', color: '#3a7d5c', desc: '声脆,高频亮、颗粒细密' },
  shoushan: { name: '寿山石', color: '#b03a2e', desc: '声糯,高频暗、颗粒绵长' },
  balin:    { name: '巴林石', color: '#8e6b3a', desc: '声涩,中频突出、颗粒粗而不匀' },
};

export const STONE_IDS = Object.keys(STONE_META) as StoneId[];
export const KNIFE_IDS = Object.keys(KNIVES) as KnifeId[];

/** 合成语料下的噪声门(合成环境噪声基底为 1e-4) */
export const SYNTH_GATE = 2e-3;

/** 用合成语料训练石种判别先验;seed 固定,结果可复现 */
export function buildStonePriors(sampleRate = 48000): StoneClassModel[] {
  const perStone = new Map<StoneId, number[][]>(STONE_IDS.map((s) => [s, []]));
  let seed = 1000;
  for (const stone of STONE_IDS) {
    for (const knife of KNIFE_IDS) {
      for (const force of [0.9, 1.5, 2, 2.5, 3.2]) {
        for (const distance of [0.6, 1.4]) {
          const buf = synthesizeCarving({
            stone, knife, force, distance,
            speed: 0.8 + ((seed % 5) * 0.15),
            duration: 0.5, sampleRate, seed: seed++,
          });
          const ext = new FeatureExtractor(sampleRate);
          ext.noiseGate = SYNTH_GATE;
          for (const f of ext.push(buf)) {
            if (f.active) perStone.get(stone)!.push(classFeatures(f));
          }
        }
      }
    }
  }
  return STONE_IDS.map((s) => trainClassModel(s, perStone.get(s)!));
}
