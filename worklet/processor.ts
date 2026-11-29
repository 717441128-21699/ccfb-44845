// processor.ts — AudioWorklet 处理器:摩擦声特征提取与力度换算在这里实时跑。
// 每 128 采样(约 2.7ms)被调用一次,内部按 512 采样的 hop(约 10.7ms)向主线程发一帧结果,
// 端到端延迟远低于 100ms。

import { FeatureExtractor, estimateForce, ForceModel } from '../src/dsp.js';

// AudioWorklet 全局环境的最小类型声明(lib.dom 未包含处理器侧 API)
declare const sampleRate: number;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
}
declare function registerProcessor(name: string, ctor: new () => AudioWorkletProcessor): void;

interface ConfigMsg { type: 'config'; model: ForceModel | null; gate: number }
interface ResetMsg { type: 'reset' }

class ForceProcessor extends AudioWorkletProcessor {
  private extractor = new FeatureExtractor(sampleRate);
  private model: ForceModel | null = null;

  constructor() {
    super();
    this.port.onmessage = (ev: MessageEvent<ConfigMsg | ResetMsg>) => {
      const d = ev.data;
      if (d.type === 'config') {
        this.model = d.model;
        this.extractor.noiseGate = d.gate ?? 0;
      } else if (d.type === 'reset') {
        this.extractor = new FeatureExtractor(sampleRate);
      }
    };
  }

  process(inputs: Float32Array[][]): boolean {
    const ch = inputs[0]?.[0];
    if (!ch) return true;
    const frames = this.extractor.push(ch);
    for (const f of frames) {
      this.port.postMessage({
        features: f,
        force: this.model ? estimateForce(this.model, f.rms, f.hfRatio) : null,
      });
    }
    return true;
  }
}

registerProcessor('force-processor', ForceProcessor);
