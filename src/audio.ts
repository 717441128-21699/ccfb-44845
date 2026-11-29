// audio.ts — 音频采集/回放(Web Audio API)与 AudioWorklet 装配。

import { ForceModel, FrameFeatures } from './dsp.js';

export interface FrameMsg {
  features: FrameFeatures;
  force: number | null; // 未标定时为 null
}

export class ForceEngine {
  onFrame: ((m: FrameMsg) => void) | null = null;

  private ctx: AudioContext | null = null;
  private node: AudioWorkletNode | null = null;
  private stream: MediaStream | null = null;
  private srcNode: AudioNode | null = null;

  async init(): Promise<void> {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') await this.ctx.resume();
      return;
    }
    this.ctx = new AudioContext();
    await this.ctx.audioWorklet.addModule('dist/worklet/processor.js');
    this.node = new AudioWorkletNode(this.ctx, 'force-processor');
    this.node.port.onmessage = (ev: MessageEvent<FrameMsg>) => this.onFrame?.(ev.data);
    // 挂一个零增益输出,保证节点被音频图拉动
    const sink = this.ctx.createGain();
    sink.gain.value = 0;
    this.node.connect(sink);
    sink.connect(this.ctx.destination);
  }

  get sampleRate(): number {
    return this.ctx?.sampleRate ?? 48000;
  }

  setModel(model: ForceModel | null, gate: number): void {
    this.node?.port.postMessage({ type: 'config', model, gate });
  }

  resetExtractor(): void {
    this.node?.port.postMessage({ type: 'reset' });
  }

  private disconnectSource(): void {
    try { this.srcNode?.disconnect(); } catch { /* 已断开 */ }
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.srcNode = null;
  }

  /** 麦克风输入(关闭降噪/自动增益,保证测量真实) */
  async useMic(): Promise<void> {
    await this.init();
    this.disconnectSource();
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const src = this.ctx!.createMediaStreamSource(this.stream);
    src.connect(this.node!);
    this.srcNode = src;
  }

  /** 播放一段合成刻石音频,同时送入分析链路(演示/自测用) */
  async playSynth(buffer: Float32Array, monitorGain = 0.4): Promise<void> {
    await this.init();
    this.disconnectSource();
    const ctx = this.ctx!;
    const ab = ctx.createBuffer(1, buffer.length, ctx.sampleRate);
    ab.copyToChannel(buffer as Float32Array<ArrayBuffer>, 0);
    const src = ctx.createBufferSource();
    src.buffer = ab;
    src.connect(this.node!);
    const g = ctx.createGain();
    g.gain.value = monitorGain;
    src.connect(g);
    g.connect(ctx.destination);
    this.srcNode = src;
    return new Promise((resolve) => {
      src.onended = () => resolve();
      src.start();
    });
  }

  stop(): void {
    const s = this.srcNode;
    if (s && 'stop' in s) {
      try { (s as AudioBufferSourceNode).stop(); } catch { /* 未在播放 */ }
    }
    this.disconnectSource();
  }
}
