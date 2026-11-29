// synth.ts — 刻石摩擦声合成器。
// 没有真实录音,按物理直觉合成:刀刃刮过石面是一串随机"颗粒"激励(泊松脉冲→指数衰减包络
// 调制的宽带噪声),再经石种频谱包络整形。力度同时推高整体响度和高频占比,推刀速度改变
// 颗粒密度(响度随之变化),麦克风距离只是整体增益——与真实测量链路的因果关系一致。

export type StoneId = 'qingtian' | 'shoushan' | 'balin';
export type KnifeId = 'flat' | 'round' | 'wide';

export type FilterSpec =
  | { kind: 'peaking'; f0: number; q: number; gainDb: number }
  | { kind: 'lowshelf'; f0: number; gainDb: number }
  | { kind: 'highshelf'; f0: number; gainDb: number }
  | { kind: 'lowpass'; f0: number; q: number }
  | { kind: 'highpass'; f0: number; q: number };

interface StoneSpec {
  grainRate: number; // 颗粒脉冲率(个/秒),速度=1 时
  decayMs: number;   // 单颗粒衰减时长,越"糯"越长
  stickSlip?: number; // 黏滑调制深度 0~1,"涩"的来源:颗粒率随慢速噪声起伏
  filters: FilterSpec[];
}

// 青田石:脆,高频亮、颗粒细密;寿山石:糯,高频暗、颗粒绵;巴林石:涩,中频突出、颗粒粗而不匀
export const STONES: Record<StoneId, StoneSpec> = {
  qingtian: {
    grainRate: 75, decayMs: 2.5,
    filters: [
      { kind: 'highpass', f0: 300, q: 0.7 },
      { kind: 'highshelf', f0: 3500, gainDb: 5 },
      { kind: 'peaking', f0: 6500, q: 1.0, gainDb: 4 },
    ],
  },
  shoushan: {
    grainRate: 60, decayMs: 10,
    filters: [
      { kind: 'lowshelf', f0: 700, gainDb: 4 },
      { kind: 'highshelf', f0: 2500, gainDb: -8 },
      { kind: 'peaking', f0: 1100, q: 1.2, gainDb: 3 },
    ],
  },
  balin: {
    grainRate: 26, decayMs: 7, stickSlip: 0.8,
    filters: [
      { kind: 'peaking', f0: 2800, q: 1.8, gainDb: 5 },
      { kind: 'peaking', f0: 5200, q: 2.0, gainDb: -5 },
      { kind: 'highshelf', f0: 6000, gainDb: -3 },
    ],
  },
};

// 刀型只造成轻微的谱倾斜差异(平口/圆口/宽刃)
export const KNIVES: Record<KnifeId, { filters: FilterSpec[] }> = {
  flat: { filters: [] },
  round: { filters: [{ kind: 'highshelf', f0: 5000, gainDb: -3 }] },
  wide: { filters: [{ kind: 'highshelf', f0: 4000, gainDb: 2.5 }] },
};

/** RBJ 双二阶滤波器 */
export class Biquad {
  private b0 = 1; private b1 = 0; private b2 = 0; private a1 = 0; private a2 = 0;
  private z1 = 0; private z2 = 0;

  static from(spec: FilterSpec, sr: number): Biquad {
    const b = new Biquad();
    const w0 = (2 * Math.PI * spec.f0) / sr;
    const cosw = Math.cos(w0), sinw = Math.sin(w0);
    let b0: number, b1: number, b2: number, a0: number, a1: number, a2: number;
    if (spec.kind === 'peaking') {
      const A = Math.pow(10, spec.gainDb / 40);
      const alpha = sinw / (2 * spec.q);
      b0 = 1 + alpha * A; b1 = -2 * cosw; b2 = 1 - alpha * A;
      a0 = 1 + alpha / A; a1 = -2 * cosw; a2 = 1 - alpha / A;
    } else if (spec.kind === 'lowpass' || spec.kind === 'highpass') {
      const alpha = sinw / (2 * spec.q);
      a0 = 1 + alpha; a1 = -2 * cosw; a2 = 1 - alpha;
      if (spec.kind === 'lowpass') {
        b0 = (1 - cosw) / 2; b1 = 1 - cosw; b2 = (1 - cosw) / 2;
      } else {
        b0 = (1 + cosw) / 2; b1 = -(1 + cosw); b2 = (1 + cosw) / 2;
      }
    } else {
      const A = Math.pow(10, spec.gainDb / 40);
      const alpha = (sinw / 2) * Math.SQRT2; // 斜率 S=1
      const cs = 2 * Math.sqrt(A) * alpha;
      if (spec.kind === 'lowshelf') {
        b0 = A * (A + 1 - (A - 1) * cosw + cs); b1 = 2 * A * (A - 1 - (A + 1) * cosw); b2 = A * (A + 1 - (A - 1) * cosw - cs);
        a0 = A + 1 + (A - 1) * cosw + cs; a1 = -2 * (A - 1 + (A + 1) * cosw); a2 = A + 1 + (A - 1) * cosw - cs;
      } else {
        b0 = A * (A + 1 + (A - 1) * cosw + cs); b1 = -2 * A * (A - 1 + (A + 1) * cosw); b2 = A * (A + 1 + (A - 1) * cosw - cs);
        a0 = A + 1 - (A - 1) * cosw + cs; a1 = 2 * (A - 1 - (A + 1) * cosw); a2 = A + 1 - (A - 1) * cosw - cs;
      }
    }
    b.b0 = b0 / a0; b.b1 = b1 / a0; b.b2 = b2 / a0; b.a1 = a1 / a0; b.a2 = a2 / a0;
    return b;
  }

  process(x: number): number {
    const y = this.b0 * x + this.z1;
    this.z1 = this.b1 * x - this.a1 * y + this.z2;
    this.z2 = this.b2 * x - this.a2 * y;
    return y;
  }
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SynthOptions {
  stone: StoneId;
  knife?: KnifeId;
  /** 相对力度:1=轻 2=中 3=重;也可给函数 f(t秒) 生成变化力度的整方印 */
  force: number | ((t: number) => number);
  speed?: number;      // 推刀相对速度,默认 1
  distance?: number;   // 麦克风距离增益,1=标定位置
  duration?: number;   // 秒
  sampleRate?: number;
  seed?: number;
  noiseFloor?: number; // 环境噪声幅度
}

export function synthesizeCarving(o: SynthOptions): Float32Array {
  const sr = o.sampleRate ?? 48000;
  const dur = o.duration ?? 1.0;
  const n = Math.max(1, Math.floor(sr * dur));
  const rng = mulberry32(o.seed ?? 1);
  const stone = STONES[o.stone];
  const knife = KNIVES[o.knife ?? 'flat'];
  const forceAt: (t: number) => number =
    typeof o.force === 'function' ? o.force : () => o.force as number;
  const speed = o.speed ?? 1;
  const distance = o.distance ?? 1;
  const noiseFloor = o.noiseFloor ?? 1e-4;

  // 1) 颗粒包络:泊松脉冲 + 指数衰减(max 包络);黏滑石种的颗粒率随 ~8Hz 慢噪声起伏
  const env = new Float32Array(n);
  const decayPer = Math.exp(-1 / (stone.decayMs * 0.001 * sr));
  const rate = stone.grainRate * speed;
  const slip = stone.stickSlip ?? 0;
  const slowAlpha = 1 - Math.exp((-2 * Math.PI * 8) / sr);
  let slow = 0, e = 0, nextImpulse = 0;
  for (let i = 0; i < n; i++) {
    slow += slowAlpha * (rng() * 2 - 1 - slow);
    const rateNow = Math.max(5, rate * (1 + slip * 3 * slow));
    if (i >= nextImpulse) {
      e = Math.max(e, 0.5 + rng());
      nextImpulse = i + Math.max(1, Math.floor((sr / rateNow) * (0.5 + rng())));
    }
    env[i] = e;
    e *= decayPer;
  }

  // 2) 激励:宽带噪声 × 包络;3) 按力度分频加权(高频随力度增长);4) 石种/刀型整形
  const lp = Biquad.from({ kind: 'lowpass', f0: 4000, q: 0.707 }, sr);
  const hp = Biquad.from({ kind: 'highpass', f0: 4000, q: 0.707 }, sr);
  const shapers = [...stone.filters, ...knife.filters].map((f) => Biquad.from(f, sr));
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const F = Math.max(0.05, forceAt(i / sr));
    const x = (rng() * 2 - 1) * (0.25 + 0.75 * env[i]);
    const lf = lp.process(x);
    const hf = hp.process(x);
    let s = (lf + hf * Math.pow(F, 0.35)) * Math.pow(F, 1.1);
    for (const b of shapers) s = b.process(s);
    out[i] = s * 0.15 * distance + (rng() * 2 - 1) * noiseFloor;
  }
  return out;
}
