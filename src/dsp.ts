// dsp.ts — 摩擦声特征提取、声音→力度换算、石种判别。
// 纯算法模块,不依赖 DOM / Node,同时被 AudioWorklet(浏览器)和验收测试(Node)使用。

/** 一帧音频的特征 */
export interface FrameFeatures {
  time: number;      // 帧中心时刻(秒)
  rms: number;       // 响度(均方根)
  centroid: number;  // 频谱质心(Hz),反映"脆/糯"
  hfRatio: number;   // 高频能量占比(>4kHz),随推刀力度增大
  lowRatio: number;  // 低频能量占比(<1kHz)
  midRatio: number;  // 中频能量占比(1k~4kHz)
  roughness: number; // 帧内包络粗糙度(子块响度变异系数)
  roughSlow: number; // 帧间包络起伏(近 16 帧响度变异系数),刻画黏滑"涩"感
  active: boolean;   // 是否越过噪声门(正在刻)
}

/** 原位基-2 FFT,re/im 长度须为 2 的幂 */
export function fftInPlace(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wre = Math.cos(ang), wim = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let curre = 1, curim = 0;
      for (let k = 0; k < half; k++) {
        const j = i + k, m = j + half;
        const vre = re[m] * curre - im[m] * curim;
        const vim = re[m] * curim + im[m] * curre;
        re[m] = re[j] - vre; im[m] = im[j] - vim;
        re[j] += vre; im[j] += vim;
        const nre = curre * wre - curim * wim;
        curim = curre * wim + curim * wre;
        curre = nre;
      }
    }
  }
}

/**
 * 流式特征提取器:喂入任意长度的采样块,每攒够一个 hop 输出一帧特征。
 * 默认 frameSize=2048、hop=512,48kHz 下每 10.7ms 出一帧,远低于 100ms 延迟要求。
 */
export class FeatureExtractor {
  readonly frameSize: number;
  readonly hop: number;
  noiseGate = 0; // 响度门限,标定时由环境噪声测得

  private ring: Float32Array;
  private pos = 0;
  private filled = 0;
  private sinceFrame = 0;
  private win: Float64Array;
  private re: Float64Array;
  private im: Float64Array;
  private rmsHist: number[] = [];

  constructor(readonly sampleRate: number, frameSize = 2048, hop = 512) {
    this.frameSize = frameSize;
    this.hop = hop;
    this.ring = new Float32Array(frameSize);
    this.win = new Float64Array(frameSize);
    for (let i = 0; i < frameSize; i++) {
      this.win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (frameSize - 1)); // Hann
    }
    this.re = new Float64Array(frameSize);
    this.im = new Float64Array(frameSize);
  }

  push(chunk: Float32Array): FrameFeatures[] {
    const out: FrameFeatures[] = [];
    for (let i = 0; i < chunk.length; i++) {
      this.ring[this.pos] = chunk[i];
      this.pos = (this.pos + 1) % this.frameSize;
      this.filled++;
      if (this.filled >= this.frameSize && ++this.sinceFrame >= this.hop) {
        this.sinceFrame = 0;
        out.push(this.analyze());
      }
    }
    return out;
  }

  private analyze(): FrameFeatures {
    const N = this.frameSize;
    let sum2 = 0;
    for (let k = 0; k < N; k++) {
      const v = this.ring[(this.pos + k) % N];
      sum2 += v * v;
      this.re[k] = v * this.win[k];
      this.im[k] = 0;
    }
    const rms = Math.sqrt(sum2 / N);
    fftInPlace(this.re, this.im);

    const sr = this.sampleRate;
    let total = 0, csum = 0, low = 0, mid = 0, high = 0;
    for (let k = 1; k <= N / 2; k++) {
      const p = this.re[k] * this.re[k] + this.im[k] * this.im[k];
      const f = (k * sr) / N;
      total += p;
      csum += f * p;
      if (f < 1000) low += p;
      else if (f < 4000) mid += p;
      else high += p;
    }
    total = Math.max(total, 1e-20);

    // 包络粗糙度:帧内 32 个子块响度的变异系数,直接刻画颗粒的"涩/绵"
    const SUB = 32, subLen = N / SUB;
    let rMean = 0;
    const sub = new Float64Array(SUB);
    for (let s = 0; s < SUB; s++) {
      let e = 0;
      const base = (this.pos + s * subLen) % N;
      for (let k = 0; k < subLen; k++) {
        const v = this.ring[(base + k) % N];
        e += v * v;
      }
      sub[s] = Math.sqrt(e / subLen);
      rMean += sub[s];
    }
    rMean /= SUB;
    let rSd = 0;
    for (let s = 0; s < SUB; s++) rSd += (sub[s] - rMean) ** 2;
    const roughness = rMean > 1e-12 ? Math.sqrt(rSd / SUB) / rMean : 0;

    // 帧间起伏:近 16 帧(约 170ms)响度的变异系数
    this.rmsHist.push(rms);
    if (this.rmsHist.length > 16) this.rmsHist.shift();
    let hMean = 0;
    for (const r of this.rmsHist) hMean += r;
    hMean /= this.rmsHist.length;
    let hSd = 0;
    for (const r of this.rmsHist) hSd += (r - hMean) ** 2;
    const roughSlow = hMean > 1e-12 ? Math.sqrt(hSd / this.rmsHist.length) / hMean : 0;

    return {
      time: (this.filled - N / 2) / sr,
      rms,
      centroid: csum / total,
      hfRatio: high / total,
      lowRatio: low / total,
      midRatio: mid / total,
      roughness,
      roughSlow,
      active: rms > this.noiseGate,
    };
  }
}

// ---------------------------------------------------------------------------
// 声音 → 力度换算
// 模型:log(F) = a + b·log(rms) + c·log(hfRatio)
// 响度与高频占比都随力度单调上升,对数域近似线性;标定即最小二乘拟合 a/b/c。
// 麦克风远近只改变 rms 的整体增益,重新标定后 a 吸收该增益,精度恢复。
// ---------------------------------------------------------------------------

export interface ForceModel { a: number; b: number; c: number }

export interface CalibPoint { rms: number; hfRatio: number; force: number }

export function fitForceModel(points: CalibPoint[]): ForceModel {
  if (points.length < 3) throw new Error('标定至少需要 3 个采样点(轻/中/重)');
  // 正规方程 A·x = y,x = [a, b, c]
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const y = [0, 0, 0];
  for (const p of points) {
    const row = [1, Math.log(Math.max(p.rms, 1e-8)), Math.log(Math.max(p.hfRatio, 1e-4))];
    const t = Math.log(p.force);
    for (let i = 0; i < 3; i++) {
      y[i] += row[i] * t;
      for (let j = 0; j < 3; j++) A[i][j] += row[i] * row[j];
    }
  }
  // Tikhonov 正则化:防止学员三档推刀速度太像导致矩阵病态
  const lambda = 1e-6 * (A[0][0] + A[1][1] + A[2][2]) / 3 + 1e-12;
  A[0][0] += lambda; A[1][1] += lambda; A[2][2] += lambda;

  // 高斯消元(3x3,部分主元)
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    if (piv !== col) {
      [A[col], A[piv]] = [A[piv], A[col]];
      [y[col], y[piv]] = [y[piv], y[col]];
    }
    const d = A[col][col];
    if (Math.abs(d) < 1e-15) throw new Error('标定数据退化:三档声音差异太小,请拉开轻重差距重录');
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = A[r][col] / d;
      for (let c = 0; c < 3; c++) A[r][c] -= f * A[col][c];
      y[r] -= f * y[col];
    }
  }
  return { a: y[0] / A[0][0], b: y[1] / A[1][1], c: y[2] / A[2][2] };
}

export function estimateForce(m: ForceModel, rms: number, hfRatio: number): number {
  const v = Math.exp(
    m.a + m.b * Math.log(Math.max(rms, 1e-8)) + m.c * Math.log(Math.max(hfRatio, 1e-4)),
  );
  return Math.min(6, Math.max(0.1, v)); // 限幅,防止异常帧把曲线打飞
}

// ---------------------------------------------------------------------------
// 石种判别:对分类特征向量建立每石一种的对角高斯模型,软最大化后验。
// ---------------------------------------------------------------------------

export interface StoneClassModel {
  id: string;
  mean: number[];
  std: number[];
}

/** 分类用特征:对数质心、高频占比、低频占比、中频占比、帧内/帧间粗糙度 */
export function classFeatures(f: FrameFeatures): number[] {
  return [Math.log(Math.max(f.centroid, 1)), f.hfRatio, f.lowRatio, f.midRatio, f.roughness, f.roughSlow];
}

export function trainClassModel(id: string, samples: number[][]): StoneClassModel {
  const dim = samples[0].length;
  const mean = new Array(dim).fill(0);
  for (const s of samples) for (let d = 0; d < dim; d++) mean[d] += s[d];
  for (let d = 0; d < dim; d++) mean[d] /= samples.length;
  const std = new Array(dim).fill(0);
  for (const s of samples) for (let d = 0; d < dim; d++) std[d] += (s[d] - mean[d]) ** 2;
  for (let d = 0; d < dim; d++) std[d] = Math.max(Math.sqrt(std[d] / samples.length), 0.02);
  return { id, mean, std };
}

export interface ClassifyResult {
  id: string;
  probs: { id: string; p: number }[];
}

export function classify(models: StoneClassModel[], v: number[]): ClassifyResult {
  const logps = models.map((m) => {
    let lp = 0;
    for (let d = 0; d < v.length; d++) {
      const z = (v[d] - m.mean[d]) / m.std[d];
      lp += -0.5 * z * z - Math.log(m.std[d]);
    }
    return lp;
  });
  const mx = Math.max(...logps);
  const exps = logps.map((l) => Math.exp(l - mx));
  const sum = exps.reduce((a, b) => a + b, 0);
  const probs = models.map((m, i) => ({ id: m.id, p: exps[i] / sum }));
  probs.sort((x, y) => y.p - x.p);
  return { id: probs[0].id, probs };
}
