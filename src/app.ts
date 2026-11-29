// app.ts — 页面逻辑:标定 / 实时力度 / 石种判别 / 作业报告。

import { ForceEngine, FrameMsg } from './audio.js';
import {
  ForceModel, CalibPoint, FrameFeatures, FeatureExtractor, fitForceModel, estimateForce,
  classify, classFeatures, StoneClassModel,
} from './dsp.js';
import { synthesizeCarving, StoneId, KnifeId } from './synth.js';
import { STONE_META, STONE_IDS, KNIFE_IDS, buildStonePriors, SYNTH_GATE } from './stones.js';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const engine = new ForceEngine();

// ---------------------------------------------------------------- 全局状态

interface Persisted { models: Partial<Record<StoneId, ForceModel>>; gate: number }
const persisted: Persisted = (() => {
  try { return JSON.parse(localStorage.getItem('sfc-v1') ?? '{}') as Persisted; }
  catch { return {} as Persisted; }
})();
const models: Partial<Record<StoneId, ForceModel>> = persisted.models ?? {};
let noiseGate = persisted.gate ?? 0;

let priors: StoneClassModel[] | null = null;

// 采集会话(标定/测噪/判别共用)
let collect: { frames: FrameFeatures[]; until: number } | null = null;

interface Session {
  forces: number[]; dt: number; stone: StoneId;
  rangeMin: number; rangeMax: number; date: string;
}
let session: Session | null = (() => {
  try { return JSON.parse(localStorage.getItem('sfc-session') ?? 'null'); }
  catch { return null; }
})();
let teacher: number[] | null = null;

// ---------------------------------------------------------------- 工具

function mean(xs: number[]): number {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0;
}
function std(xs: number[]): number {
  const m = mean(xs);
  return Math.sqrt(mean(xs.map((x) => (x - m) * (x - m))));
}
function setStatus(id: string, text: string, ok = true): void {
  const el = $(id);
  el.textContent = text;
  el.style.color = ok ? 'var(--ink-soft)' : 'var(--seal)';
}
function currentModel(): ForceModel | null {
  const stone = ($('liveStone') as HTMLSelectElement).value as StoneId;
  return models[stone] ?? null;
}
function applyModel(): void {
  engine.setModel(currentModel(), noiseGate);
}

// ---------------------------------------------------------------- 路由

engine.onFrame = (m: FrameMsg) => {
  if (collect && performance.now() < collect.until) collect.frames.push(m.features);
  liveFrame(m);
};

document.querySelectorAll<HTMLButtonElement>('.tabs button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tabs button').forEach((b) => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.page').forEach((p) => p.classList.remove('active'));
    $('page-' + btn.dataset.page).classList.add('active');
    if (btn.dataset.page === 'report') renderReport();
  });
});

// ---------------------------------------------------------------- 标定页

const LEVELS = [
  { key: 1, name: '轻' },
  { key: 2, name: '中' },
  { key: 3, name: '重' },
];
const calibPoints = new Map<number, CalibPoint[]>(); // level -> points

function synthSource(): boolean {
  return ($('srcKind') as HTMLSelectElement).value === 'synth';
}
function calibStone(): StoneId {
  return ($('calibStone') as HTMLSelectElement).value as StoneId;
}

/** 采集若干秒特征;合成源则合成对应力度的音频灌入链路 */
async function recordLevel(level: number): Promise<void> {
  await engine.init();
  const frames: FrameFeatures[] = [];
  collect = { frames, until: performance.now() + 4000 };
  if (synthSource()) {
    // 三种速度各推一刀,让标定数据把"速度-响度"和"力度-高频"解耦
    const sr = engine.sampleRate;
    const parts: Float32Array[] = [];
    for (const speed of [0.85, 1.0, 1.25]) {
      parts.push(synthesizeCarving({
        stone: calibStone(), knife: ($('calibKnife') as HTMLSelectElement).value as KnifeId,
        force: level, speed, duration: 1.0, sampleRate: sr, seed: level * 100 + Math.round(speed * 10),
      }));
      parts.push(new Float32Array(Math.floor(sr * 0.15)));
    }
    const total = parts.reduce((n, p) => n + p.length, 0);
    const buf = new Float32Array(total);
    let off = 0;
    for (const p of parts) { buf.set(p, off); off += p.length; }
    await engine.playSynth(buf, 0.3);
  } else {
    await engine.useMic();
    await new Promise((r) => setTimeout(r, 3000));
  }
  collect = null;

  const active = frames.filter((f) => f.active);
  if (active.length < 10) {
    setStatus('res' + level, '有效帧太少,没听到刻石声,请重录', false);
    return;
  }
  // 按约 1 秒一段切成多个标定点,扩大样本覆盖面
  const points: CalibPoint[] = [];
  const chunk = Math.max(1, Math.floor(active.length / 3));
  for (let i = 0; i + chunk <= active.length; i += chunk) {
    const seg = active.slice(i, i + chunk);
    points.push({
      rms: mean(seg.map((f) => f.rms)),
      hfRatio: mean(seg.map((f) => f.hfRatio)),
      force: level,
    });
  }
  calibPoints.set(level, points);
  const rms = mean(points.map((p) => p.rms));
  const hf = mean(points.map((p) => p.hfRatio));
  setStatus('res' + level, `✓ ${active.length} 帧 · 响度 ${rms.toFixed(4)} · 高频比 ${hf.toFixed(3)}`);
}

async function measureNoise(): Promise<void> {
  await engine.init();
  if (synthSource()) {
    noiseGate = SYNTH_GATE;
    setStatus('noiseStatus', `✓ 合成链路,门限取 ${noiseGate}`);
    persist();
    return;
  }
  await engine.useMic();
  const frames: FrameFeatures[] = [];
  collect = { frames, until: performance.now() + 1500 };
  setStatus('noiseStatus', '测量中,请保持安静…');
  await new Promise((r) => setTimeout(r, 1500));
  collect = null;
  const floor = mean(frames.map((f) => f.rms));
  noiseGate = Math.max(floor * 4, 1e-5);
  setStatus('noiseStatus', `✓ 环境噪声 ${floor.toFixed(5)},门限 ${noiseGate.toFixed(5)}`);
  persist();
}

function fitCalibration(): void {
  const points = [...calibPoints.values()].flat();
  if (calibPoints.size < 3 || points.length < 3) {
    setStatus('fitResult', '请先录完轻、中、重三档', false);
    return;
  }
  try {
    const model = fitForceModel(points);
    models[calibStone()] = model;
    persist();
    applyModel();
    const lines = LEVELS.filter((l) => calibPoints.has(l.key)).map((l) => {
      const ps = calibPoints.get(l.key)!;
      const est = mean(ps.map((p) => estimateForce(model, p.rms, p.hfRatio)));
      const err = ((est - l.key) / l.key) * 100;
      return `<tr><td>${l.name}档(目标 ${l.key})</td><td>${est.toFixed(2)}</td><td>${err >= 0 ? '+' : ''}${err.toFixed(1)}%</td></tr>`;
    });
    $('fitResult').innerHTML =
      `<p>换算式:log(F) = ${model.a.toFixed(2)} ${model.b >= 0 ? '+' : ''}${model.b.toFixed(2)}·log(响度) ` +
      `${model.c >= 0 ? '+' : ''}${model.c.toFixed(2)}·log(高频比) —— 已存入「${STONE_META[calibStone()].name}」</p>` +
      `<table class="mini"><tr><th>档位</th><th>反推力度</th><th>误差</th></tr>${lines.join('')}</table>`;
  } catch (err) {
    setStatus('fitResult', (err as Error).message, false);
  }
}

function persist(): void {
  localStorage.setItem('sfc-v1', JSON.stringify({ models, gate: noiseGate }));
}

// ---------------------------------------------------------------- 实时页

interface LivePoint { t: number; force: number | null; active: boolean }
const liveBuf: LivePoint[] = [];
const LIVE_WINDOW = 10; // 秒
let recording = false;
let recForces: number[] = [];
let recFrames = 0;

function liveFrame(m: FrameMsg): void {
  const now = performance.now() / 1000;
  liveBuf.push({ t: now, force: m.force, active: m.features.active });
  while (liveBuf.length && liveBuf[0].t < now - LIVE_WINDOW - 1) liveBuf.shift();

  if (recording && m.force !== null && m.features.active) {
    recForces.push(m.force);
    recFrames++;
  }
}

function rangeMin(): number { return Number(($('rangeMin') as HTMLInputElement).value) || 0; }
function rangeMax(): number { return Number(($('rangeMax') as HTMLInputElement).value) || 99; }

function drawLive(): void {
  const canvas = $('liveCanvas') as HTMLCanvasElement;
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== W * dpr) { canvas.width = W * dpr; canvas.height = H * dpr; }
  const g = canvas.getContext('2d')!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);

  const lo = rangeMin(), hi = rangeMax();
  const FMAX = 4;
  const y = (f: number) => H - (f / FMAX) * H;
  const now = performance.now() / 1000;
  const x = (t: number) => W - (now - t) * (W / LIVE_WINDOW);

  // 目标区间带
  g.fillStyle = 'rgba(58,125,92,0.13)';
  g.fillRect(0, y(hi), W, y(lo) - y(hi));
  g.strokeStyle = 'rgba(58,125,92,0.5)';
  g.setLineDash([4, 4]);
  g.beginPath(); g.moveTo(0, y(lo)); g.lineTo(W, y(lo)); g.moveTo(0, y(hi)); g.lineTo(W, y(hi)); g.stroke();
  g.setLineDash([]);

  // 曲线:在范围内墨绿,超出印红
  let prev: LivePoint | null = null;
  for (const p of liveBuf) {
    if (prev && p.force !== null && prev.force !== null && p.active) {
      const out = p.force < lo || p.force > hi;
      g.strokeStyle = out ? '#b03a2e' : '#2f5d46';
      g.lineWidth = 2;
      g.beginPath();
      g.moveTo(x(prev.t), y(prev.force));
      g.lineTo(x(p.t), y(p.force));
      g.stroke();
    }
    prev = p;
  }

  // 当前值与指示灯
  const latest = [...liveBuf].reverse().find((p) => p.force !== null && p.active);
  const nowEl = $('liveNow'), lamp = $('liveLamp');
  if (latest && latest.force !== null) {
    const out = latest.force < lo || latest.force > hi;
    nowEl.textContent = latest.force.toFixed(2);
    nowEl.style.color = out ? 'var(--seal)' : 'var(--ink)';
    lamp.className = 'lamp ' + (out ? 'bad' : 'good');
    $('liveCanvasWrap').classList.toggle('alert', out);
  } else {
    nowEl.textContent = '—';
    lamp.className = 'lamp';
    $('liveCanvasWrap').classList.remove('alert');
  }

  // 统计
  const recent = liveBuf.filter((p) => p.force !== null && p.active && p.t > now - 5);
  if (recent.length > 10) {
    const fs = recent.map((p) => p.force!);
    const inR = fs.filter((f) => f >= lo && f <= hi).length;
    $('liveStats').textContent =
      `近 5 秒:均值 ${mean(fs).toFixed(2)} · 波动 ${std(fs).toFixed(2)} · 达标 ${Math.round((inR / fs.length) * 100)}%`;
  }
  requestAnimationFrame(drawLive);
}

async function liveStartMic(): Promise<void> {
  await engine.useMic();
  applyModel();
  setStatus('liveStatus', '麦克风采集中,下刀吧');
}

async function liveStartDemo(): Promise<void> {
  await engine.init();
  applyModel();
  const stone = ($('liveStone') as HTMLSelectElement).value as StoneId;
  const profile = (t: number): number => {
    if (t < 2) return 1.8;
    if (t < 4) return 1.8 + (t - 2) * 0.3;
    if (t < 7) return 2.4 + 0.35 * Math.sin((t - 4) * 2.6);
    if (t < 8) return 3.2;
    if (t < 9.5) return 1.2;
    return 2.0;
  };
  const buf = synthesizeCarving({ stone, force: profile, duration: 12, sampleRate: engine.sampleRate, seed: 7 });
  setStatus('liveStatus', `播放合成演示(${STONE_META[stone].name},力度有轻有重,观察越界变红)…`);
  await engine.playSynth(buf, 0.4);
  setStatus('liveStatus', '演示播放完毕');
}

function liveStop(): void {
  engine.stop();
  if (recording && recForces.length > 20) {
    const stone = ($('liveStone') as HTMLSelectElement).value as StoneId;
    session = {
      forces: recForces, dt: 512 / engine.sampleRate, stone,
      rangeMin: rangeMin(), rangeMax: rangeMax(),
      date: new Date().toLocaleString('zh-CN'),
    };
    localStorage.setItem('sfc-session', JSON.stringify(session));
    setStatus('liveStatus', `✓ 已保存作业:${recForces.length} 帧,可到「作业报告」查看`);
  } else {
    setStatus('liveStatus', '已停止');
  }
  recording = false;
  ($('chkRecord') as HTMLInputElement).checked = false;
  recForces = [];
  recFrames = 0;
}

// ---------------------------------------------------------------- 石种判别页

function ensurePriors(): void {
  if (!priors) {
    priors = buildStonePriors(engine.sampleRate);
    setStatus('priorsStatus', `✓ 已用合成语料预训练:${STONE_IDS.length} 石种 × ${KNIFE_IDS.length} 刀型 × 5 档力度 × 2 种距离`);
  }
}

async function classifyCollect(seconds: number): Promise<FrameFeatures[]> {
  const frames: FrameFeatures[] = [];
  collect = { frames, until: performance.now() + seconds * 1000 + 500 };
  await new Promise((r) => setTimeout(r, seconds * 1000));
  collect = null;
  return frames;
}

function showClassify(frames: FrameFeatures[], actual: StoneId | null): void {
  const active = frames.filter((f) => f.active);
  if (active.length < 8) {
    setStatus('stoneResult', '有效帧太少,没听到刻石声', false);
    return;
  }
  ensurePriors();
  const dim = classFeatures(active[0]).length;
  const v = new Array(dim).fill(0);
  for (const f of active) {
    const fv = classFeatures(f);
    for (let d = 0; d < dim; d++) v[d] += fv[d];
  }
  for (let d = 0; d < dim; d++) v[d] /= active.length;
  const res = classify(priors!, v);
  const meta = STONE_META[res.id as StoneId];
  const bars = res.probs.map((p) => {
    const m = STONE_META[p.id as StoneId];
    return `<div class="bar-row"><span>${m.name}</span>` +
      `<div class="bar"><i style="width:${Math.round(p.p * 100)}%;background:${m.color}"></i></div>` +
      `<b>${Math.round(p.p * 100)}%</b></div>`;
  });
  const verdict = actual
    ? res.id === actual
      ? `<p class="ok">✓ 判别正确(实际:${STONE_META[actual].name})</p>`
      : `<p class="bad">✗ 误判(实际:${STONE_META[actual].name})</p>`
    : '';
  $('stoneResult').innerHTML =
    `<p>判别结果:<b style="color:${meta.color}">${meta.name}</b> —— ${meta.desc}</p>${verdict}${bars.join('')}`;
}

async function stoneTestSynth(): Promise<void> {
  await engine.init();
  ensurePriors();
  let stone = ($('stoneTestStone') as HTMLSelectElement).value as StoneId | 'random';
  if (stone === 'random') {
    stone = STONE_IDS[Math.floor(Math.random() * STONE_IDS.length)];
  }
  const knife = ($('stoneTestKnife') as HTMLSelectElement).value as KnifeId;
  const buf = synthesizeCarving({
    stone, knife, force: 2, distance: 0.7 + Math.random() * 0.6,
    duration: 2.5, sampleRate: engine.sampleRate, seed: Math.floor(Math.random() * 1e6),
  });
  setStatus('stoneResult', `播放中(实际:${STONE_META[stone].name})…`);
  const p = classifyCollect(2.5);
  await engine.playSynth(buf, 0.4);
  showClassify(await p, stone);
}

async function stoneTestMic(): Promise<void> {
  await engine.useMic();
  ensurePriors();
  setStatus('stoneResult', '采集中,请在印石上推刀 3 秒…');
  const frames = await classifyCollect(3);
  showClassify(frames, null);
}

// ---------------------------------------------------------------- 作业报告页

function renderReport(): void {
  if (!session) {
    $('reportEmpty').hidden = false;
    $('reportBody').hidden = true;
    return;
  }
  $('reportEmpty').hidden = true;
  $('reportBody').hidden = false;

  const fs = session.forces;
  const m = mean(fs), sd = std(fs), cv = sd / m;
  const score = Math.round(Math.max(0, Math.min(100, 100 * (1 - cv))));
  const inR = fs.filter((f) => f >= session!.rangeMin && f <= session!.rangeMax).length;

  $('statMean').textContent = m.toFixed(2);
  $('statStd').textContent = sd.toFixed(2);
  $('statCv').textContent = (cv * 100).toFixed(1) + '%';
  $('statScore').textContent = String(score);
  $('statInRange').textContent = Math.round((inR / fs.length) * 100) + '%';
  $('sessionInfo').textContent =
    `${STONE_META[session.stone].name} · ${fs.length} 帧(约 ${(fs.length * session.dt).toFixed(1)} 秒)· 录于 ${session.date}`;

  drawReport();
  if (teacher) showTeacherStats(m);
}

function drawReport(): void {
  if (!session) return;
  const canvas = $('reportCanvas') as HTMLCanvasElement;
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== W * dpr) { canvas.width = W * dpr; canvas.height = H * dpr; }
  const g = canvas.getContext('2d')!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);

  const FMAX = 4;
  const y = (f: number) => H - (f / FMAX) * H;
  const n = session.forces.length;
  const x = (i: number) => (i / (n - 1)) * W;

  g.fillStyle = 'rgba(58,125,92,0.13)';
  g.fillRect(0, y(session.rangeMax), W, y(session.rangeMin) - y(session.rangeMax));

  if (teacher) {
    g.strokeStyle = '#8e6b3a';
    g.lineWidth = 2;
    g.beginPath();
    teacher.forEach((f, i) => {
      const px = (i / (teacher!.length - 1)) * W;
      i === 0 ? g.moveTo(px, y(f)) : g.lineTo(px, y(f));
    });
    g.stroke();
  }
  g.strokeStyle = '#2f5d46';
  g.lineWidth = 1.6;
  g.beginPath();
  session.forces.forEach((f, i) => (i === 0 ? g.moveTo(x(i), y(f)) : g.lineTo(x(i), y(f))));
  g.stroke();
}

function showTeacherStats(studentMean: number): void {
  if (!session || !teacher) return;
  // 重采样学员曲线到老师长度后逐点比较
  const n = teacher.length;
  const resampled = teacher.map((_, i) => {
    const pos = (i / (n - 1)) * (session!.forces.length - 1);
    const k = Math.floor(pos);
    const frac = pos - k;
    const a = session!.forces[k];
    const b = session!.forces[Math.min(k + 1, session!.forces.length - 1)];
    return a + (b - a) * frac;
  });
  const rmse = Math.sqrt(mean(resampled.map((f, i) => (f - teacher![i]) ** 2)));
  const bias = mean(resampled) - mean(teacher);
  $('teacherStats').textContent =
    `与老师曲线相比:均方根偏差 ${rmse.toFixed(2)} · 平均偏差 ${bias >= 0 ? '+' : ''}${bias.toFixed(2)}` +
    `(${bias > 0.15 ? '整体偏重' : bias < -0.15 ? '整体偏轻' : '轻重相当'})`;

  const cv = std(session.forces) / studentMean;
  let text: string;
  if (cv < 0.12 && Math.abs(bias) < 0.2) text = '推刀稳健、轻重得当,力度控制已见功夫。';
  else if (cv < 0.2) text = '大体平稳,注意起刀与收刀处的波动,再求匀净。';
  else text = '力度起伏偏大,建议放慢推刀速度,先求匀、再求变。';
  $('verdict').textContent = '评语:' + text;
}

function makeTeacher(): void {
  if (!session) return;
  const model = models[session.stone];
  if (!model) {
    setStatus('teacherStats', '没有该石种的标定模型,请先到「标定」页建立', false);
    return;
  }
  const center = (session.rangeMin + session.rangeMax) / 2;
  const dur = Math.min(20, session.forces.length * session.dt);
  const sr = 48000;
  // 老师示范:力度稳定在目标区间中心,仅带轻微自然起伏
  const buf = synthesizeCarving({
    stone: session.stone,
    force: (t) => center + 0.05 * Math.sin(2 * Math.PI * 0.3 * t) + 0.03 * Math.sin(2 * Math.PI * 1.7 * t),
    duration: dur, sampleRate: sr, seed: 42,
  });
  // 离线过一遍同一条特征提取+换算链路,得到老师力度曲线
  const ext = new FeatureExtractor(sr);
  ext.noiseGate = SYNTH_GATE;
  teacher = ext.push(buf)
    .filter((f) => f.active)
    .map((f) => estimateForce(model, f.rms, f.hfRatio));
  drawReport();
  showTeacherStats(mean(session.forces));
}

// ---------------------------------------------------------------- 事件绑定

function bind(id: string, fn: () => void | Promise<void>): void {
  $(id).addEventListener('click', () => {
    void (async () => {
      try { await fn(); } catch (err) { console.error(err); }
    })();
  });
}

bind('btnNoise', measureNoise);
LEVELS.forEach((l) => bind('rec' + l.key, () => recordLevel(l.key)));
bind('btnFit', fitCalibration);
bind('btnLiveMic', liveStartMic);
bind('btnLiveDemo', liveStartDemo);
bind('btnLiveStop', () => liveStop());
bind('btnPriors', () => { priors = null; ensurePriors(); });
bind('btnStoneSynth', stoneTestSynth);
bind('btnStoneMic', stoneTestMic);
bind('btnTeacher', makeTeacher);

$('chkRecord').addEventListener('change', (e) => {
  recording = (e.target as HTMLInputElement).checked;
  if (recording) { recForces = []; recFrames = 0; }
});
$('liveStone').addEventListener('change', applyModel);
$('srcKind').addEventListener('change', () => {
  ($('calibKnifeRow') as HTMLElement).hidden = !synthSource();
});

// 初始化
($('calibKnifeRow') as HTMLElement).hidden = !synthSource();
if (noiseGate > 0) setStatus('noiseStatus', `已载入上次门限 ${noiseGate.toFixed(5)}`);
if (Object.keys(models).length > 0) {
  setStatus('fitResult', `已载入 ${Object.keys(models).map((s) => STONE_META[s as StoneId].name).join('、')} 的标定模型`);
}
requestAnimationFrame(drawLive);
