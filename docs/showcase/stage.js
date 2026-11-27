const stage = document.querySelector('#stage');
const pages = [...stage.querySelectorAll('section')];
const memory = document.querySelector('.memory');
const timePage = document.querySelector('.profile-time');
const wake = document.querySelector('.wake');
const live = document.querySelector('.live');
const staging = document.querySelector('.staging');
const tierPanels = [...staging.querySelectorAll('.stage-explanation [data-tier]')];
const builds = new Map([[wake, 2], [memory, 2], [staging, tierPanels.length]]);
const steps = pages.flatMap(page => Array(builds.get(page) ?? 1).fill(page));
const play = document.querySelector('#play');
const notes = document.querySelector('#notes');
const previous = document.querySelector('#prev');
const next = document.querySelector('#next');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
let position = 0;
let lastPage = null;
let playing = false;
let timer;
let controlsTimer;

if (new URLSearchParams(location.search).has('record')) stage.classList.add('recording');

// Entrance order: direct children of each page rise in sequence; grouped blocks stagger their own items.
for (const page of pages) {
  let order = 0;
  for (const child of page.children) {
    if (child.matches('aside')) continue;
    const items = child.matches('.bench-copy, .highlights') ? [...child.children] : [child];
    for (const item of items) {
      if (item.matches('.idle-only')) continue;
      item.classList.add('reveal');
      item.style.setProperty('--i', order++);
    }
  }
}
document.querySelectorAll('.pipeline-steps li').forEach((item, index) => item.style.setProperty('--step', index));
document.querySelectorAll('.blocks span').forEach((item, index) => item.style.setProperty('--block', index));
for (const print of document.querySelectorAll('.voiceprint')) {
  for (let k = 0; k < 44; k++) {
    const bar = document.createElement('i');
    const envelope = Math.sin(Math.PI * (k + .5) / 44);
    const ripple = .55 + .45 * Math.abs(Math.sin(k * 1.7) * Math.cos(k * .43));
    bar.style.setProperty('--h', (.18 + .82 * envelope * ripple).toFixed(3));
    bar.style.setProperty('--k', k);
    print.append(bar);
  }
}

const profiles = [
  {label: 'FP32', original: true, peak: 3931.7, idle: 3076.0, time: 5.548},
  {label: 'FP16', original: true, peak: 2323.2, idle: 1677.2, time: 4.407},
  {label: 'FP32 全精度', peak: 2148.6, idle: 1253.1, time: 3.290},
  {label: 'FP16 标准档 · 默认', featured: true, peak: 758.2, idle: 569.4, time: 2.677},
  {label: 'FP16 低显存档', peak: 584.1, idle: 387.0, time: 3.560},
  {label: 'FP16 极限档', peak: 465.1, idle: 106.5, time: 5.481}
];
const baseline = profiles.find(sample => sample.original && sample.label === 'FP16');
const standard = profiles.find(sample => sample.featured);

const timeBars = document.querySelector('#timeBars');
const mbFormat = new Intl.NumberFormat('en-US', {minimumFractionDigits: 1, maximumFractionDigits: 1});
const peakScale = Math.max(...profiles.map(sample => sample.peak));
const timeScale = Math.max(...profiles.map(sample => sample.time));
const counters = {peak: [], idle: [], time: []};

profiles.forEach((sample, index) => {
  const label = (sample.original ? '原版 · ' : 'SakuraTTS · ') + sample.label;
  const kind = 'bench-row' + (sample.original ? ' original' : '') + (sample.featured ? ' featured' : '');
  const memoryRow = document.createElement('div');
  memoryRow.className = kind;
  memoryRow.style.setProperty('--row', index);
  memoryRow.innerHTML = '<span class="bench-label"></span><div class="bench-track"><i class="peak bar"><i class="idle-layer"></i></i></div><span class="peak-value"></span><span class="resident-value idle-only"></span>';
  memoryRow.querySelector('.bench-label').textContent = label;
  memoryRow.querySelector('.peak').style.width = (100 * sample.peak / peakScale) + '%';
  memoryRow.querySelector('.idle-layer').style.width = (100 * sample.idle / sample.peak) + '%';
  counters.peak.push([memoryRow.querySelector('.peak-value'), sample.peak, index]);
  counters.idle.push([memoryRow.querySelector('.resident-value'), sample.idle, index]);
  document.querySelector('#memoryBars').append(memoryRow);

  const row = document.createElement('div');
  row.className = kind;
  row.style.setProperty('--row', index);
  row.innerHTML = '<span class="bench-label"></span><div class="bench-track"><i class="bar"></i></div><b class="reading"></b>';
  row.querySelector('.bench-label').textContent = label;
  row.querySelector('.bar').style.width = (100 * sample.time / timeScale) + '%';
  counters.time.push([row.querySelector('.reading'), sample.time, index]);
  timeBars.append(row);
});

const change = (value, reference) => Math.round(100 * (value - reference) / reference);
const percent = value => (value > 0 ? '+' : '−') + Math.abs(Math.round(value)) + '%';
const stats = {
  peak: [document.querySelector('#peakStat b'), change(standard.peak, baseline.peak)],
  idle: [document.querySelector('#residentStat b'), change(standard.idle, baseline.idle)],
  time: [document.querySelector('#timeStat b'), change(standard.time, baseline.time)]
};
const formats = {peak: mbFormat.format, idle: mbFormat.format, time: value => value.toFixed(3) + ' 秒'};
for (const [key, list] of Object.entries(counters)) for (const [cell, value] of list) cell.textContent = formats[key](value);
for (const [cell, value] of Object.values(stats)) cell.textContent = percent(value);

function countUp(cell, value, format, delay) {
  const token = (cell.countToken ?? 0) + 1;
  cell.countToken = token;
  if (reducedMotion.matches) { cell.textContent = format(value); return; }
  const begin = performance.now() + delay;
  const length = 1100;
  cell.textContent = format(0);
  const tick = now => {
    if (cell.countToken !== token) return;
    const progress = Math.min(1, Math.max(0, (now - begin) / length));
    cell.textContent = format(value * (1 - Math.pow(1 - progress, 3)));
    if (progress < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function countGroup(key, delay) {
  for (const [cell, value, index] of counters[key]) countUp(cell, value, formats[key], delay + index * 80);
  const [cell, value] = stats[key];
  countUp(cell, value, percent, delay + 250);
}

let conversationAnimations = [];

function stopConversation() {
  for (const animation of conversationAnimations) animation.cancel();
  conversationAnimations = [];
}

// One pass per build: a playhead sweeps the shared time axis and each task fills behind it.
function animateConversation(early) {
  stopConversation();
  const offset = early ? 0.14 : 0;
  const requestDuration = 0.08;
  const sweepEnd = early ? 0.88 : 0.62;
  const timing = {duration: reducedMotion.matches ? 1 : 8000, delay: reducedMotion.matches ? 0 : 650, fill: 'both'};
  const phases = [
    ['.ask', offset, requestDuration], ['.reply', offset + requestDuration, 0.24], ['.synth', offset + 0.32, 0.13],
    ['.listen', offset + 0.45, 0.13]
  ];
  if (early) phases.push(['.prepare', offset, 0.19]);
  const hidden = 'inset(0 100% 0 0 round 2cqw)';
  const shown = 'inset(0 0% 0 0 round 2cqw)';
  for (const [selector, start, duration] of phases) {
    const task = wake.querySelector(selector);
    conversationAnimations.push(task.animate([
      {clipPath: hidden, offset: 0},
      {clipPath: hidden, offset: start},
      {clipPath: shown, offset: start + duration},
      {clipPath: shown, offset: 1}
    ], {...timing, pseudoElement: '::before'}));
    conversationAnimations.push(task.animate([
      {color: '#a8a49a', outlineColor: '#d9d5cb', offset: 0},
      {color: '#a8a49a', outlineColor: '#d9d5cb', offset: start},
      {color: '#292824', outlineColor: 'transparent', offset: Math.min(1, start + duration * .6)},
      {color: '#292824', outlineColor: 'transparent', offset: 1}
    ], timing));
  }
  conversationAnimations.push(wake.querySelector('.sweep').animate([
    {left: offset * 100 + '%', opacity: 0, offset: 0},
    {left: offset * 100 + '%', opacity: 0, offset},
    {left: (offset + .01) * 100 + '%', opacity: 1, offset: offset + .01},
    {left: (sweepEnd - .02) * 100 + '%', opacity: 1, offset: sweepEnd - .02},
    {left: sweepEnd * 100 + '%', opacity: 0, offset: sweepEnd},
    {left: sweepEnd * 100 + '%', opacity: 0, offset: 1}
  ], timing));
  if (early) {
    conversationAnimations.push(wake.querySelector('.wake-arrow').animate({
      clipPath: ['inset(0 0 100% -.5cqw)', 'inset(0 0 100% -.5cqw)', 'inset(0 0 0% -.5cqw)', 'inset(0 0 0% -.5cqw)'],
      offset: [0, offset, offset + requestDuration, 1]
    }, timing));
  }
}

function swapIn(element) {
  if (reducedMotion.matches) return;
  element.animate([{opacity: 0, transform: 'translateY(1cqw)'}, {opacity: 1, transform: 'none'}],
    {duration: 650, easing: 'cubic-bezier(.16,1,.3,1)', fill: 'backwards'});
}

function showControls() {
  stage.classList.add('controls');
  clearTimeout(controlsTimer);
  controlsTimer = setTimeout(() => stage.classList.remove('controls'), 1800);
}

function schedule() {
  clearTimeout(timer);
  const current = steps[position];
  const seconds = current.dataset.seconds;
  const followsTake = current === live;
  if (!seconds && !followsTake) playing = false;
  play.disabled = !seconds && !followsTake;
  play.textContent = playing ? '暂停' : '自动播放';
  play.setAttribute('aria-pressed', String(playing));
  if (playing && seconds) timer = setTimeout(() => move(1), Number(seconds) * 1000);
}

// Called by replay.js when the recorded take reaches its end.
function takeEnded() {
  if (!playing || steps[position] !== live) return;
  clearTimeout(timer);
  timer = setTimeout(() => move(1), 1500);
}

function togglePlay() {
  playing = !playing;
  schedule();
  if (playing && steps[position] === live && !takeRunning()) startTake();
}

function render() {
  const current = steps[position];
  const entering = current !== lastPage;
  if (entering && lastPage === live) pauseTake();
  for (const page of pages) {
    page.classList.toggle('active', page === current);
    page.inert = page !== current;
  }
  if (entering && current === live) playing ? startTake() : openTake();
  if (current === wake) {
    const build = position - steps.indexOf(wake);
    const early = build > 0;
    wake.classList.toggle('early', early);
    animateConversation(early);
    const line = document.querySelector('#wakeLine');
    const caption = document.querySelector('#wakeCaption');
    line.textContent = ['模型常驻', 'SakuraTTS 按需唤醒'][build];
    caption.textContent = [
      '发消息前，语音模型已经在显存里。第一句回复一到就能合成，播完后模型也继续留在显存里。',
      '主程序发出大模型请求时，也向语音引擎发送唤醒请求。引擎在等待回复期间加载模型。空闲与保活时间都到期后，服务释放推理占用的显存，回到休眠。',
    ][build];
    if (!entering) { swapIn(line); swapIn(caption); }
    document.querySelector('#wakeNote').textContent = [
      '模型已经加载，大模型的回复一到就能开始合成。等待下一条消息时，模型仍然占用显存。',
      '图中以 managed 模式的标准档为例。如果文字先到，合成只等剩余的加载时间。休眠时推理进程退出，控制服务继续接收请求，下次唤醒时再启动推理进程。',
    ][build];
  }
  if (current !== wake && conversationAnimations.length) stopConversation();
  if (current === staging) {
    const panel = tierPanels[position - steps.indexOf(staging)];
    staging.dataset.tier = panel.dataset.tier;
    for (const tier of tierPanels) tier.hidden = tier !== panel;
  }
  if (current === memory) {
    const idle = steps[position - 1] === memory;
    memory.classList.toggle('show-idle', idle);
    for (const label of memory.querySelectorAll('.idle-only')) {
      label.setAttribute('aria-hidden', String(!idle));
    }
    if (entering) countGroup('peak', 450);
    if (idle && !entering) countGroup('idle', 0);
  }
  if (entering && current === timePage) countGroup('time', 450);
  lastPage = current;
  document.querySelector('#counter').textContent = (position + 1) + ' / ' + steps.length;
  previous.disabled = position === 0;
  next.disabled = position === steps.length - 1;
  schedule();
}

function move(delta) {
  const target = position + delta;
  if (target < 0 || target >= steps.length) return;
  position = target;
  render();
}

previous.onclick = () => move(-1);
next.onclick = () => move(1);
play.onclick = togglePlay;
notes.onclick = () => notes.setAttribute('aria-expanded', String(stage.classList.toggle('showNotes')));
stage.onpointermove = showControls;
stage.onclick = event => {
  if (!event.target.closest('a, button, footer, aside, .live')) move(1);
};
window.addEventListener('keydown', event => {
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.target.matches('input[type=range]')) return;
  if (event.key === ' ' && event.target.closest('button, a')) return;
  if (event.key === 'p' || event.key === 'P') {
    event.preventDefault();
    if (!play.disabled) togglePlay();
  }
  if (['ArrowLeft', 'ArrowRight', ' '].includes(event.key)) {
    event.preventDefault();
    move(event.key === 'ArrowLeft' ? -1 : 1);
  }
});
render();
showControls();
