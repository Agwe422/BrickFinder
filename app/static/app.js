// BrickFinder app: scan a pile -> pick a build -> build it step by step
import { Viewer } from './viewer.js';

const $ = id => document.getElementById(id);

const state = {
  info: null,         // parts, colors and what the detector knows (from /api/info)
  scan: null,         // the last photo: {scan_id, width, height, pieces}
  conf: 0.25,         // only count guesses at least this sure
  colorSwaps: false,  // allow any color of the right part
  build: null,        // the build being made
  step: 0,
  got: {},            // "step|part|color" -> list of pile pieces used for it
  found: null,        // piece being shown with "Find it"
  showGuesses: false, // "Can't find it" was pressed
  cantFind: 0,
};

let viewer = null;

// ---------- helpers ----------

function show(view) {
  for (const v of ['scan', 'builds', 'build']) {
    $(v + '-view').hidden = v !== view;
    $('nav-' + v).classList.toggle('active', v === view);
  }
  window.scrollTo(0, 0);
}

// makes text from the data files safe to put in the page
function esc(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function partName(part) {
  return esc(state.info.parts[part] || 'Part ' + part);
}

function colorInfo(color) {
  return state.info.colors[color] || null;
}

function colorHtml(color) {
  const c = colorInfo(color);
  if (!c) return 'any color';
  return `<span class="swatch" style="background:${esc(c.hex)}"></span>${esc(c.name)}`;
}

function useColor() {
  return state.info.knows_color && !state.colorSwaps;
}

// pile pieces the model is sure enough about
function pilePieces() {
  return state.scan.pieces.filter(p => p.conf >= state.conf);
}

function sameColor(a, b) {
  return !useColor() || a === b;
}

// draws boxes on a photo. boxes = [{box, label, style}]
// shade = darken everything outside the boxes so they stand out
function drawBoxes(svg, boxes, shade = false) {
  const w = state.scan.width;
  const h = state.scan.height;
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svg.setAttribute('preserveAspectRatio', 'none');
  const size = w / 45; // label size relative to the photo
  let html = '';
  if (shade && boxes.length) {
    const pad = w / 200;
    const holes = boxes.map(b => {
      const [x1, y1, x2, y2] = b.box;
      return `<rect class="hole" x="${x1 - pad}" y="${y1 - pad}" width="${x2 - x1 + 2 * pad}" height="${y2 - y1 + 2 * pad}"></rect>`;
    }).join('');
    html += `<mask id="${svg.id}-mask"><rect class="keep" x="0" y="0" width="${w}" height="${h}"></rect>${holes}</mask>`;
    html += `<rect class="shade" x="0" y="0" width="${w}" height="${h}" mask="url(#${svg.id}-mask)"></rect>`;
  }
  for (const b of boxes) {
    const [x1, y1, x2, y2] = b.box;
    html += `<rect class="${b.style || ''}" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}"></rect>`;
    if (b.label) {
      html += `<rect class="label-bg" x="${x1}" y="${y1 - size}" width="${size}" height="${size}"></rect>`;
      html += `<text x="${x1 + size * 0.25}" y="${y1 - size * 0.2}" font-size="${size * 0.85}">${b.label}</text>`;
    }
  }
  svg.innerHTML = html;
}

// ---------- 1. scan ----------

async function sendPhoto(file) {
  $('scan-status').textContent = 'Looking for pieces...';
  $('scan-result').hidden = true;
  const form = new FormData();
  form.append('photo', file);
  const res = await fetch('/api/scan', { method: 'POST', body: form });
  if (!res.ok) {
    $('scan-status').textContent = 'Something went wrong: ' + (await res.json()).detail;
    return;
  }
  state.scan = await res.json();
  for (const key in state.got) state.got[key] = []; // old boxes don't match the new photo
  $('scan-status').textContent = '';
  $('scan-photo').src = `/api/scan/${state.scan.scan_id}.jpg`;
  $('build-photo').src = $('scan-photo').src;
  $('drop').hidden = true;
  $('scan-result').hidden = false;
  showScan();
}

function showScan() {
  const pieces = pilePieces();
  $('conf-label').textContent = Math.round(state.conf * 100) + '%';
  $('found-title').textContent = `Found ${pieces.length} pieces`;
  $('color-note').hidden = state.info.knows_color;
  drawBoxes($('scan-boxes'), pieces.map(p => ({ box: p.box })));

  // group the same part + color together
  const groups = {};
  for (const p of pieces) {
    const key = p.part + '|' + p.color;
    groups[key] = groups[key] || { part: p.part, color: p.color, count: 0 };
    groups[key].count++;
  }
  const list = Object.values(groups).sort((a, b) => b.count - a.count);
  $('found-list').innerHTML = list.map(g => `
    <li><span class="count">${g.count}&times;</span>
      <span class="name">${partName(g.part)}<small>${colorHtml(g.color)} &middot; ${g.part}</small></span></li>`).join('')
    || '<li>No pieces found. Try a closer photo with more light.</li>';
  $('to-builds').disabled = pieces.length === 0;
  $('back-to-build').hidden = !state.build;
}

$('photo-input').addEventListener('change', e => {
  if (e.target.files[0]) sendPhoto(e.target.files[0]);
  e.target.value = '';
});

const drop = $('drop');
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('dragging'); });
drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
drop.addEventListener('drop', e => {
  e.preventDefault();
  drop.classList.remove('dragging');
  if (e.dataTransfer.files[0]) sendPhoto(e.dataTransfer.files[0]);
});

$('conf').addEventListener('input', e => {
  state.conf = e.target.value / 100;
  showScan();
});

$('new-photo').addEventListener('click', () => {
  $('drop').hidden = false;
  $('scan-result').hidden = true;
});

$('to-builds').addEventListener('click', loadBuilds);
$('back-to-build').addEventListener('click', () => { show('build'); showStep(); });

// ---------- 2. pick a build ----------

async function loadBuilds() {
  show('builds');
  $('builds-status').textContent = 'Finding builds...';
  $('ready').innerHTML = '';
  $('almost').innerHTML = '';
  const res = await fetch('/api/suggest', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ pieces: pilePieces().map(p => [p.part, p.color]), color_swaps: state.colorSwaps }),
  });
  const data = await res.json();
  const ready = data.builds.filter(b => b.num_missing === 0);
  const almost = data.builds.filter(b => b.num_missing > 0);

  $('ready').innerHTML = ready.map(buildCard).join('');
  $('almost').innerHTML = almost.map(buildCard).join('');
  $('ready-title').hidden = ready.length === 0;
  $('almost-title').hidden = almost.length === 0;

  if (state.info.num_builds === 0) {
    $('builds-status').textContent = `The loaded model only knows ${state.info.num_parts} kinds of pieces, and no set in `
      + 'the library is made only of those. Builds will show up once the model knows more parts.';
  } else if (data.builds.length === 0) {
    $('builds-status').textContent = 'No builds match these pieces yet. Try a photo with more pieces'
      + (state.info.knows_color && !state.colorSwaps ? ', or allow different colors.' : '.');
  } else {
    $('builds-status').textContent = data.color_used ? '' : 'Colors are not being checked, so you might need to swap some colors.';
  }
  if (state.info.test_builds) {
    $('builds-status').textContent = `Test mode: showing every build, even though the model only knows `
      + `${state.info.num_parts} kinds of pieces. ` + $('builds-status').textContent;
  }

  document.querySelectorAll('.card').forEach(card => card.addEventListener('click', () => openBuild(card.dataset.id)));
}

function buildCard(b) {
  let missing = b.missing.slice(0, 5).map(([part, color, n]) => {
    const c = colorInfo(color);
    return `${n}&times; ${partName(part)}${c ? ' (' + esc(c.name) + ')' : ''}`;
  }).join(', ');
  if (b.missing.length > 5) missing += ` and ${b.missing.length - 5} more`;
  const id = esc(b.id);
  return `
    <button class="card" data-id="${id}">
      <img src="/thumbs/${encodeURIComponent(b.id)}.png" alt="" loading="lazy" onerror="this.style.visibility='hidden'">
      <div class="info">
        <b>${esc(b.name)}</b>
        <span>Set ${id} &middot; ${esc(b.year)} &middot; ${esc(b.theme)}</span>
        <span>${b.num_pieces} pieces &middot; ${b.num_steps} steps</span>
        ${b.num_missing ? `<span class="missing">Missing ${missing}</span>` : ''}
      </div>
    </button>`;
}

$('color-swaps').addEventListener('change', e => {
  state.colorSwaps = e.target.checked;
  loadBuilds();
});

// ---------- 3. build it ----------

async function openBuild(id) {
  state.build = await (await fetch('/api/builds/' + encodeURIComponent(id))).json();
  state.step = 0;
  state.got = {};
  state.found = null;
  state.cantFind = 0;
  show('build');
  $('build-name').textContent = state.build.name;
  $('build-meta').textContent = `Set ${state.build.id} · ${state.build.year} · ${state.build.num_pieces} pieces · LDraw model by ${state.build.author}`;

  if (!viewer) viewer = new Viewer($('viewer'));
  $('viewer-status').hidden = false;
  $('viewer-status').textContent = 'Loading 3D model...';
  showStep();
  try {
    await viewer.load(`/models/${encodeURIComponent(id)}.ldr`);
    $('viewer-status').hidden = true;
  } catch (err) {
    $('viewer-status').textContent = 'Could not load the 3D model.';
    console.error(err);
  }
  showStep();
}

function stepPieces() {
  return state.build.steps[state.step].map(([part, color, count]) => ({ part, color, count }));
}

// pile pieces that match a piece and haven't been used yet, most sure first
function matches(piece, minConf) {
  const used = new Set(Object.values(state.got).flat());
  return state.scan.pieces
    .map((p, i) => ({ ...p, index: i }))
    .filter(p => p.part === piece.part && sameColor(p.color, piece.color) && p.conf >= minConf && !used.has(p.index));
}

function showStep() {
  const b = state.build;
  const done = state.step >= b.num_steps;
  $('step-panel').hidden = done;
  $('done-panel').hidden = !done;
  $('prev').disabled = state.step === 0;
  $('next').textContent = state.step === b.num_steps - 1 ? 'Finish' : 'Next →';
  $('next').disabled = done;
  $('step-label').textContent = done ? 'Finished!' : `Step ${state.step + 1} of ${b.num_steps}`;
  $('step-fill').style.width = (100 * Math.min(state.step + 1, b.num_steps)) / b.num_steps + '%';

  if (viewer?.model) {
    if (done) viewer.showAll();
    else viewer.showStep(state.step);
  }

  if (done) {
    let summary = `${b.num_pieces} pieces in ${b.num_steps} steps. `;
    if (state.cantFind === 0) summary += 'The finder found every piece you looked for.';
    else if (state.cantFind === 1) summary += 'You pressed "Can\'t find it" once.';
    else summary += `You pressed "Can't find it" ${state.cantFind} times.`;
    $('done-summary').textContent = summary;
    return;
  }

  $('rescan-hint').hidden = !(state.step > 0 && state.step % 5 === 0);

  $('step-pieces').innerHTML = stepPieces().map((p, i) => {
    const key = `${state.step}|${p.part}|${p.color}`;
    const got = !!state.got[key];
    const seen = matches(p, state.conf).length + (state.got[key] || []).length;
    const img = viewer?.partImage(b.part_files[p.part] || p.part, p.color);
    return `
      <li class="${got ? 'done' : ''}">
        ${img ? `<img src="${img}" alt="">` : ''}
        <span class="count">${p.count}&times;</span>
        <span class="name">${partName(p.part)}
          <small>${colorHtml(p.color)} &middot; ${p.part}</small>
          <small class="${seen >= p.count ? 'seen' : 'not-seen'}">${seen ? seen + ' in your photo' : 'not seen in your photo'}</small>
        </span>
        <span class="row">
          <button class="small-button find" data-i="${i}">Find it</button>
          <label class="check"><input type="checkbox" class="got" data-i="${i}" ${got ? 'checked' : ''}> Got it</label>
        </span>
      </li>`;
  }).join('');

  document.querySelectorAll('.find').forEach(btn => btn.addEventListener('click', () => {
    state.found = stepPieces()[btn.dataset.i];
    state.showGuesses = false;
    showFound();
  }));
  document.querySelectorAll('.got').forEach(box => box.addEventListener('change', () => {
    gotPiece(stepPieces()[box.dataset.i], box.checked);
  }));

  showFound();
}

// boxes on the small photo for the piece we're looking for
function showFound() {
  const piece = state.found;
  if (!piece || !state.scan) {
    drawBoxes($('build-boxes'), []);
    $('find-status').textContent = 'Press "Find it" to see where a piece is in your photo.';
    return;
  }
  const name = `${partName(piece.part)} (${esc(colorInfo(piece.color)?.name || 'any color')})`;
  let list = matches(piece, state.showGuesses ? 0.05 : state.conf);
  if (state.showGuesses) list = list.slice(0, 5);

  drawBoxes($('build-boxes'), list.map((p, i) => ({
    box: p.box,
    label: i < 3 || state.showGuesses ? String(i + 1) : '',
    style: state.showGuesses ? 'guess' : '',
  })), true);

  const status = $('find-status');
  if (list.length && state.showGuesses) {
    status.innerHTML = `Best guesses for the ${name}, numbered from most to least likely.`;
  } else if (list.length) {
    status.innerHTML = `${list.length} &times; ${name} in your photo, numbered from most to least sure. `
      + `<button class="small-button" id="cant-find">Can't find it</button>`;
    $('cant-find').addEventListener('click', () => {
      state.cantFind++;
      state.showGuesses = true;
      showFound();
    });
  } else {
    status.innerHTML = `The model didn't see a ${name} in this photo. Look in the pile yourself, or retake the photo.`;
  }
}

// "Got it" uses up pieces in the photo so they aren't shown again
function gotPiece(piece, checked) {
  const key = `${state.step}|${piece.part}|${piece.color}`;
  if (checked) {
    state.got[key] = matches(piece, state.conf).slice(0, piece.count).map(p => p.index);
  } else {
    delete state.got[key];
  }
  if (state.found && state.found.part === piece.part && state.found.color === piece.color) state.found = null;
  showStep();
}

function go(delta) {
  const next = state.step + delta;
  if (next < 0 || next > state.build.num_steps) return;
  state.step = next;
  state.found = null;
  showStep();
}

$('prev').addEventListener('click', () => go(-1));
$('next').addEventListener('click', () => go(1));
document.addEventListener('keydown', e => {
  if ($('build-view').hidden || e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight') go(1);
  if (e.key === 'ArrowLeft') go(-1);
});

$('retake').addEventListener('click', () => {
  show('scan');
  $('drop').hidden = false;
  $('scan-result').hidden = true;
});
$('to-builds-2').addEventListener('click', loadBuilds);
$('done-builds').addEventListener('click', loadBuilds);

// ---------- start ----------

state.info = await (await fetch('/api/info')).json();
