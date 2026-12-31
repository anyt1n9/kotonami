// kotonami のブラウザ版：エンジン（kotonami.wasm）と辞書を読み込み、打った読みを変換する。
// パソコンでは紙（#paper）が直接キーを受ける（パソコンの日本語入力がオンでも、ローマ字がそのまま届く）。
// スマホなどでは見えない入力欄（#key）にキーボードで打つ。どちらも同じ onKey で扱う。
{
const $ = id => document.getElementById(id);
const enc = new TextEncoder(), dec = new TextDecoder();
const esc = s => String(s).replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
const PAGE = 9;
const touch = matchMedia('(pointer: coarse)').matches;
const paper = $('paper'), key = $('key');
let W = null;          // エンジンの関数
let ready = false;

// 文章：段落の並び（最後が、いま書いている段落）。comp：打っている読み。conv：変換中の区切りと候補
const st = { doc: [''], raw: '', show: '', conv: null, preds: [], psel: -1 };

// ---- エンジンとのやりとり ----------------------------------------------
function call(cmd) {
  const b = enc.encode(JSON.stringify(cmd));
  const p = W.kn_alloc(b.length);
  new Uint8Array(W.memory.buffer, p, b.length).set(b);
  const n = W.kn_call(p, b.length);
  const out = JSON.parse(dec.decode(new Uint8Array(W.memory.buffer, W.kn_result(), n)));
  if (out.error) throw new Error(out.error);
  return out;
}

// URL を読む。onChunk には、それまでに読んだバイト数を渡す
async function fetchBytes(url, onChunk) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`データを読めません（${res.status}）`);
  const r = res.body.getReader(), chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await r.read();
    if (done) break;
    chunks.push(value);
    n += value.length;
    onChunk(n);
  }
  const buf = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  return buf;
}

// zip の中身の一覧（中央ディレクトリから）：名前 → { method, data（圧縮したまま）, size（広げた大きさ） }
function unzipList(buf) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let e = buf.length - 22;
  while (e >= 0 && dv.getUint32(e, true) !== 0x06054b50) e--;
  if (e < 0) throw new Error('データの zip を読めません');
  const out = {};
  let p = dv.getUint32(e + 16, true);
  for (let i = dv.getUint16(e + 10, true); i > 0; i--) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error('データの zip が壊れています');
    const method = dv.getUint16(p + 10, true), csize = dv.getUint32(p + 20, true), size = dv.getUint32(p + 24, true);
    const nl = dv.getUint16(p + 28, true), xl = dv.getUint16(p + 30, true), cl = dv.getUint16(p + 32, true);
    const off = dv.getUint32(p + 42, true);
    const name = dec.decode(buf.subarray(p + 46, p + 46 + nl));
    const start = off + 30 + dv.getUint16(off + 26, true) + dv.getUint16(off + 28, true);
    out[name] = { method, data: buf.subarray(start, start + csize), size };
    p += 46 + nl + xl + cl;
  }
  return out;
}

// zip の中身を広げながら、エンジンの置き場に直接書いて渡す（いくつかに切ってあるものは、順につないで 1 つにする）
async function putData(kind, ent) {
  const list = Array.isArray(ent) ? ent : [ent];
  const size = list.reduce((a, e) => a + e.size, 0);
  const p = W.kn_alloc(size);
  let at = p;
  for (const e of list) {
    if (e.method === 0) {
      new Uint8Array(W.memory.buffer, at, e.size).set(e.data);
    } else if (e.method === 8) {
      const r = new Blob([e.data]).stream().pipeThrough(new DecompressionStream('deflate-raw')).getReader();
      let o = 0;
      for (;;) {
        const { done, value } = await r.read();
        if (done) break;
        if (o + value.length > e.size) throw new Error('データの大きさが合いません');
        new Uint8Array(W.memory.buffer, at + o, value.length).set(value);
        o += value.length;
      }
      if (o !== e.size) throw new Error('データの大きさが合いません');
    } else {
      throw new Error('知らない圧縮の形です（' + e.method + '）');
    }
    at += e.size;
  }
  const len = W.kn_put(kind, p, size);
  const r = JSON.parse(dec.decode(new Uint8Array(W.memory.buffer, W.kn_result(), len)));
  if (r.error) throw new Error(r.error);
  return r;
}

const paint = () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));
const mb = n => (n / 1048576).toFixed(1);

async function boot() {
  const text = $('loadtext'), bar = $('bar'), sub = $('loadsub');
  // エンジンは WebAssembly の SIMD を使う。使えるかを、v128 の定数を返すだけの小さなモジュールで確かめる
  const simd = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 22, 1, 20, 0, 253, 12,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11]);
  if (typeof DecompressionStream === 'undefined' || !WebAssembly.validate(simd)) throw new Error('このブラウザは古いため動きません（新しい Chrome・Edge・Firefox・Safari で開いてください）');
  const man = await (await fetch('data/manifest.json')).json();
  const wasmRes = await fetch('kotonami.wasm');
  if (!wasmRes.ok) throw new Error('kotonami.wasm を読めません');
  const { instance } = await WebAssembly.instantiate(await wasmRes.arrayBuffer(), {});
  W = instance.exports;
  text.textContent = '辞書と基礎の記録を読み込んでいます…';
  // データの zip は、置き場の大きさの上限に合わせていくつかに分けてある。順に読んで、中身の一覧をあわせる
  const ents = {};
  let done = 0;
  for (const url of man.parts ?? [man.data]) {
    const zip = await fetchBytes(url, n => {
      const k = Math.min(done + n, man.bytes);
      bar.style.width = (100 * k / man.bytes).toFixed(1) + '%';
      sub.textContent = `${mb(k)} / ${mb(man.bytes)} MB`;
    });
    done += zip.length;
    Object.assign(ents, unzipList(zip));
  }
  const parts = [['id.def', 0, '品詞の表'], ['conn.bin', 2, 'つながりのコスト'], ['dict.txt', 1, '辞書'], ['base.tsv', 3, '基礎の記録'],
    ['charlm.bin', 4, '文字の言語モデル']];
  for (const [name, kind, label] of parts) {
    if (!ents[name]) {
      if (kind < 3) throw new Error(name + ' がありません');
      continue;
    }
    text.textContent = `${label}を組み立てています…`;
    await paint();
    await putData(kind, ents[name]);
  }
  if (!ents['base.tsv']) { $('optBase').checked = false; $('optBase').disabled = true; }
  await loadModel();
  ready = true;
  $('load').hidden = true;
  render();
  stats();
  if (!touch) paper.focus();
  loadZenz(man.zenz).catch(e => { $('zenzState').textContent = '（読み込めませんでした：' + e.message + '）'; });
}

// zenz（文の候補に点をつける小さな言語モデル）は、変換が使えるようになってから、うしろで読み込む。
// 読み終わるまでは zenz なしで変換する
async function loadZenz(z) {
  const state = $('zenzState');
  if (!z) { state.textContent = '（このページには入っていません）'; $('optZenz').checked = false; $('optZenz').disabled = true; return; }
  if (z.name) $('zenzName').textContent = z.name;
  const ents = {};
  let done = 0;
  for (const url of z.parts) {
    const zip = await fetchBytes(url, n => { state.textContent = `（読み込み中 ${mb(done + n)} / ${mb(z.bytes)} MB）`; });
    done += zip.length;
    Object.assign(ents, unzipList(zip));
  }
  state.textContent = '（組み立て中）';
  await paint();
  const pieces = z.files.filter(n => n.startsWith('zenz.safetensors.')).map(n => ents[n]);
  if (!pieces.length || pieces.some(e => !e)) throw new Error('zenz の重みがそろっていません');
  for (const [kind, name] of [[6, 'zenz-config.json'], [7, 'zenz-vocab.json'], [8, 'zenz-merges.txt']]) {
    if (!ents[name]) throw new Error(name + ' がありません');
    await putData(kind, ents[name]);
  }
  const r = await putData(5, pieces);
  if (!r.zenz) throw new Error('zenz を組み立てられませんでした');
  call({ cmd: 'set', zenz: $('optZenz').checked });
  state.textContent = '';
}

// ---- 保存（このブラウザの中だけ） ------------------------------------------
const DB = 'kotonami', STORE = 'kv', DOC = 'kotonami-doc';
function idb() {
  return new Promise((ok, ng) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE);
    r.onsuccess = () => ok(r.result);
    r.onerror = () => ng(r.error);
  });
}
async function idbGet(k) {
  const db = await idb();
  return new Promise((ok, ng) => {
    const q = db.transaction(STORE).objectStore(STORE).get(k);
    q.onsuccess = () => ok(q.result);
    q.onerror = () => ng(q.error);
  });
}
async function idbPut(k, v) {
  const db = await idb();
  return new Promise((ok, ng) => {
    const t = db.transaction(STORE, 'readwrite');
    t.objectStore(STORE).put(v, k);
    t.oncomplete = ok;
    t.onerror = () => ng(t.error);
  });
}
async function loadModel() {
  try {
    const m = await idbGet('model');
    if (m) call({ cmd: 'import', model: m });
  } catch (e) { /* 保存できないブラウザ：学習はこの間だけ */ }
}
let saving = false;
async function saveModel() {
  if (!ready || saving) return;
  try {
    if (!call({ cmd: 'stats' }).dirty) return;
    saving = true;
    await idbPut('model', call({ cmd: 'export' }).model);
  } catch (e) { /* 保存できなくても続ける */ } finally { saving = false; }
}
setInterval(saveModel, 10000);
addEventListener('visibilitychange', () => document.visibilityState === 'hidden' && saveModel());
addEventListener('pagehide', saveModel);
function saveDoc() {
  try { localStorage.setItem(DOC, JSON.stringify(st.doc)); } catch (e) { /* なくてもよい */ }
}

// ---- 描く --------------------------------------------------------------
function compHTML() {
  if (st.conv) {
    return st.conv.segs.map((g, i) =>
      `<span class="seg${i === st.conv.focus ? ' on' : ''}" data-i="${i}">${esc(g.cands[st.conv.pick[i]].s)}</span>`).join('');
  }
  return st.show ? `<span class="comp">${esc(st.show)}</span>` : '';
}

function render() {
  const last = st.doc.length - 1;
  $('doc').innerHTML = st.doc.map((t, i) =>
    `<p>${esc(t)}${i === last ? compHTML() + '<span class="caret" id="caret"></span>' : ''}</p>`).join('');
  $('hint').hidden = !ready || st.doc.some(t => t) || !!st.show || !!st.conv;
  renderCands();
  // 見えない入力欄を、打っている場所に置く（スマホの日本語入力の候補が、その近くに出るように）
  const c = $('caret');
  if (c) {
    const a = c.getBoundingClientRect(), b = paper.getBoundingClientRect();
    key.style.left = (a.left - b.left) + 'px';
    key.style.top = (a.top - b.top) + 'px';
  }
  $('bConv').disabled = !st.conv && !st.raw;
  $('bPrev').disabled = $('bNext').disabled = !st.conv || st.conv.segs.length < 2;
}

function renderCands() {
  const box = $('cands');
  if (!ready) return;
  if (st.conv) {
    const c = st.conv, g = c.segs[c.focus], k = c.pick[c.focus];
    const page = Math.floor(k / PAGE), n = g.cands.length;
    const items = g.cands.slice(page * PAGE, page * PAGE + PAGE).map((x, j) => {
      const i = page * PAGE + j;
      return `<li class="${i === k ? 'on' : ''}" data-k="${i}"><b>${j + 1}</b><span>${esc(x.s)}</span>${x.why ? `<small>${esc(x.why)}</small>` : ''}</li>`;
    }).join('');
    const pages = Math.ceil(n / PAGE);
    box.innerHTML = `<h2>「${esc(g.r)}」の候補（区切り ${c.focus + 1}／${c.segs.length}${pages > 1 ? `・${page + 1}／${pages} ページ` : ''}）</h2><ol>${items}</ol>`;
    return;
  }
  if (st.preds.length) {
    box.innerHTML = `<h2>予測（Tab で選んで Enter。そのまま Space で変換）</h2><ol>${st.preds.map((x, i) =>
      `<li class="${i === st.psel ? 'on' : ''}" data-p="${i}"><b>${i + 1}</b><span>${esc(x.s)}</span>${x.why ? `<small>${esc(x.why)}</small>` : ''}</li>`).join('')}</ol>`;
    return;
  }
  box.innerHTML = st.show
    ? '<p>Space で変換します。Enter ならひらがなのまま確定します。</p>'
    : '<p>読みを打つと、ここに予測が出ます。Space で変換すると、区切りごとの候補と、その候補が上がった理由が出ます。</p>';
}

function say(t) { $('msg').textContent = t || ''; }

function stats() {
  if (!ready) return;
  const r = call({ cmd: 'stats' }), s = r.stats;
  const show = [['覚えた語の延べ数', s['覚えた語の延べ数']], ['読み', s['読みの数']], ['話題の語', s['話題の語']], ['表記の記録', s['表記を覚えた語の芯']]];
  if (s['文書の数']) show.push(['文書', s['文書の数']]);
  $('stats').innerHTML = show.map(([l, v]) => `<div><b>${Number(v).toLocaleString('ja-JP')}</b>${esc(l)}</div>`).join('');
  $('bUnlearn').disabled = learning || !r.text_undo;
}

// ---- 打つ・変換する ------------------------------------------------------
let predTimer = 0;
function setRaw(raw, fromInput) {
  st.raw = raw;
  if (!fromInput) key.value = raw;
  st.show = raw ? call({ cmd: 'kana', raw }).show : '';
  st.psel = -1;
  clearTimeout(predTimer);
  if (!raw) st.preds = [];
  else predTimer = setTimeout(() => {
    if (!st.raw || st.conv) return;
    // 1 字目から（h のような打ちかけのローマ字でも）、確定した文章に続く語を出す
    const r = call({ cmd: 'predict', raw: st.raw });
    st.preds = r.preds || [];
    st.psel = -1;
    renderCands();
  }, 80);
  render();
}

function append(text) {
  st.doc[st.doc.length - 1] += text;
  st.conv = null;
  st.preds = [];
  setRaw('');
  saveDoc();
  stats();
}

function convert() {
  if (!st.raw) return;
  const r = call({ cmd: 'convert', raw: st.raw });
  if (r.bad) { say(`ローマ字として読めない所があります（${r.bad}）`); return; }
  say('');
  clearTimeout(predTimer);
  st.preds = [];
  st.conv = { segs: r.segs, pick: r.segs.map(() => 0), focus: 0 };
  render();
}
function stepCand(d) {
  const c = st.conv, n = c.segs[c.focus].cands.length;
  c.pick[c.focus] = (c.pick[c.focus] + d + n) % n;
  render();
}
function pickNum(n) {
  const c = st.conv, page = Math.floor(c.pick[c.focus] / PAGE), i = page * PAGE + n - 1;
  if (i >= c.segs[c.focus].cands.length) return;
  c.pick[c.focus] = i;
  if (c.focus < c.segs.length - 1) c.focus++;
  render();
}
function moveSeg(d) {
  const c = st.conv;
  c.focus = Math.max(0, Math.min(c.segs.length - 1, c.focus + d));
  render();
}
function confirmConv() {
  const r = call({ cmd: 'confirm', picks: st.conv.pick });
  append(r.text);
}
function confirmComp() {
  if (st.psel >= 0) { append(call({ cmd: 'confirm_pred', i: st.psel }).text); return; }
  const kana = call({ cmd: 'kana', raw: st.raw }).kana;
  if (kana) append(call({ cmd: 'confirm_text', text: kana }).text);
}
function stepPred(d) {
  const n = st.preds.length;
  if (!n) return;
  st.psel = st.psel < 0 ? (d > 0 ? 0 : n - 1) : (st.psel + d + n) % n;
  renderCands();
}
function cancelConv() {
  st.conv = null;
  setRaw(st.raw);
}
function backspace() {
  // 見えている読みの最後の 1 文字を消す（かさ → か。打ちかけのローマ字も 1 文字）
  setRaw([...st.show].slice(0, -1).join(''));
}
function undo() {
  const r = call({ cmd: 'undo' });
  const i = st.doc.length - 1;
  if (r.none) {
    // この段落で確定したものがない：前から残っている文字を 1 つ消す（段落の頭なら前の段落とつなぐ）
    if (st.doc[i]) st.doc[i] = [...st.doc[i]].slice(0, -1).join('');
    else if (i > 0) st.doc.pop();
    saveDoc();
    render();
    return;
  }
  if (st.doc[i].endsWith(r.text)) st.doc[i] = st.doc[i].slice(0, -r.text.length);
  saveDoc();
  stats();
  setRaw(r.reading);
  say(`「${r.text}」を取り消しました（学習も戻しました）`);
}
function newPara() {
  call({ cmd: 'newpara' });
  st.doc.push('');
  saveDoc();
  stats();
  render();
}

function onKey(e, fromInput) {
  if (!ready || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.isComposing || e.keyCode === 229) return;
  const k = e.key;
  const printable = k.length === 1 && k !== ' ';
  try {
    if (st.conv) {
      if (k === ' ' || k === 'ArrowDown') stepCand(e.shiftKey ? -1 : 1);
      else if (k === 'ArrowUp') stepCand(-1);
      else if (k === 'ArrowRight') moveSeg(1);
      else if (k === 'ArrowLeft') moveSeg(-1);
      else if (/^[1-9]$/.test(k)) pickNum(+k);
      else if (k === 'PageDown') stepCand(PAGE);
      else if (k === 'PageUp') stepCand(-PAGE);
      else if (k === 'Enter') confirmConv();
      else if (k === 'Escape' || k === 'Backspace') cancelConv();
      else if (printable) {
        confirmConv();
        if (fromInput) return; // 入力欄に字が入るのに任せる
        setRaw(k.toLowerCase());
      } else return;
      e.preventDefault();
      return;
    }
    if (st.raw) {
      if (k === ' ') convert();
      else if (k === 'Enter') confirmComp();
      else if (k === 'Tab' || k === 'ArrowDown') stepPred(e.shiftKey ? -1 : 1);
      else if (k === 'ArrowUp') stepPred(-1);
      else if (k === 'Escape') setRaw('');
      else if (k === 'Backspace') backspace();
      else if (k === 'ArrowLeft' || k === 'ArrowRight') { /* 読みの中は動かない */ }
      else if (printable) {
        if (fromInput) return;
        setRaw(st.raw + k.toLowerCase());
      } else return;
      e.preventDefault();
      return;
    }
    if (k === 'Enter') newPara();
    else if (k === 'Backspace') undo();
    else if (k === ' ') append(call({ cmd: 'confirm_text', text: '\u3000' }).text);
    else if (printable) {
      if (fromInput) return;
      setRaw(k.toLowerCase());
    } else return;
    e.preventDefault();
  } catch (err) {
    say('うまく動きませんでした：' + err.message);
    e.preventDefault();
  }
}

paper.addEventListener('keydown', e => { if (e.target === paper) onKey(e, false); });
key.addEventListener('keydown', e => onKey(e, true));
key.addEventListener('input', () => {
  if (!ready) return;
  // スマホのキーボード：字が入ったあとに知らせが来る。変換中なら先に確定する
  if (st.conv) { const v = key.value; confirmConv(); key.value = v; }
  setRaw(key.value.toLowerCase(), true);
});
// パソコンの日本語入力がオンのまま入力欄に打った（スマホでは、かなを打って確定してから［変換］を押す）
key.addEventListener('compositionstart', () => {
  $('ime').hidden = false;
  $('ime').textContent = touch
    ? 'キーボードでかなを打ったら、キーボードの側で確定してから［変換・次候補］を押してください。ローマ字入力のキーボードなら、そのまま打てます。'
    : 'パソコンの日本語入力の変換が働いています。紙の上を一度押してから打ってください。';
});
paper.addEventListener('focus', () => paper.classList.add('focus'));
paper.addEventListener('blur', () => paper.classList.remove('focus'));
key.addEventListener('focus', () => paper.classList.add('focus'));
key.addEventListener('blur', () => paper.classList.remove('focus'));

function focusInput() { (touch ? key : paper).focus({ preventScroll: true }); }
paper.addEventListener('click', e => {
  const seg = e.target.closest('.seg');
  if (seg && st.conv) { st.conv.focus = +seg.dataset.i; render(); }
  focusInput();
});
$('cands').addEventListener('click', e => {
  const li = e.target.closest('li');
  if (!li || !ready) return;
  try {
    if (li.dataset.k !== undefined && st.conv) { st.conv.pick[st.conv.focus] = +li.dataset.k; if (st.conv.focus < st.conv.segs.length - 1) st.conv.focus++; render(); }
    else if (li.dataset.p !== undefined) append(call({ cmd: 'confirm_pred', i: +li.dataset.p }).text);
  } catch (err) { say('うまく動きませんでした：' + err.message); }
  focusInput();
});

// 画面のボタン（押しても、打つ場所から外れないように）
const act = {
  bConv: () => st.conv ? stepCand(1) : convert(),
  bPrev: () => st.conv && moveSeg(-1),
  bNext: () => st.conv && moveSeg(1),
  bOk: () => st.conv ? confirmConv() : st.raw ? confirmComp() : null,
  bBack: () => st.conv ? cancelConv() : st.raw ? backspace() : undo(),
  bPara: () => { if (st.conv) confirmConv(); else if (st.raw) confirmComp(); newPara(); },
};
for (const [id, f] of Object.entries(act)) {
  const b = $(id);
  b.addEventListener('pointerdown', e => e.preventDefault());
  b.addEventListener('click', () => {
    if (!ready) return;
    try { f(); } catch (err) { say('うまく動きませんでした：' + err.message); }
    focusInput();
  });
}

// ---- 学習・文章の操作 ------------------------------------------------------
$('optLearn').addEventListener('change', e => ready && call({ cmd: 'set', learn: e.target.checked }));
$('optBase').addEventListener('change', e => ready && call({ cmd: 'set', base: e.target.checked }));
$('optZenz').addEventListener('change', e => ready && call({ cmd: 'set', zenz: e.target.checked }));
$('bForget').addEventListener('click', () => {
  const w = $('forgetWord').value.trim();
  if (!ready || !w) return;
  const n = call({ cmd: 'forget', surface: w }).removed;
  say(`「${w}」の記録を ${n} 回分消しました`);
  $('forgetWord').value = '';
  stats();
  if ($('wordsBox').open) showWords();
});

// 覚えた語の一覧（よく使った順、または表記か読みで探す）。行ごとに忘れさせられる
const WORDS_MAX = 100;
function showWords() {
  if (!ready) return;
  const q = $('wordsQuery').value.trim();
  const ws = call({ cmd: 'words', query: q, limit: WORDS_MAX }).words;
  $('wordsList').innerHTML = ws.map((w, i) =>
    `<li><span class="w">${esc(w['表記'])}<small>${esc(w['読み'].join('・'))}</small></span>` +
    `<span class="n">${Number(w['回数']).toLocaleString('ja-JP')} 回</span>` +
    `<button data-i="${i}" aria-label="「${esc(w['表記'])}」を忘れる">忘れる</button></li>`).join('');
  $('wordsList').querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
    const w = ws[Number(b.dataset.i)]['表記'];
    const n = call({ cmd: 'forget', surface: w }).removed;
    say(`「${w}」の記録を ${n} 回分消しました`);
    stats();
    showWords();
  }));
  $('wordsNote').textContent = ws.length === 0 ? (q ? `「${q}」を含む覚えた語はありません` : 'まだ覚えた語はありません')
    : ws.length === WORDS_MAX ? `多く使った順に ${WORDS_MAX} 語まで出しています。ほかの語は探してください` : '';
}
$('wordsBox').addEventListener('toggle', () => { if ($('wordsBox').open) showWords(); });
$('bWords').addEventListener('click', showWords);
$('wordsQuery').addEventListener('keydown', e => { if (e.key === 'Enter') showWords(); });

let downloads = null;
window.claude?.use?.('downloads').then(d => { downloads = d; }).catch(() => {});
$('bExport').addEventListener('click', async () => {
  if (!ready) return;
  const model = call({ cmd: 'export' }).model;
  try {
    if (downloads) {
      await downloads.save({ filename: 'kotonami-学習.json', data: model });
      say('学習を書き出しました');
    } else {
      await navigator.clipboard.writeText(model);
      say('学習（JSON）をコピーしました。テキストファイルに貼り付けて、kotonami-学習.json として保存してください');
    }
  } catch (e) {
    say('書き出せませんでした（' + e.message + '）');
  }
  saveModel();
});
$('importFile').addEventListener('change', async e => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f || !ready) return;
  try {
    call({ cmd: 'import', model: await f.text() });
    say(`「${f.name}」の学習を読み込みました`);
    stats();
    await idbPut('model', call({ cmd: 'export' }).model).catch(() => {});
  } catch (err) { say('読み込めませんでした：' + err.message); }
});

// 自分の文章から学ぶ：行の切れ目で分けて少しずつ渡す（そのあいだも画面が止まらないように）
const LEARN_CHUNK = 20000, LEARN_MAX = 5000000;
let learning = false;
// docs：[文書の名前, 文章] の並び。文書ごとに記録を分けて覚える（いま打っている話題に近い文書の記録ほど強く効く）。
// 学べたら true
async function learnFrom(docs, label) {
  if (!ready || learning) return false;
  docs = docs.filter(([, t]) => t.trim());
  if (!docs.length) { say('学ぶ文章がありません'); return false; }
  const total = docs.reduce((a, [, t]) => a + t.length, 0);
  if (total > LEARN_MAX) { say(`文章が長すぎます（${LEARN_MAX.toLocaleString('ja-JP')} 字まで）。分けて読ませてください`); return false; }
  let ok = false;
  learning = true;
  $('bLearnText').disabled = $('bUnlearn').disabled = true;
  $('learnFile').disabled = true;
  let n = 0, done = 0, begin = true, doc = null, chunk = [], size = 0;
  const flush = async () => {
    if (!chunk.length) return;
    if (begin) { say('辞書の索引を作っています…'); await paint(); }
    const c = { cmd: 'learn_text', text: chunk.join('\n'), begin };
    if (doc !== null) c.doc = doc;
    n += call(c).sentences;
    begin = false;
    doc = null;
    done += size;
    chunk = [];
    size = 0;
    say(`学んでいます… ${Math.min(100, Math.round(100 * done / total))}%`);
    await paint();
  };
  try {
    for (const [name, text] of docs) {
      await flush();
      doc = name;
      for (const line of text.split(/\r\n|\r|\n/)) {
        chunk.push(line);
        size += line.length + 1;
        if (size >= LEARN_CHUNK) await flush();
      }
    }
    await flush();
    say(`${label}から ${n.toLocaleString('ja-JP')} 文を学びました`);
    ok = true;
  } catch (err) {
    say('学べませんでした：' + err.message);
  } finally {
    try { call({ cmd: 'learn_end' }); } catch (e) { /* まだ読み込みを始めていない */ }
    learning = false;
    $('bLearnText').disabled = false;
    $('learnFile').disabled = false;
    stats();
    saveModel();
  }
  return ok;
}
// ファイルの文字：UTF-8 として読めなければ Shift_JIS
async function readText(f) {
  const b = new Uint8Array(await f.arrayBuffer());
  try { return new TextDecoder('utf-8', { fatal: true }).decode(b); } catch (e) { return new TextDecoder('shift_jis').decode(b); }
}
$('bLearnText').addEventListener('click', async () => {
  const t = $('learnText');
  const name = `貼り付けた文章（${new Date().toLocaleString('ja-JP')}）`;
  if (await learnFrom([[name, t.value]], '貼り付けた文章')) t.value = '';
});
$('learnFile').addEventListener('change', async e => {
  const fs = [...e.target.files];
  e.target.value = '';
  if (!fs.length || !ready) return;
  try {
    const texts = await Promise.all(fs.map(readText));
    await learnFrom(fs.map((f, i) => [f.name, texts[i]]), fs.length === 1 ? `「${fs[0].name}」` : `${fs.length} つのファイル`);
  } catch (err) { say('読み込めませんでした：' + err.message); }
});
$('bUnlearn').addEventListener('click', () => {
  if (!ready || learning) return;
  try {
    call({ cmd: 'unlearn_text' });
    say('最後に読ませた文章の学習を取り消しました');
    stats();
    idbPut('model', call({ cmd: 'export' }).model).catch(() => {});
  } catch (err) { say('取り消せませんでした：' + err.message); }
});

// 2 度押しで実行するボタン（消すもの）
function twice(id, label, f) {
  const b = $(id), text = b.textContent;
  let armed = 0;
  b.addEventListener('click', () => {
    if (!ready) return;
    if (!armed) {
      b.textContent = label;
      armed = setTimeout(() => { armed = 0; b.textContent = text; }, 4000);
      return;
    }
    clearTimeout(armed);
    armed = 0;
    b.textContent = text;
    f();
  });
}
twice('bReset', 'もう一度押すと消します', () => {
  call({ cmd: 'reset' });
  idbPut('model', call({ cmd: 'export' }).model).catch(() => {});
  stats();
  say('学習を消しました');
});
twice('bClear', 'もう一度押すと消します', () => {
  call({ cmd: 'newpara' });
  st.doc = [''];
  st.conv = null;
  setRaw('');
  saveDoc();
  say('文章を消しました');
});
$('bCopy').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(st.doc.join('\n'));
    say('文章をコピーしました');
  } catch (e) { say('コピーできませんでした'); }
});

// ---- 始める --------------------------------------------------------------
function start(data) {
  let doc = data?.doc;
  if (!Array.isArray(doc)) {
    try { doc = JSON.parse(localStorage.getItem(DOC) || 'null'); } catch (e) { doc = null; }
  }
  if (Array.isArray(doc) && doc.length && doc.every(t => typeof t === 'string')) st.doc = doc;
  render();
  boot().catch(err => {
    $('loadtext').textContent = '読み込めませんでした：' + err.message;
    $('loadsub').textContent = 'ページを読み込み直すと、もう一度試します';
  });
}
window.claude?.hot?.snapshot?.(() => ({ doc: st.doc }));
const hot = window.claude?.hot;
if (hot?.ready) hot.ready(start); else start(hot?.data ?? {});
}
