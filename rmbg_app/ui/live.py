"""Browser-rendered live components: hero, status strip (poller), queue table, models table.

One poller calls `rm_snapshot` through gr.HTML server functions (direct POSTs, outside the Gradio queue, so it
stays instant while the GPU works). It renders the status strip itself, broadcasts the snapshot to the other
components (queue, models) and fires one Gradio 'click' event only when results changed.
"""
from __future__ import annotations

import html
import json
import time
from typing import Callable

import gradio as gr

from .. import VERSION, catalog, vram
from ..config import PATREON_URL


def hero() -> gr.HTML:
    info = vram.gpu_info()
    gpu = f"{info['name']} · {info['total_gb']:.0f} GB" if info else "No NVIDIA GPU detected"
    body = f"""
<div class="rm-hero">
  <div class="rm-hero-main">
    <div class="rm-logo">✂</div>
    <div>
      <div class="rm-title">SECourses Cutout Studio<span class="rm-ver">V{VERSION}</span></div>
      <div class="rm-sub">AI background remover · video matting · object studio · green screen keyer · motion capture</div>
    </div>
  </div>
  <div class="rm-hero-right">
    <span class="rm-chip" id="rm-gpu-chip" title="GPU">🖥 {html.escape(gpu)}</span>
    <button type="button" class="rm-btn-ghost rm-theme-toggle">🌓 Theme</button>
    <a class="rm-btn-ghost" href="{PATREON_URL}" target="_blank" rel="noopener">Patreon post ↗</a>
  </div>
</div>"""
    js = """
const t = element.querySelector('.rm-theme-toggle');
const paint = () => { const d = document.body.classList.contains('dark'); if (t) t.textContent = d ? '☀️ Light' : '🌙 Dark'; };
paint();
if (t) t.addEventListener('click', () => {
  const mode = document.body.classList.contains('dark') ? 'light' : 'dark';
  document.body.classList.toggle('dark', mode === 'dark');
  try { localStorage.setItem('rmbg_theme', mode); } catch (e) {}
  const url = new URL(window.location.href); url.searchParams.set('__theme', mode);
  window.history.replaceState(null, '', url.toString()); paint();
});
new MutationObserver(paint).observe(document.body, { attributes: true, attributeFilter: ['class'] });
"""
    return gr.HTML(body, js_on_load=js, apply_default_css=False, padding=False, elem_id="rm-hero")


LIVE_JS = r"""
const root = element.querySelector('.rm-live-root') || element;
let busy = false, lastItems = null, timer = null, lastSig = '', confirmTimer = null;
const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmtEta = (s) => { if (s == null || !isFinite(s)) return ''; s = Math.max(0, Math.round(s));
  const m = Math.floor(s / 60), r = s % 60; return m ? `${m}m ${r}s left` : `${r}s left`; };
const render = (s) => {
  const cur = s.current; const st = s.worker || 'stopped';
  const dot = cur ? 'busy' : (st === 'error' ? 'error' : (st === 'ready' ? 'ready' : ''));
  const g = s.gpu_line || '';
  const title = cur ? esc(cur.title) : (s.queued ? `${s.queued} job(s) waiting` + (s.paused ? ' (queue paused)' : '') : 'Ready');
  const msg = cur ? esc(cur.msg) + (cur.eta ? ' · ' + fmtEta(cur.eta) : '') : (st === 'stopped' ? 'GPU worker starts with the first job' : 'Idle · models stay loaded for the next job');
  const pct = cur ? Math.round(100 * (cur.frac || 0)) : 0;
  const sig = [dot, title, msg, pct, g, !!cur, s.paused].join('|');
  if (sig === lastSig) return; lastSig = sig;
  root.innerHTML = `<div class="rm-live ${cur ? '' : 'idle'}"><span class="rm-dot ${dot}"></span>
    <div class="rm-live-text"><div class="rm-live-title">${title}${cur ? ` <span class="rm-gpu">· ${pct}%</span>` : ''}</div>
      <div class="rm-live-msg">${msg}</div>${cur ? `<div class="rm-bar"><i style="width:${pct}%"></i></div>` : ''}</div>
    <div class="rm-live-actions"><span class="rm-gpu">${esc(g)}</span>
      <button data-act="${s.paused ? 'resume' : 'pause'}" title="Pause or resume the queue">${s.paused ? '▶ Resume' : '⏸ Pause'}</button>
      <button data-act="cancel" ${cur ? '' : 'disabled'} title="Stop after the current step">✕ Cancel</button>
      <button data-act="force" class="stop" title="Kill the GPU worker now and free all VRAM">⏹ Force stop</button></div></div>`;
};
root.addEventListener('click', async (e) => {
  const b = e.target.closest('button[data-act]'); if (!b) return;
  const act = b.dataset.act;
  if (act === 'force' && !confirm('Force stop kills the GPU worker now (frees all VRAM). The running job is cancelled. Continue?')) return;
  try { await server.rm_control({ action: act }); } catch (err) {}
  tick(true);
});
// Results changed: pull them now and once more shortly after (the refresh skips what it already showed), so a
// trigger lost while the tab was hidden or busy cannot leave a finished result off the page.
const pull = () => { trigger('click'); clearTimeout(confirmTimer); confirmTimer = setTimeout(() => trigger('click'), 1500); };
const tick = async () => {
  if (busy) return;
  busy = true;
  const hidden = document.visibilityState !== 'visible';
  try {
    const s = await server.rm_snapshot(0);
    window.__rmSnap = s;
    window.dispatchEvent(new CustomEvent('rm:snap', { detail: s }));
    render(s);
    const chip = document.getElementById('rm-gpu-chip');
    if (chip && s.gpu_chip) chip.textContent = '🖥 ' + s.gpu_chip;
    if (lastItems === null) lastItems = s.items_version;
    else if (s.items_version !== lastItems) { lastItems = s.items_version; pull(); }
    clearTimeout(timer); timer = setTimeout(tick, hidden ? 5000 : (s.current ? 600 : 2000));
  } catch (e) { clearTimeout(timer); timer = setTimeout(tick, 2500); }
  finally { busy = false; }
};
document.addEventListener('visibilitychange', () => tick());
window.__rmTick = tick;
setTimeout(tick, 300);
"""


def live_strip(snapshot_fn: Callable, control_fn: Callable) -> gr.HTML:
    if snapshot_fn.__name__ != "rm_snapshot" or control_fn.__name__ != "rm_control":
        raise ValueError("live_strip expects functions named rm_snapshot and rm_control")
    return gr.HTML('<div class="rm-live-root"><div class="rm-live idle"><span class="rm-dot"></span>'
                   '<div class="rm-live-text"><div class="rm-live-title">Starting…</div></div></div></div>',
                   elem_id="rm-live", server_functions=[snapshot_fn, control_fn], js_on_load=LIVE_JS,
                   apply_default_css=False, padding=False)


QUEUE_JS = r"""
const root = element.querySelector('.rm-queue-root') || element;
const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmtT = (t) => t ? new Date(t * 1000).toLocaleTimeString() : '';
const dur = (a, b) => { if (!a) return ''; const s = Math.round((b || Date.now() / 1000) - a); return s < 60 ? s + 's' : Math.floor(s/60) + 'm ' + (s%60) + 's'; };
let lastV = -1;
const render = (s) => {
  if (!s || s.version === lastV || element.offsetParent === null) return; lastV = s.version;
  const rows = s.rows || [];
  if (!rows.length) { root.innerHTML = '<div class="rm-empty">The queue is empty. Use “Add to Queue” on any tab to line up work; jobs run one after another on the GPU.</div>'; return; }
  let h = '<table class="rm-table"><thead><tr><th>Job</th><th>Status</th><th>Progress</th><th>Started</th><th>Time</th><th></th></tr></thead><tbody>';
  rows.forEach((r, i) => {
    const pct = Math.round(100 * (r.frac || 0));
    const acts = [];
    if (r.status === 'running') acts.push(`<button class="rm-mini" data-a="cancel" data-id="${r.id}">Cancel</button>`);
    if (r.status === 'queued') acts.push(`<button class="rm-mini" data-a="up" data-id="${r.id}">▲</button><button class="rm-mini" data-a="down" data-id="${r.id}">▼</button><button class="rm-mini" data-a="cancel" data-id="${r.id}">Cancel</button>`);
    if (['done','cancelled','error','interrupted'].includes(r.status)) acts.push(`<button class="rm-mini" data-a="retry" data-id="${r.id}">↻ Run again</button>`);
    if (r.status !== 'running') acts.push(`<button class="rm-mini" data-a="remove" data-id="${r.id}">🗑</button>`);
    h += `<tr class="${r.status}"><td><b>${esc(r.title)}</b><div class="rm-info">${esc(r.kind)} · ${esc(r.model || '')}</div></td>
      <td><span class="rm-pill ${r.status}">${esc(r.status)}</span>${r.error ? `<div class="rm-info" style="color:#dc2626;max-width:340px;white-space:normal">${esc(r.error)}</div>` : ''}</td>
      <td><div class="rm-info">${esc(r.msg || '')}</div>${r.status === 'running' || r.status === 'done' ? `<div class="rm-rowbar"><i style="width:${pct}%"></i></div>` : ''}</td>
      <td class="rm-info">${fmtT(r.started)}</td><td class="rm-info">${dur(r.started, r.finished)}</td><td>${acts.join('')}</td></tr>`;
  });
  root.innerHTML = h + '</tbody></table>';
};
root.addEventListener('click', async (e) => {
  const b = e.target.closest('button[data-a]'); if (!b) return;
  try { await server.rm_queue_action({ action: b.dataset.a, id: b.dataset.id }); } catch (err) {}
  if (window.__rmTick) window.__rmTick(true);
});
window.addEventListener('rm:snap', (e) => render(e.detail));
new IntersectionObserver((ents) => { if (ents.some((x) => x.isIntersecting)) { lastV = -1; render(window.__rmSnap); } }).observe(element);
"""


def queue_table(action_fn: Callable) -> gr.HTML:
    return gr.HTML('<div class="rm-queue-root"><div class="rm-empty">Loading queue…</div></div>', elem_id="rm-queue",
                   server_functions=[action_fn], js_on_load=QUEUE_JS, apply_default_css=False, padding=False)


MODELS_JS = r"""
const root = element.querySelector('.rm-models-root') || element;
const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const gb = (b) => b ? (b / 1e9 >= 1 ? (b / 1e9).toFixed(2) + ' GB' : Math.round(b / 1e6) + ' MB') : '-';
let lastLoad = 0;
const load = async () => {
  if (element.offsetParent === null) return;
  lastLoad = Date.now();
  let d; try { d = await server.rm_models(0); } catch (e) { return; }
  const meta = d.length && d[d.length - 1].custom_dir !== undefined ? d.pop() : null;
  if (meta) d.custom_dir = meta.custom_dir;
  let h = '<table class="rm-table"><thead><tr><th>Model</th><th>Group</th><th>INT8 ConvRot</th><th>FP16 / BF16</th><th></th></tr></thead><tbody>';
  d.forEach((m) => {
    if (m.custom) {
      h += `<tr><td><b>${esc(m.label)}</b><div class="rm-info">${esc(m.path)}</div></td><td class="rm-info">${esc(m.group)}</td>
        <td colspan="2"><span class="rm-pill done">✔ ${gb(m.size)}</span> <span class="rm-info">your file · INT8 made on load</span></td><td><span class="rm-info">Ready</span></td></tr>`;
      return;
    }
    const cell = (v) => v.ready ? `<span class="rm-pill done">✔ ${gb(v.size)}</span>` : `<span class="rm-pill queued">${gb(v.size)}</span>`;
    const need = (m.int8 && !m.int8.ready) || (m.full && !m.full.ready);
    h += `<tr><td><b>${esc(m.label)}</b><div class="rm-info">${esc(m.best_for)}</div></td><td class="rm-info">${esc(m.group)}</td>
      <td>${m.int8 ? cell(m.int8) : '<span class="rm-info">no INT8 file</span>'}</td><td>${m.full ? cell(m.full) : '-'}</td>
      <td>${m.int8 && !m.int8.ready ? `<button class="rm-mini go" data-id="${m.id}" data-p="int8">⬇ INT8</button>` : ''}${m.full && !m.full.ready ? `<button class="rm-mini" data-id="${m.id}" data-p="${m.full_key}">⬇ ${m.full_key.toUpperCase()}</button>` : ''}${!need ? '<span class="rm-info">Ready</span>' : ''}</td></tr>`;
  });
  if (d.custom_dir) h += `<tr><td colspan="5" class="rm-info">🧩 Your own BiRefNet checkpoints (.safetensors, .pth): put them in <b>${esc(d.custom_dir)}</b> and click <b>Rescan custom models</b>; they appear in every model list as "Custom: name".</td></tr>`;
  root.innerHTML = h + '</tbody></table>';
};
root.addEventListener('click', async (e) => {
  const b = e.target.closest('button[data-id]'); if (!b) return;
  b.disabled = true; b.textContent = 'Queued…';
  try { await server.rm_model_download({ id: b.dataset.id, precision: b.dataset.p }); } catch (err) {}
  if (window.__rmTick) window.__rmTick(true);
});
window.addEventListener('rm:snap', (e) => { const s = e.detail; if (Date.now() - lastLoad > (s && s.current ? 4000 : 15000)) load(); });
new IntersectionObserver((ents) => { if (ents.some((x) => x.isIntersecting)) load(); }).observe(element);
"""


def models_table(models_fn: Callable, download_fn: Callable) -> gr.HTML:
    return gr.HTML('<div class="rm-models-root"><div class="rm-empty">Loading models…</div></div>', elem_id="rm-models",
                   server_functions=[models_fn, download_fn], js_on_load=MODELS_JS, apply_default_css=False, padding=False)


def video_engine_card_html(engine: str, model_id: str = "", subject: str = "all") -> str:
    """Card under the video engine choice: what it does, what it needs, download status."""
    from ..downloader import is_file_ready

    e = catalog.VIDEO_ENGINES.get(engine) or catalog.VIDEO_ENGINES["vrmbg3"]
    badges = "".join(f'<span class="rm-badge">{html.escape(b)}</span>' for b in e.badges)
    try:
        files = catalog.video_files(e.id, "int8", model_id=model_id, subject=subject)
        missing = [f for f in files if not is_file_ready(f)]
        size = sum(f.size for f in missing)
        status = ('<span class="rm-badge teal">Downloaded</span>' if not missing else
                  f'<span class="rm-badge gray">Downloads {size / 1e9:.2f} GB on first use</span>')
    except Exception:
        status = ""
    blurb = e.blurb
    if e.id == "frame" and model_id:
        m = catalog.resolve(model_id)
        blurb = f"{e.blurb} Now: <b>{html.escape(m.label)}</b> (change it on the 🖼 Pictures tab)."
    else:
        blurb = html.escape(blurb)
    needs = f'<span>Subject: <b>{html.escape(e.subject_note)}</b></span>' if e.subject_note else ""
    return f"""<div class="rm-model"><div class="rm-model-ico">{e.icon}</div><div>
<div class="rm-model-name">{html.escape(e.label)} {badges} {status}</div>
<div class="rm-model-blurb">{blurb}</div>
<div class="rm-model-facts"><span>Best for: <b>{html.escape(e.best_for)}</b></span>{needs}
<span>Min VRAM: <b>{e.min_vram_gb:g} GB</b></span></div></div></div>"""


def model_card_html(model_id: str, precision_label: str = "") -> str:
    from ..downloader import is_file_ready

    m = catalog.resolve(model_id)
    badges = "".join(f'<span class="rm-badge">{html.escape(b)}</span>' for b in m.badges)
    if m.matting:
        badges += '<span class="rm-badge teal">Soft alpha</span>'
    from .. import presets

    last = presets.load_last_used()
    te = vram.rmbg3_text_encoder(last.rmbg3_te_precision, last.vram_preset) if m.family == "rmbg3" else "int8"
    files = catalog.files_for(m.id, "int8", te)
    missing = [f for f in files if not is_file_ready(f)]
    ready = not missing
    size = sum(f.size for f in missing)  # only what still has to come down
    status = ('<span class="rm-badge teal">Downloaded</span>' if ready else
              f'<span class="rm-badge gray">Downloads {size / 1e9:.2f} GB on first use</span>')
    if catalog.is_custom(m.id):
        status = '<span class="rm-badge teal">Your file</span>'
    if m.family == "rmbg3":
        res = "~1 MP, any aspect ratio"
        ico = "✨"
    elif m.default_size:
        res = f"{m.default_size[0]}×{m.default_size[1]}"
        ico = "🧩" if catalog.is_custom(m.id) else ("🧠" if m.backbone in ("swin_v1_l", "dino_v3_l") else "⚡")
    else:
        res = "each image's own size"
        ico = "📐"
    return f"""<div class="rm-model"><div class="rm-model-ico">{ico}</div><div>
<div class="rm-model-name">{html.escape(m.label)} {badges} {status}</div>
<div class="rm-model-blurb">{html.escape(m.blurb)}</div>
<div class="rm-model-facts"><span>Best for: <b>{html.escape(m.best_for)}</b></span><span>Working size: <b>{res}</b></span>
<span>Min VRAM: <b>{m.min_vram_gb:g} GB</b></span></div></div></div>"""
