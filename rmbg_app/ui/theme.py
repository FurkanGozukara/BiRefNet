"""Theme, CSS and head scripts (light + dark, switchable without reload)."""
from __future__ import annotations

import gradio as gr

FONT = ["Segoe UI Variable", "Segoe UI", "Inter", "system-ui", "-apple-system", "Roboto", "sans-serif"]
MONO = ["Cascadia Code", "Consolas", "ui-monospace", "monospace"]


def build_theme() -> gr.themes.Base:
    t = gr.themes.Base(primary_hue=gr.themes.colors.violet, secondary_hue=gr.themes.colors.pink,
                       neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_lg,
                       font=FONT, font_mono=MONO, text_size=gr.themes.sizes.text_md)
    return t.set(
        body_background_fill="#f4f5fa", body_background_fill_dark="#0a0d16",
        background_fill_primary="#ffffff", background_fill_primary_dark="#111624",
        background_fill_secondary="#f7f8fc", background_fill_secondary_dark="#0d1220",
        block_background_fill="#ffffff", block_background_fill_dark="#111624",
        block_border_color="#e3e6f0", block_border_color_dark="#1d2638",
        border_color_primary="#e3e6f0", border_color_primary_dark="#1d2638",
        block_label_text_color="#475569", block_label_text_color_dark="#94a3b8",
        block_title_text_weight="650", block_label_text_weight="600",
        input_background_fill="#f8f9fd", input_background_fill_dark="#0b1120",
        input_border_color="#dfe3ee", input_border_color_dark="#243047",
        button_primary_background_fill="linear-gradient(135deg, #7c3aed 0%, #c026d3 55%, #db2777 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #7c3aed 0%, #c026d3 55%, #db2777 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #6d28d9 0%, #a21caf 55%, #be185d 100%)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #8b5cf6 0%, #d946ef 55%, #ec4899 100%)",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#ffffff", button_secondary_background_fill_dark="#151c2e",
        button_secondary_background_fill_hover="#f3f0ff", button_secondary_background_fill_hover_dark="#1c2540",
        button_secondary_border_color="#ddd6fe", button_secondary_border_color_dark="#2e3a58",
        button_cancel_background_fill="linear-gradient(135deg, #ef4444, #dc2626)",
        button_cancel_background_fill_dark="linear-gradient(135deg, #ef4444, #b91c1c)",
        button_cancel_text_color="#ffffff", button_cancel_text_color_dark="#ffffff",
        slider_color="#8b5cf6", slider_color_dark="#a78bfa",
        checkbox_background_color_selected="#7c3aed", checkbox_background_color_selected_dark="#8b5cf6",
        shadow_drop="0 1px 2px rgba(15,23,42,.05), 0 8px 24px -16px rgba(76,29,149,.25)",
        shadow_drop_lg="0 2px 4px rgba(15,23,42,.06), 0 18px 40px -20px rgba(76,29,149,.35)",
    )


CSS = r"""
:root, .gradio-container {
  --rm-accent: #7c3aed; --rm-accent-2: #db2777; --rm-teal: #0d9488; --rm-ok: #10b981; --rm-warn: #f59e0b;
  --rm-bad: #ef4444; --rm-muted: #64748b; --rm-card: #ffffff; --rm-card-2: #f7f8fc; --rm-border: #e3e6f0;
  --rm-text: #0f172a; --rm-soft: rgba(124,58,237,.08); --rm-soft-2: rgba(124,58,237,.15);
  --rm-check-a: #e9ecf3; --rm-check-b: #ffffff;
}
.dark, .dark .gradio-container {
  --rm-card: #111624; --rm-card-2: #0d1220; --rm-border: #1d2638; --rm-text: #e6e9f2; --rm-muted: #94a3b8;
  --rm-soft: rgba(139,92,246,.12); --rm-soft-2: rgba(139,92,246,.22); --rm-check-a: #1a2133; --rm-check-b: #232c42;
}
.gradio-container { width: 100% !important; max-width: 1680px !important; margin: 0 auto !important; overflow: clip !important; }
footer { display: none !important; }

/* ---------------- hero */
#rm-hero { padding: 0 !important; }
.rm-hero { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  padding: 16px 20px; border-radius: 18px; border: 1px solid var(--rm-border);
  background: radial-gradient(1200px 140px at 0% 0%, rgba(124,58,237,.16), transparent 60%),
              radial-gradient(900px 140px at 100% 0%, rgba(219,39,119,.12), transparent 60%), var(--rm-card); }
.rm-hero-main { display: flex; align-items: center; gap: 14px; }
.rm-logo { width: 46px; height: 46px; border-radius: 14px; display: grid; place-items: center; font-size: 24px;
  color: #fff; background: linear-gradient(135deg, #7c3aed, #db2777); box-shadow: 0 10px 24px -10px #7c3aed; }
.rm-title { font-size: 1.45rem; font-weight: 800; letter-spacing: .2px; color: var(--rm-text); line-height: 1.15; }
.rm-title .rm-ver { margin-left: 8px; font-size: .78rem; font-weight: 800; padding: 2px 8px; border-radius: 999px;
  color: #fff; background: linear-gradient(135deg, #7c3aed, #db2777); vertical-align: middle; }
.rm-sub { margin-top: 3px; color: var(--rm-muted); font-size: .92rem; }
.rm-hero-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.rm-chip { display: inline-flex; align-items: center; gap: 6px; padding: 6px 11px; border-radius: 999px;
  font-size: .84rem; font-weight: 650; color: var(--rm-text); background: var(--rm-soft);
  border: 1px solid var(--rm-soft-2); white-space: nowrap; }
.rm-btn-ghost { cursor: pointer; padding: 7px 12px; border-radius: 10px; font-weight: 650; font-size: .86rem;
  border: 1px solid var(--rm-border); background: var(--rm-card-2); color: var(--rm-text); text-decoration: none; }
.rm-btn-ghost:hover { border-color: var(--rm-accent); }

/* ---------------- live status strip */
#rm-live { padding: 0 !important; position: sticky; top: 6px; z-index: 50; }
.rm-live { display: grid; grid-template-columns: auto 1fr auto; gap: 14px; align-items: center; padding: 10px 14px;
  border-radius: 14px; border: 1px solid var(--rm-border); background: var(--rm-card);
  box-shadow: 0 10px 30px -22px rgba(76,29,149,.6); }
.rm-live.idle { box-shadow: 0 6px 18px -16px rgba(76,29,149,.5); }
.rm-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--rm-muted); box-shadow: 0 0 0 4px var(--rm-soft); }
.rm-dot.busy { background: var(--rm-accent); animation: rm-pulse 1.1s ease-in-out infinite; }
.rm-dot.ready { background: var(--rm-ok); }
.rm-dot.error { background: var(--rm-bad); }
@keyframes rm-pulse { 0%,100% { transform: scale(1); } 50% { transform: scale(1.35); } }
.rm-live-text { min-width: 0; }
.rm-live-title { font-weight: 700; color: var(--rm-text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.rm-live-msg { font-size: .86rem; color: var(--rm-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.rm-bar { height: 6px; border-radius: 99px; background: var(--rm-soft); overflow: hidden; margin-top: 6px; }
.rm-bar > i { display: block; height: 100%; width: 0; border-radius: 99px;
  background: linear-gradient(90deg, #7c3aed, #db2777); transition: width .35s ease; }
.rm-live-actions { display: flex; gap: 6px; align-items: center; }
.rm-live-actions button { cursor: pointer; border-radius: 10px; padding: 7px 12px; font-weight: 700; font-size: .84rem;
  border: 1px solid var(--rm-border); background: var(--rm-card-2); color: var(--rm-text); }
.rm-live-actions button.stop { border: none; color: #fff; background: linear-gradient(135deg, #ef4444, #dc2626); }
.rm-live-actions button:disabled { opacity: .45; cursor: default; }
.rm-gpu { font-size: .8rem; color: var(--rm-muted); white-space: nowrap; }

/* ---------------- tabs */
.rm-tabs > .tab-wrapper, .rm-tabs .tab-container { background: none !important; }
.rm-tabs button[role="tab"] { font-weight: 700 !important; font-size: .98rem !important; padding: 10px 16px !important;
  border-radius: 12px 12px 0 0 !important; }
.rm-tabs button[role="tab"][aria-selected="true"] { color: var(--rm-accent) !important; }

/* ---------------- cards */
.rm-card { border-radius: 16px !important; border: 1px solid var(--rm-border) !important; background: var(--rm-card) !important;
  padding: 14px !important; box-shadow: var(--shadow-drop); }
.rm-card .rm-card { border: 0 !important; padding: 0 !important; box-shadow: none !important; background: none !important; }
.rm-step { display: flex; align-items: center; gap: 10px; font-weight: 750; font-size: 1.02rem; color: var(--rm-text); margin: 2px 0 8px; }
.rm-step b { display: inline-grid; place-items: center; width: 26px; height: 26px; border-radius: 50%; color: #fff;
  font-size: .85rem; background: linear-gradient(135deg, #7c3aed, #db2777); }
.rm-step span { margin-left: auto; font-size: .82rem; font-weight: 600; color: var(--rm-muted); }

/* model info card */
.rm-model { display: flex; gap: 12px; align-items: flex-start; padding: 12px 14px; border-radius: 14px;
  border: 1px solid var(--rm-soft-2); background: linear-gradient(120deg, var(--rm-soft), transparent 65%), var(--rm-card); }
.rm-model-ico { flex: 0 0 auto; width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center;
  font-size: 22px; background: var(--rm-soft-2); }
.rm-model-name { font-weight: 800; font-size: 1.05rem; color: var(--rm-text); display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.rm-badge { font-size: .72rem; font-weight: 800; padding: 2px 8px; border-radius: 999px; color: #fff;
  background: linear-gradient(135deg, #7c3aed, #db2777); }
.rm-badge.teal { background: linear-gradient(135deg, #0d9488, #059669); }
.rm-badge.gray { background: #64748b; }
.rm-model-blurb { margin: 4px 0 6px; font-size: .9rem; color: var(--rm-muted); }
.rm-model-facts { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: .82rem; color: var(--rm-muted); }
.rm-model-facts b { color: var(--rm-text); font-weight: 700; }

/* big action buttons */
.rm-go button, button.rm-go { min-height: 54px !important; font-size: 1.12rem !important; font-weight: 800 !important;
  letter-spacing: .2px; border-radius: 14px !important; box-shadow: 0 14px 30px -16px #a21caf !important;
  transition: transform .12s ease, box-shadow .12s ease, filter .12s ease !important; }
button.rm-go:hover { transform: translateY(-1px); filter: saturate(1.08); }
button.rm-go:active { transform: scale(.985); }
button.rm-sec { min-height: 54px !important; font-weight: 750 !important; border-radius: 14px !important; }
button.rm-small { font-weight: 650 !important; border-radius: 10px !important; }

/* checkerboard behind cutouts */
.rm-checker img, .rm-checker canvas, .rm-gallery-checker .thumbnail-item img, .rm-gallery-checker .preview img {
  background-color: var(--rm-check-b) !important;
  background-image: linear-gradient(45deg, var(--rm-check-a) 25%, transparent 25%),
    linear-gradient(-45deg, var(--rm-check-a) 25%, transparent 25%),
    linear-gradient(45deg, transparent 75%, var(--rm-check-a) 75%),
    linear-gradient(-45deg, transparent 75%, var(--rm-check-a) 75%) !important;
  background-size: 22px 22px !important; background-position: 0 0, 0 11px, 11px -11px, -11px 0 !important; }

/* softer frames around the image areas (Gradio draws a 2.5px dark border in light mode) */
/* Gradio 6.33: a Group resets its children to `border: medium none currentcolor`, and Image / Gallery / File blocks
   set an inline border-style, which turns that reset into a thick text-coloured frame. Give those frames our colour. */
.gr-group .block[style*="border-style"] { border-width: 1.5px !important; border-color: var(--rm-border) !important; border-radius: 14px !important; }
.dark .gr-group .block[style*="border-style"] { border-color: #2a3550 !important; }
.block.rm-checker { border-style: dashed !important; }

/* background swatches */
.rm-swatches .wrap { display: flex !important; flex-wrap: wrap; gap: 6px !important; }
.rm-swatches label { margin: 0 !important; padding: 6px 12px !important; border-radius: 999px !important;
  border: 1.5px solid var(--rm-border) !important; font-weight: 650 !important; cursor: pointer; }
.rm-swatches label:has(input:checked) { border-color: var(--rm-accent) !important; background: var(--rm-soft-2) !important;
  color: var(--body-text-color) !important; }
.rm-swatches input[type=radio] { display: none; }
.rm-seg .wrap { display: grid !important; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: 6px !important; }
.rm-seg label { margin: 0 !important; justify-content: center; border-radius: 10px !important; font-weight: 700 !important;
  border: 1.5px solid var(--rm-border) !important; padding: 8px !important; cursor: pointer; }
.rm-seg label:has(input:checked) { border-color: var(--rm-accent) !important; background: var(--rm-soft-2) !important;
  color: var(--body-text-color) !important; }
.rm-seg input[type=radio] { display: none; }
/* stacked option cards (video engine) */
.rm-stack .wrap { display: grid !important; grid-template-columns: 1fr 1fr; gap: 6px !important; }
.rm-stack label { margin: 0 !important; border-radius: 10px !important; font-weight: 650 !important; padding: 9px 12px !important;
  border: 1.5px solid var(--rm-border) !important; cursor: pointer; line-height: 1.25; }
.rm-stack label:has(input:checked) { border-color: var(--rm-accent) !important; background: var(--rm-soft-2) !important;
  color: var(--body-text-color) !important; }
.rm-stack input[type=radio] { display: none; }
@media (max-width: 720px) { .rm-stack .wrap { grid-template-columns: 1fr; } }
/* subject picker: a click places a point */
.rm-pick img { cursor: crosshair !important; }

.rm-info { font-size: .88rem; color: var(--rm-muted); }
.rm-info b { color: var(--rm-text); }
.rm-result-meta { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: .86rem; color: var(--rm-muted); padding: 2px 4px; }
.rm-result-meta b { color: var(--rm-text); }

/* queue + models tables */
.rm-table { width: 100%; border-collapse: separate; border-spacing: 0 6px; font-size: .9rem; }
.rm-table th { text-align: left; font-size: .76rem; text-transform: uppercase; letter-spacing: .06em; color: var(--rm-muted);
  padding: 4px 10px; font-weight: 700; }
.rm-table td { padding: 9px 10px; background: var(--rm-card-2); border-top: 1px solid var(--rm-border);
  border-bottom: 1px solid var(--rm-border); color: var(--rm-text); vertical-align: middle; }
.rm-table td:first-child { border-left: 1px solid var(--rm-border); border-radius: 12px 0 0 12px; }
.rm-table td:last-child { border-right: 1px solid var(--rm-border); border-radius: 0 12px 12px 0; white-space: nowrap; }
.rm-table tr.running td { background: var(--rm-soft); border-color: var(--rm-soft-2); }
.rm-pill { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: .75rem; font-weight: 800; }
.rm-pill.queued { background: rgba(100,116,139,.18); color: var(--rm-muted); }
.rm-pill.running { background: rgba(124,58,237,.18); color: #7c3aed; }
.rm-pill.done { background: rgba(16,185,129,.16); color: #059669; }
.rm-pill.error { background: rgba(239,68,68,.16); color: #dc2626; }
.rm-pill.cancelled, .rm-pill.interrupted { background: rgba(245,158,11,.18); color: #b45309; }
.dark .rm-pill.running { color: #c4b5fd; } .dark .rm-pill.done { color: #6ee7b7; } .dark .rm-pill.error { color: #fca5a5; }
.dark .rm-pill.cancelled { color: #fcd34d; }
.rm-mini { cursor: pointer; border: 1px solid var(--rm-border); background: var(--rm-card); color: var(--rm-text);
  border-radius: 8px; padding: 4px 8px; font-size: .8rem; font-weight: 700; margin-left: 4px; }
.rm-mini:hover { border-color: var(--rm-accent); }
.rm-mini.go { border: none; color: #fff; background: linear-gradient(135deg, #7c3aed, #db2777); }
.rm-rowbar { height: 5px; border-radius: 99px; background: var(--rm-soft); overflow: hidden; margin-top: 5px; min-width: 120px; }
.rm-rowbar > i { display: block; height: 100%; background: linear-gradient(90deg, #7c3aed, #db2777); }
.rm-empty { padding: 26px; text-align: center; color: var(--rm-muted); border: 1.5px dashed var(--rm-border); border-radius: 14px; }

/* path fields with a native folder picker */
.rm-path-row { gap: 6px !important; align-items: flex-end !important; flex-wrap: nowrap !important; }
.rm-path-row > .form, .rm-path-row > .block { flex: 1 1 auto !important; min-width: 0 !important; }
button.rm-pick { flex: 0 0 auto !important; min-width: 46px !important; width: 46px !important; height: 42px !important;
  margin-bottom: 11px !important; padding: 0 !important; font-size: 1.2rem !important; border-radius: 10px !important;
  border: none !important; color: #fff !important; background: linear-gradient(135deg, #1e40af, #2563eb 60%, #60a5fa) !important;
  box-shadow: 0 6px 14px -6px rgba(37, 99, 235, .55) !important; }
button.rm-pick:hover { filter: brightness(1.08); }

/* Gradio form rows: keep field widths readable */
.row > .form > .block { min-width: 140px; }
.rm-hide { display: none !important; }
.gr-group.rm-card .gr-group.rm-card { border: 0 !important; }

/* Phones and narrow windows */
@media (max-width: 640px) {
  .main.fillable { padding-left: 8px !important; padding-right: 8px !important; }
  #rm-hero .html-container, #rm-live .html-container { padding-left: 0 !important; padding-right: 0 !important; }
  .rm-hero { padding: 12px 14px; gap: 10px; }
  .rm-title { font-size: 1.2rem; }
  .rm-chip { white-space: normal; }
  .rm-live { grid-template-columns: auto 1fr; gap: 10px; }
  .rm-live-actions { grid-column: 1 / -1; flex-wrap: wrap; }
  .rm-gpu { width: 100%; }
}
"""

HEAD = r"""
<script>
(function () {
  try {
    Object.keys(localStorage).forEach(function (k) { if (k.indexOf("gradio:run-history:") === 0) localStorage.removeItem(k); });
    var mode = localStorage.getItem("rmbg_theme");
    var url = new URL(window.location.href);
    var q = url.searchParams.get("__theme");
    if (mode && q !== mode) { url.searchParams.set("__theme", mode); window.history.replaceState(null, "", url.toString()); }
    var apply = function () { if (mode && document.body) document.body.classList.toggle("dark", mode === "dark"); };
    if (document.body) apply(); else document.addEventListener("DOMContentLoaded", apply, { once: true });
  } catch (e) {}
  // Free Chrome media players of removed <video>/<audio> elements (long sessions hit the per-page limit).
  var removed = new Set(), timer = null;
  var flush = function () { timer = null; removed.forEach(function (el) { if (!el.isConnected) { try { el.pause(); } catch (e) {}
    el.removeAttribute("src"); el.querySelectorAll("source").forEach(function (s) { s.remove(); }); try { el.load(); } catch (e) {} } });
    removed.clear(); };
  var collect = function (n) { if (n.nodeType !== 1) return; if (n.matches("video, audio")) removed.add(n);
    n.querySelectorAll("video, audio").forEach(function (e) { removed.add(e); }); };
  var start = function () { new MutationObserver(function (rs) { rs.forEach(function (r) { r.removedNodes.forEach(collect); });
    if (removed.size && !timer) timer = setTimeout(flush, 1000); }).observe(document.body, { childList: true, subtree: true }); };
  if (document.body) start(); else document.addEventListener("DOMContentLoaded", start, { once: true });
})();
</script>
"""
