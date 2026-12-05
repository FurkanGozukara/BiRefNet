"""Gradio page-speed helpers (from measured Gradio 6.x lessons): fewer progress targets, states first, no API docs."""
from __future__ import annotations

import gradio as gr

_PROGRESS_MEDIA = (gr.Video, gr.Image, gr.ImageSlider, gr.Gallery, gr.File)


def front_state_components(demo: gr.Blocks) -> int:
    """Move every gr.State to the front of the layout (browser lookups walk the tree depth-first)."""
    from gradio.blocks import BlockContext

    moved = []

    def walk(ctx):
        kept = []
        for child in ctx.children:
            if isinstance(child, gr.State) and getattr(child, "rendered_in", None) is None:
                moved.append(child)
                continue
            kept.append(child)
            if isinstance(child, BlockContext):
                walk(child)
        ctx.children[:] = kept

    walk(demo)
    for c in moved:
        c.parent = demo
    demo.children[:0] = moved
    return len(moved)


def trim_progress_tracking(demo: gr.Blocks) -> int:
    """Only button clicks show a progress overlay, on their first visible media output; everything else none.
    Every UI event becomes an undocumented endpoint (still callable, no API docs embedded in the page)."""
    changed = 0
    for fn in demo.fns.values():
        if getattr(fn, "api_visibility", None) == "public":
            fn.api_visibility = "undocumented"
        if fn.show_progress_on is not None or fn.fn is None:
            continue
        clicked = any(ev == "click" for _b, ev in fn.targets)
        media = [b for b in fn.outputs if isinstance(b, _PROGRESS_MEDIA)]
        if fn.show_progress == "hidden" or not clicked:
            fn.show_progress_on = []
        elif media:
            fn.show_progress_on = media[:1]
        elif len(fn.outputs) > 3:
            fn.show_progress_on = []
        else:
            continue
        changed += 1
    return changed
