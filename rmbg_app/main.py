"""Launcher: python -m rmbg_app.main [--share] [--server IP] [--port N] [--allowed_paths a,b] [--offline] [--no-browser]"""
from __future__ import annotations

import argparse
import os
import sys
import warnings


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SECourses Cutout Studio (AI background remover for pictures and video)")
    p.add_argument("--share", action="store_true", help="Create a public Gradio link")
    p.add_argument("--server", "--listen", dest="server", default=None, help="Server address, e.g. 0.0.0.0")
    p.add_argument("--port", type=int, default=None, help="Port (default: first free from 7860)")
    p.add_argument("--allowed_paths", default="", help="Comma-separated extra folders the UI may serve files from")
    p.add_argument("--offline", action="store_true", help="Never connect to the internet (models must be downloaded)")
    p.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    warnings.filterwarnings("ignore")
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from .config import MODELS_DIR, OUTPUTS_DIR, PRESETS_DIR, TEMP_DIR

    os.environ.setdefault("GRADIO_TEMP_DIR", os.path.realpath(os.path.join(TEMP_DIR, "gradio")))
    os.makedirs(os.environ["GRADIO_TEMP_DIR"], exist_ok=True)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from . import presets

        s = presets.load_last_used()
        s.offline_mode = True
        presets.save_last_used(s)
    env = {"HF_HUB_OFFLINE": "1"} if args.offline else {}
    env["HF_HOME"] = os.path.join(MODELS_DIR, "hf_cache")
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import gradio as gr

    from .queue_manager import QueueManager
    from .ui.app import build_ui
    from .ui.theme import CSS, HEAD, build_theme

    qm = QueueManager(env=env)
    demo = build_ui(qm)
    allowed = [OUTPUTS_DIR, TEMP_DIR, PRESETS_DIR] + [p for p in args.allowed_paths.split(",") if p.strip()]
    try:
        last = __import__("rmbg_app.presets", fromlist=["load_last_used"]).load_last_used()
        for p in (last.output_dir, last.batch_output, last.batch_input):
            if p and os.path.isdir(p):
                allowed.append(p)
    except Exception:
        pass
    # Results are served straight from their folders: Gradio otherwise hashes and copies every output file (multi-GB
    # ProRes / WebM included) into its cache before showing it. Same folders as allowed_paths, so nothing new is exposed.
    gr.set_static_paths([p for p in allowed if os.path.isdir(p)])
    print("SECourses Cutout Studio starting… (the GPU worker starts with the first job)", flush=True)
    demo.queue(default_concurrency_limit=4, max_size=256)
    demo.launch(server_name=args.server, server_port=args.port, share=args.share,
                inbrowser=not args.no_browser, allowed_paths=allowed, theme=build_theme(), css=CSS, head=HEAD,
                run_history=False, footer_links=[], show_error=True, favicon_path=None, enable_monitoring=False)


if __name__ == "__main__":
    main()
