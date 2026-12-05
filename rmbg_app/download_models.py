"""Standalone model downloader menu (Windows_Download_Models.bat / Linux): SHA-verified, resumable.

Usage: python -m rmbg_app.download_models [--all] [--offline] [--connections 8]
"""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download SECourses RMBG Pro models (resume + SHA-256 check)")
    ap.add_argument("--all", action="store_true", help="download every group without asking")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--connections", type=int, default=8)
    a = ap.parse_args(argv)
    from . import catalog
    from .downloader import ensure_files, menu

    groups = catalog.download_groups()
    if a.all:
        seen, specs = set(), []
        for g in groups.values():
            for s in g:
                if s.dest not in seen:
                    seen.add(s.dest)
                    specs.append(s)
        ensure_files(specs, connections=a.connections, offline=a.offline,
                     progress=lambda d: print(f"\r{d.get('phase', '')} {d.get('file', '')} "
                                              f"{(d.get('done_bytes') or 0) / 1e9:.2f}/{(d.get('total_bytes') or 0) / 1e9:.2f} GB "
                                              f"{(d.get('speed_bps') or 0) / 1e6:.0f} MB/s   ", end="", flush=True))
        print("\nAll files ready.")
        return 0
    return menu(groups, connections=a.connections, offline=a.offline) or 0


if __name__ == "__main__":
    sys.exit(main())
