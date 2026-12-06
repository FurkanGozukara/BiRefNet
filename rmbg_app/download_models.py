"""Standalone model downloader menu (Windows_Download_Models.bat / Linux): SHA-verified, resumable.

Usage: python -m rmbg_app.download_models [--all] [--offline] [--connections 8]
"""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download SECourses Cutout Studio models (resume + SHA-256 check)")
    ap.add_argument("--all", action="store_true", help="download every group without asking")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--connections", type=int, default=8)
    a = ap.parse_args(argv)
    from . import catalog
    from .downloader import ConsoleProgress, DownloadCancelled, DownloadError, ensure_files, menu

    groups = catalog.download_groups()
    try:
        if a.all:
            seen, specs = set(), []
            for g in groups.values():
                for s in g:
                    if s.dest not in seen:
                        seen.add(s.dest)
                        specs.append(s)
            ensure_files(specs, connections=a.connections, offline=a.offline, progress=ConsoleProgress(),
                         keep_going=True)
        else:
            if not menu(groups, connections=a.connections, offline=a.offline):
                return 0
    except DownloadCancelled:
        print("\nCancelled. Run again to resume: finished parts are kept.")
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run again to resume: finished parts are kept.")
        return 1
    except DownloadError as exc:
        print(f"\nERROR: {exc}")
        return 1
    print("\nAll selected models are ready (SHA-256 verified).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
