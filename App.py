"""SECourses Cutout Studio launcher (kept under the old name so existing guides and scripts keep working).

Usage: python App_HQ.py [--share] [--server 0.0.0.0] [--port 7860] [--offline] [--allowed_paths a,b] [--no-browser]
"""
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rmbg_app.main import main

    main()
