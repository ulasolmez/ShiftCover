"""Start Simplex Planner (opens your browser).

Usage:  python run_planner.py                 start the app
        python run_planner.py batch my.txt    run a batch script (no browser)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        from planner.batch import main as batch_main
        sys.exit(batch_main(sys.argv[2:]))
    from planner.server import main
    main(open_browser="--no-browser" not in sys.argv)
