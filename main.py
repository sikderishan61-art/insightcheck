"""Entry point: ``python main.py analyze examples/sample_data.csv``."""

import sys

from insightcheck.cli import main

if __name__ == "__main__":
    sys.exit(main())
