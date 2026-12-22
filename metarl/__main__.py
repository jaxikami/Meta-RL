"""``python -m metarl <mode>``: see ``metarl.cli``."""

import sys

from metarl.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv))
