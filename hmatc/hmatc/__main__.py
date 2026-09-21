"""Support invoking HMATC with ``python -m hmatc``."""

import sys

from .main import main


if __name__ == "__main__":
    sys.argv[0] = "hmatc"
    main()
