"""python -m XSurf ...: the same as the XSurf command (cli.main)."""
import sys

from .cli import main

sys.exit(main())
