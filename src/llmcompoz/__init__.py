"""LLMcompoz: build a language model from nothing, and run the ones other people built."""
__version__ = "0.1.2"

from .core.deps import activate as _activate

_activate()          # a PyTorch installed by the app itself lives outside site-packages
