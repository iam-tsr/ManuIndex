import os

from .src.datastore import LocalDataStore
from .src.index import ManuIndex

__version__ = os.environ.get("MANUINDEX_VERSION", "0.3.0")

__all__ = [
    "LocalDataStore",
    "ManuIndex",
]
