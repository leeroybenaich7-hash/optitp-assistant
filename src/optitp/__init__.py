"""OptiTP Assistant: a RAG assistant answering opticians' third-party payment questions."""
import os as _os

# faiss-cpu and torch each ship their own OpenMP runtime (libomp). On macOS the
# second copy aborts the process unless this flag is set. We also run faiss
# single-threaded (see vectorstore.py), which avoids the known crash between
# the two thread pools. Our index is tiny, so nothing is lost.
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "1.0.0"
