import logging
import sys

# Configure a standard logger for the RAG Backend
logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger("RAG-BACKEND")
