from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parent
def digest(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
