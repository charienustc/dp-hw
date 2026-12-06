"""Paths and SMS normalization shared by linear and neural inference."""
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
DATA = ROOT / "data"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())
