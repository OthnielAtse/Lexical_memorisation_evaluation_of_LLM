from pathlib import Path
from omegaconf import OmegaConf

__version__ = "1.0.0"

ROOT = Path(__file__).parent.parent.resolve()

CONFIG_FILE_PATH = ROOT / "src"
CONFIG_FILE_NAME = "config.yaml"

DATA = ROOT / "data"

CORPUS = DATA / "corpus"
CORPUS.mkdir(parents=True, exist_ok=True)

CACHE = DATA / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

OUTPUT = ROOT / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)


logger = None
cfg = OmegaConf.create()