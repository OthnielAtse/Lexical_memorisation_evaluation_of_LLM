from pathlib import Path
from omegaconf import OmegaConf

__version__ = "1.0.0"

BASE_URL_OLLAMA_MODELE = "http://dockergpu1.pedagogie.sandbox.univ-tours.fr:11434/"

ROOT = Path(__file__).parent.parent.resolve()

logger = None
cfg = OmegaConf.create()