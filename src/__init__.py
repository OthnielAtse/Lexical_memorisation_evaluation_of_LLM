from pathlib import Path
from typing import Dict, Callable

from omegaconf import OmegaConf, DictConfig
import utils
from utils.log import init_logger, logger



def init_config(config_path: str = None,
                config_file: str = None,
                args: Dict = None) -> DictConfig:
    
    default_args = {"verbose": True}
    
    config = OmegaConf.create()
    config.merge_with(default_args)
    if config_path and config_file:
        file = Path(config_path) / config_file
        if file.is_file():
            config.merge_with(OmegaConf.load(str(file)))
    if args is not None:
        config.merge_with(args)
    return config



def merge_config(config_path: str = None,
                 config_file: str = None,
                 cfg: DictConfig = None) -> DictConfig:
    cfg = OmegaConf.create() if cfg is None else cfg
    if config_path and config_file:
        file = Path(config_path) / config_file
        if file.is_file():
            cfg.merge_with(OmegaConf.load(str(file)))
    return cfg



def run_experiment(
        command : str,
        config_path: str,
        config_file: str,
        callback: Callable = None,
        **kwargs
) -> None:
    # parse configuration
    args = locals()
    args.pop("callback")
    args.pop("kwargs")
    config_path = args.pop("config_path")
    config_file = args.pop("config_file")
    for k, v in kwargs.items():
        args[k] = v
    cfg = init_config(
        config_path=config_path,
        config_file=config_file,
        args=args
    )
    start(callback, cfg)



def start(
        fn: Callable,
        cfg: DictConfig
) -> None:
    
    # cache path
    if not cfg.get("cache_path"):
        cache_path = utils.DATA / "cache"
        cache_path.mkdir(parents=True, exist_ok=True)
        cfg.cache_path = str(cache_path)
    
    # update cfg
    utils.cfg.merge_with(cfg)
    
    init_logger(
        logger=logger,
        verbose=cfg.verbose,
    )
    utils.logger = logger
    # callback
    if fn is not None:
        fn(cfg)