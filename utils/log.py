from logging import Logger
from typing import Iterable, Optional
from tqdm import tqdm
import logging
from logging import Logger, StreamHandler


def init_logger(logger: Logger,
                level: int = logging.INFO,
                verbose: bool = True) -> Logger:
    if verbose:
        logger.setLevel(level)
    return logger


class TqdmHandler(StreamHandler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            self.handleError(record)


def get_logger(name: Optional[str] = None) -> Logger:
    logger = logging.getLogger(name)
    if name is None:
        logging.basicConfig(
            format="[%(asctime)s %(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[TqdmHandler()]
        )
    return logger

def progress_bar(logger: Logger,
                 iterator: Iterable = None,
                 total: int = None,
                 ncols: Optional[int] = None,
                 bar_format: Optional[str] =
                 "{l_bar}{bar:20}| {n_fmt}/{total_fmt} {elapsed}<{remaining}, {rate_fmt}{postfix}",
                 leave: bool = False,
                 **kwargs) -> tqdm:
    return tqdm(
        iterator,
        total=total,
        ncols=ncols,
        bar_format=bar_format,
        ascii=False,
        disable=(not (logger.level == logging.INFO)),
        leave=leave,
        **kwargs
    )



logger = get_logger()