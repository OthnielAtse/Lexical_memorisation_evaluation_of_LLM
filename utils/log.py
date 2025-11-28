from logging import Logger
from typing import Iterable, Optional
from tqdm import tqdm
import logging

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