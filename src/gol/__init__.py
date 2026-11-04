"""Game of Life soup census: simulate random boards, classify ash objects, write CSVs."""
__version__ = "0.1.0"

from .config import RunConfig, BatchConfig, load_config
from .initial_board import InitialBoard
from .objects import ObjectType, ObjectInstance, ObjectCatalog
from .classifier import Classifier
from .board import Board, BorderLimit
from .run import Run, RunResult
