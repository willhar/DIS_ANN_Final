import random
from typing import Protocol

from .engine import Observation


class Bot(Protocol):
    def choose_action(self, observation: Observation) -> int:
        ...


class RandomBot:
    def __init__(self, seed: int | None = None) -> None:
        self._random = random.Random(seed)

    def choose_action(self, observation: Observation) -> int:
        return self._random.choice(observation.legal_actions)
