from collections.abc import Sequence

from random_bot import RandomBot
from .engine import HeartsEngine


def play_hand(
    bots: Sequence[Bot],
    seed: int | None = None,
) -> tuple[int, ...]:
    if len(bots) != HeartsEngine.num_players:
        raise ValueError("exactly four bots are required")
    engine = HeartsEngine(seed=seed)
    observation = engine.reset()
    while True:
        action = bots[observation.player].choose_action(observation)
        result = engine.step(action)
        if result.done:
            if result.final_scores is None:
                raise RuntimeError("finished hand has no scores")
            return result.final_scores
        if result.observation is None:
            raise RuntimeError("unfinished hand has no observation")
        observation = result.observation
