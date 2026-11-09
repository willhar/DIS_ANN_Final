import pytest

from hearts_gym.bots import RandomBot
from hearts_gym.engine import HeartsEngine
from hearts_gym.envs.card_deck import Card
from hearts_gym.envs.hearts_game import HeartsGame
from hearts_gym.runner import play_hand


def card(suit: int, rank: str) -> Card:
    return Card(suit, Card.RANKS.index(rank))


def moon_cards() -> list[Card]:
    return [
        *(Card(Card.SUIT_HEART, rank) for rank in range(Card.NUM_RANKS)),
        card(Card.SUIT_SPADE, "Q"),
    ]


def finished_game(shooter_cards: list[Card]) -> HeartsGame:
    game = HeartsGame()
    game.reset()
    game.hands = [[], [], [], []]
    game.table_cards = []
    game.collected = [shooter_cards, [], [], []]
    return game


def test_jack_of_diamonds_scores_minus_ten_and_is_allowed_first_trick() -> None:
    jack = card(Card.SUIT_DIAMOND, "J")
    assert HeartsGame.get_penalty(jack) == -10
    assert not HeartsGame.has_penalty(jack)


def test_moon_without_jack_scores_zero_for_shooter() -> None:
    game = finished_game(moon_cards())
    game.penalties = [26, -10, 0, 0]
    assert game.compute_final_penalties() == [0, 26, 26, 26]
    assert game.has_shot_the_moon(0)


def test_moon_with_jack_scores_minus_ten_for_shooter() -> None:
    game = finished_game([
        *moon_cards(),
        card(Card.SUIT_DIAMOND, "J"),
    ])
    game.penalties = [16, 0, 0, 0]
    assert game.compute_final_penalties() == [-10, 26, 26, 26]
    assert game.has_shot_the_moon(0)


def test_step_rejects_illegal_card() -> None:
    engine = HeartsEngine(seed=1)
    engine.reset()
    with pytest.raises(ValueError, match="illegal action"):
        engine.step(52)


@pytest.mark.parametrize("seed", range(20))
def test_random_hand_finishes_with_consistent_scores(seed: int) -> None:
    scores = play_hand(
        [RandomBot(seed * 4 + player) for player in range(4)],
        seed=seed,
    )
    assert sum(scores) in {16, 68, 78}
