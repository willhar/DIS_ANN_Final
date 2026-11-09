from dataclasses import dataclass
from typing import Optional

from .envs.card_deck import Card
from .envs.hearts_game import HeartsGame


@dataclass(frozen=True)
class Observation:
    player: int
    hand: tuple[int, ...]
    table: tuple[tuple[int, int], ...]
    collected: tuple[tuple[int, ...], ...]
    scores: tuple[int, ...]
    legal_actions: tuple[int, ...]
    hearts_broken: bool
    first_trick: bool


@dataclass(frozen=True)
class StepResult:
    observation: Optional[Observation]
    played_card: int
    trick_winner: Optional[int]
    trick_score: Optional[int]
    done: bool
    final_scores: Optional[tuple[int, ...]]


class HeartsEngine:
    num_players = 4
    num_actions = 52

    def __init__(self, seed: int | None = None) -> None:
        self._game = HeartsGame(num_players=self.num_players, seed=seed)

    @staticmethod
    def card_id(card: Card) -> int:
        return card.suit * Card.NUM_RANKS + card.rank

    @staticmethod
    def card_from_id(card_id: int) -> Card:
        if not 0 <= card_id < HeartsEngine.num_actions:
            raise ValueError(f"card id must be between 0 and 51, got {card_id}")
        return Card(card_id // Card.NUM_RANKS, card_id % Card.NUM_RANKS)

    @property
    def active_player(self) -> int:
        if not self._game._is_reset or self._game.is_done():
            raise RuntimeError("no player is active")
        return self._game.active_player_index

    def reset(self) -> Observation:
        self._game.reset()
        return self.observe()

    def observe(self) -> Observation:
        player = self.active_player
        game = self._game
        leader = game.leading_player_index
        if leader is None:
            raise RuntimeError("the current trick has no leader")
        table = tuple(
            (
                (leader + offset) % self.num_players,
                self.card_id(card),
            )
            for offset, card in enumerate(game.table_cards)
        )
        legal_actions = tuple(
            self.card_id(game.hands[player][index])
            for index in game.get_legal_actions(player)
        )
        return Observation(
            player=player,
            hand=tuple(self.card_id(card) for card in game.hands[player]),
            table=table,
            collected=tuple(
                tuple(self.card_id(card) for card in cards)
                for cards in game.collected
            ),
            scores=tuple(game.penalties),
            legal_actions=legal_actions,
            hearts_broken=game.leading_hearts_allowed,
            first_trick=game.is_first_trick,
        )

    def step(self, action: int) -> StepResult:
        if action not in self.observe().legal_actions:
            raise ValueError(f"illegal action {action}")
        game = self._game
        hand = game.hands[game.active_player_index]
        card_index = next(
            index
            for index, card in enumerate(hand)
            if self.card_id(card) == action
        )
        played_card, was_illegal, trick_winner, trick_score = (
            game.play_card(card_index)
        )
        if was_illegal:
            raise RuntimeError("engine rejected a legal action")
        done = game.is_done()
        final_scores = (
            tuple(game.compute_final_penalties()) if done else None
        )
        return StepResult(
            observation=None if done else self.observe(),
            played_card=self.card_id(played_card),
            trick_winner=trick_winner,
            trick_score=trick_score,
            done=done,
            final_scores=final_scores,
        )
