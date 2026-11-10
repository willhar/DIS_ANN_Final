from random_bot import RandomBot
from hearts_gym.engine import Observation, HeartsEngine
from hearts_gym.envs import Card, HeartsGame
from hearts_gym.runner import play_hand
from heuristic_bot import HeuristicBot


class STMBot:
    def choose_action(self, observation: Observation) -> int:
        return max(
            observation.legal_actions,
            key=lambda action: self._score_action(action, observation),
        )
    def _score_action(self, action, observation):
        card = HeartsEngine.card_from_id(action)
        card_pts = HeartsGame.get_penalty(card)
        if not observation.table:
            return card.rank
        table_cards = [HeartsEngine.card_from_id(card_id) for p_id, card_id in observation.table]
        lead_suit = table_cards[0].suit
        winning_rank = max(c.rank for c in table_cards if c.suit == lead_suit)
        action_wins = card.suit == lead_suit and card.rank > winning_rank
        if(action_wins):
            if len(observation.table) == 3:
                return sum(HeartsGame.get_penalty(c) for c in table_cards) - card_pts
            else:
                return sum(HeartsGame.get_penalty(c) for c in table_cards) + card_pts
        else:
            if(sum(HeartsGame.get_penalty(c) for c in table_cards) > 0):
                return -100000
            else:
                return (-100 * card_pts) - card.rank


num_games = 1000
bots = [
    RandomBot(),
    RandomBot(),
    STMBot(),
    HeuristicBot(),
]
total_scores = [0, 0, 0, 0]
wins = [0, 0, 0, 0]

for seed in range(num_games):
    scores = play_hand(bots, seed=seed)
    best_score = min(scores)
    for player, score in enumerate(scores):
        total_scores[player] += score
        if score == best_score:
            wins[player] += 1

for player in range(4):
    print(
        f"Player {player}: "
        f"average score={total_scores[player] / num_games:.2f}, "
        f"wins={wins[player]}"
    )
