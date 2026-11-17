from random_bot import RandomBot
from hearts_gym.engine import Observation, HeartsEngine
from hearts_gym.envs import Card, HeartsGame
from hearts_gym.runner import play_hand
from heuristic_bot import HeuristicBot


class STMBot:
    def __init__(self) -> None:
        self.fallback = HeuristicBot()

    # This added function just checks if it is still possible to shoot the moon
    def moon_still_possible(self, observation: Observation) -> bool:
        for player, cards in enumerate(observation.collected):
            if player == observation.player:
                continue
            if any(HeartsGame.has_penalty(HeartsEngine.card_from_id(c)) for c in cards):
                return False
            return True
    
    def choose_action(self, observation: Observation) -> int:
        # Added this here: Basically, if shooting the moon is not possible anymore, then just play as the heuristic bot would
        if not self.moon_still_possible(observation):
            return self.fallback.choose_action(observation)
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
                return (-100 * abs(card_pts)) - card.rank

if __name__ == "main":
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
