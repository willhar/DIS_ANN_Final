from hearts_gym.bots import RandomBot
from hearts_gym.engine import Observation, HeartsEngine
from hearts_gym.envs import Card, HeartsGame
from hearts_gym.runner import play_hand


class MyBot:
    def choose_action(self, observation: Observation) -> int:
        return min(
            observation.legal_actions,
            key=lambda action: self._score_action(action, observation),
        )

    # def _table_contains_points(self, observation: Observation) -> bool:
    #     for card_id in observation.table:
    #         if HeartsGame.get_penalty(HeartsEngine.card_from_id(card_id)) > 0:
    #             return True
    #     return False
    # def _get_current_winner(self, table):
    #     if(len(table)>0): # there is a card played
    #         lead_suit = HeartsEngine.card_from_id(table[0][1]).suit
    #         return max(card_id for player,card_id in table if HeartsEngine.card_from_id(card_id).suit == lead_suit)
    #     else:
    #         return -1

    def _score_action(self, action, observation):
        card = HeartsEngine.card_from_id(action)
        card_pts = HeartsGame.get_penalty(card)

        if not observation.table:
            return card_pts + 3
        
        table_cards = [HeartsEngine.card_from_id(card_id) for p_id, card_id in observation.table]
        lead_suit = table_cards[0].suit
        winning_rank = max(c.rank for c in table_cards if c.suit == lead_suit)

        action_wins = card.suit == lead_suit and card.rank > winning_rank
        if(action_wins):
            return sum(HeartsGame.get_penalty(c) for c in table_cards) + card_pts + (3 - len(table_cards))
        else:
            return -1 * card_pts - card.rank

def main() -> None:
    num_games = 1000
    bots = [
        MyBot(),
        RandomBot(seed=1),
        RandomBot(seed=2),
        RandomBot(seed=3),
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


if __name__ == "__main__":
    main()
