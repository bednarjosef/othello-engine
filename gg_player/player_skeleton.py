from typing import Literal


class PlayerSkeleton():
    '''Basic player skeleton for the tournament.'''
   
    def __init__(self, my_color: Literal[0, 1], opponent_color: Literal[0, 1]):
        self.my_color = my_color
        self.opp_color = opponent_color
        
    def select_move(self, board: list[list[int]]) -> tuple[int, int] | None:
        pass
    