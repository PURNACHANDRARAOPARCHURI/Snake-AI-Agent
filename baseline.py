import random
from game import SnakeGame
def evaluate_random(game,episodes=800):
    scores=[]
    for i in range(episodes):
        game.reset()
        while True:
            action=random.randint(0,2)
            _,done,score=game.play_state(action,i)
            if done:
                scores.append(score)
                break
    if len(scores)==0:
        return 0
    return sum(scores)/len(scores)
if __name__=="__main__":
    game=SnakeGame()
    baseline_score=evaluate_random(game)
    print(baseline_score)