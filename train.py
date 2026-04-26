import random
import pygame
import numpy as np
import torch
from plot import plot_all
from agent import Agent
from game import SnakeGame
import matplotlib.pyplot as plt
from baseline import evaluate_random
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
agent=Agent()
game=SnakeGame()
import cv2

out = cv2.VideoWriter("snake_agent.avi",cv2.VideoWriter_fourcc(*'XVID'),10,(400, 400))
scores=[]
mean_scores=[]
loss=[]
epsilons=[]
plt.ion()
plt.figure(figsize=(12,8))
for episode in range(800):
    game.reset()
    state=game.get_state()

    game._update_ui()
    while True:
        pygame.event.pump()
        game.episode=episode
        action=agent.choose_action(state)
        reward,done,score=game.play_state(action,episode)
        frame = pygame.surfarray.array3d(game.display)
        frame = np.transpose(frame, (1, 0, 2))
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if episode>750:
            out.write(frame)
        next_state=game.get_state()
        agent.remember(state,action,reward,next_state,done)
        agent.train_step()
        state=next_state
        if done:
            print(f"Episode {episode} ended with score {score}")  
            pygame.time.delay(1) 
            break
    for _ in range(30):
        agent.train_step()
    agent.epsilon=max(0.01,agent.epsilon*0.999)
    scores.append(score)
    mean_scores.append(sum(scores)/len(scores))
    losses = agent.losses
    epsilons.append(agent.epsilon)
    print(f"Episode {episode:4d} | Score {score:3d} | Mean {mean_scores[-1]:6.2f} | ε {agent.epsilon:.4f}")
    if episode%20==0:
        plot_all(scores, mean_scores, losses, epsilons)
    if episode%30==0:
        agent.target_model.load_state_dict(agent.model.state_dict())
    if len(scores)>=50 and sum(scores[-50:])/50 > 50:
        print(f"Early stop at episode {episode}: last-50 mean = {sum(scores[-50:])/50:.2f}")
        break
out.release()
torch.save(agent.model.state_dict(),"dueling_dqn_snake.pth")
pygame.quit()
plt.ioff()
from plot import plot_final
plot_final(scores, mean_scores, agent.losses, epsilons)
print("\nTraining complete. Final mean score:", mean_scores[-1])

