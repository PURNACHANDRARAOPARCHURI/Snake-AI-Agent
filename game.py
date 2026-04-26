import pygame
import numpy as np
import random
import math
block=20
width=400
height=400
BLACK = (0,0,0)
RED=(255,0,0)
GREEN = (0,255,0)
WHITE=(255,255,255)
up=(0,-block)
down=(0,block)
left=(-block,0)
right=(block,0)
pygame.init()
font=pygame.font.SysFont("arial",25)
class SnakeGame:
    def __init__(self):
        self.display=pygame.display.set_mode((width,height))
        pygame.display.set_caption("Snake RL")
        self.clock=pygame.time.Clock()
        self.reset()
        self.episode=0
    def reset(self):
        self.direction=right
        self.score=0
        self.head=(width//2,height//2)
        self.snake=[self.head]
        self.food=self._place_food()
        self.display.fill(BLACK)
        self.prev_distance = self._dist_to_food() 
        self.frame_iteration=0
        pygame.display.flip()
    def _place_food(self):
        while True:
            food=(random.randint(0,width//block-1)*block,random.randint(0,height//block-1)*block)
            if not food in self.snake:
                return food
    def is_collision(self,pt):
        if pt is None:
            pt=self.head
        if pt[0] < 0 or pt[0] > width - block or pt[1] < 0 or pt[1] > height - block:
            return True
        if pt in self.snake[1:]:
            return True
        return False
    def _dist_to_food(self):
        return math.sqrt((self.head[0] - self.food[0]) ** 2 + (self.head[1] - self.food[1]) ** 2)
    def get_state(self):
        directions=[
            (block,0),(block,block),(0,block),(-block,block),(-block,0),(-block,-block),(0,-block),(block,-block)
        ]
        state=[]
        for dx,dy in directions:
            found_food=0
            found_body=0
            distance=0
            current_dx,current_dy=self.head
            while True:
                current_dx+=dx
                current_dy+=dy
                distance+=1
                if current_dx<0 or current_dx>=width or current_dy<0 or current_dy>=height:
                    break
                if (current_dx, current_dy) in self.snake[1:] and not found_body:
                    found_body = 1
                if (current_dx, current_dy) == self.food:
                    found_food = 1
            state.append(1.0/distance if distance>0 else 1.0)
            state.append(float(found_food))
            state.append(float(found_body))
        return np.array(state,dtype=np.float32)

    def play_state(self,action,episode=0):
        pygame.event.pump()
        self.episode=episode
        self.frame_iteration+=1
        for event in pygame.event.get():
            if event.type==pygame.QUIT:
                pygame.quit()
                quit()
        if isinstance(action,list):
            action=action.index(1)
        dirs=[right,down,left,up]
        idx=dirs.index(self.direction)
        if action==1:
            new_dirs=dirs[(idx+1)%4]
        elif action==2:
            new_dirs=dirs[(idx-1)%4]
        else:
            new_dirs=dirs[idx]
        self.direction=new_dirs
        x,y=self.head
        dx,dy=self.direction
        self.head=(x+dx,y+dy)
        if self.frame_iteration > 300+80 * self.score:
            return -10, True, self.score
        if self.is_collision(self.head):
            self._update_ui()
            self.clock.tick(1000)
            return -10,True,self.score
        self.snake.insert(0,self.head)
        if self.head==self.food:
            self.score+=1
            reward=40
            self.food=self._place_food()
            self.prev_distance = self._dist_to_food()
        else:
            self.snake.pop()
            curr_dist=self._dist_to_food()
            reward = (self.prev_distance - curr_dist) * 0.75-0.35
            self.prev_distance=curr_dist


        self._update_ui()
        self.clock.tick(1000)
        return reward,False,self.score
    def _update_ui(self):
        self.display.fill(BLACK)
        for pt in self.snake:
            pygame.draw.rect(self.display, GREEN,pygame.Rect(pt[0], pt[1], block,block))
        pygame.draw.rect(self.display, RED,pygame.Rect(self.food[0], self.food[1], block, block))
        text1 = font.render("Score: " + str(self.score), True, WHITE)
        text2 = font.render("Episode: "+ str(self.episode), True, WHITE)
        self.display.blit(text1, (10, 10))
        self.display.blit(text2, (10, 40))
        pygame.display.flip()
if __name__=="__main__":
    snake=SnakeGame()
    while True:
        action=random.randint(0,2)
        reward,done,score=snake.play_state(action)
        if done:
            print("Final Score",score)
            break
    






    



