'''
This file will contain implementations of each algorithm/agent type.
'''
import random

class RandomAgent:
  def __str__(self):
    return "Random Agent"
  def getMove(self, problem):
    moves = problem.getLegalMoves()
    return moves[random.randrange(len(moves))]


class QLearningAgent:
  def __init__(self, alpha=0.1,
               gamma=0.95, epsilon=0.1):
    self.alpha = alpha
    self.gamma = gamma
    self.epsilon = epsilon

    self.Q = {}
    self.training = True

  def __str__(self):
    return "Q-Learning"

  def setTraining(self, training):
    self.training = training

  def getState(self, problem):
    pass

  def getQ(self, problem, state, move):
    pass

  def getMove(self, problem):
    pass

  def getFutureQ(self, problem, nextState, done):
    pass

  def update(self, problem, state, move,
             reward, nextState, done):
    pass

agent = QLearningAgent()
print(agent)
print(agent.alpha)
print(agent.gamma)
print(agent.epsilon)
print(agent.Q)
print(agent.training)