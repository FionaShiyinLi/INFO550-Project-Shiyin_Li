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
    if hasattr(problem, "stepsWithoutFood"):
      return (problem.state, problem.stepsWithoutFood)

    return (problem.state, problem.ticks)

  def getQ(self, problem, state, move):
    return self.Q.get((state, move), 0.0)

  def getMove(self, problem):
    moves = problem.getLegalMoves()
    state = self.getState(problem)

    bestValue = None
    bestMove = None

    for move in moves:
      value = self.getQ(problem, state, move)

      if bestValue is None or value > bestValue:
        bestValue = value
        bestMove = move

    return bestMove


  def getFutureQ(self, problem, nextState, done):
    pass

  def update(self, problem, state, move,
             reward, nextState, done):
    pass

if __name__ == "__main__":
  from problems import GridWorld

  agent = QLearningAgent()
  game = GridWorld(4)

  state = agent.getState(game)

  print("Legal moves:", game.getLegalMoves())

  agent.Q[(state, (1, 0))] = 2.0
  agent.Q[(state, (0, 1))] = 5.0

  print("Best move:", agent.getMove(game))