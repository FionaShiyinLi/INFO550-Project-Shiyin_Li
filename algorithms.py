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
    if done:
        return 0.0

    moves = problem.getLegalMoves()

    return max(self.getQ(problem, nextState, move)
                 for move in moves)

  def update(self, problem, state, move,
             reward, nextState, done):
    future = self.getFutureQ(problem, nextState, done)

    oldQ = self.getQ(problem, state, move)

    target = reward + self.gamma * future

    self.Q[(state, move)] = oldQ + self.alpha * (target - oldQ)

class ApproxQLearningAgent(QLearningAgent):
  def __init__(self, alpha=0.02, gamma=0.95, epsilon=0.1):
    super().__init__(alpha, gamma, epsilon)
    self.weights = [0.0, 0.0, 0.0]

  def __str__(self):
    return "Approximate Q-Learning"

  def getFeatures(self, problem, state, move):
    pass

  def getQ(self, problem, state, move):
    pass

  def update(self, problem, state, move,
               reward, nextState, done):
    pass


if __name__ == "__main__":
  agent = ApproxQLearningAgent()

  print(agent)
  print(agent.alpha)
  print(agent.gamma)
  print(agent.weights)
  print(agent.training)