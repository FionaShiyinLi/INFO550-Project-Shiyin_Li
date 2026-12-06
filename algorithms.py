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

    if self.training and random.random() < self.epsilon:
        return random.choice(moves)

    state = self.getState(problem)
    bestValue = None
    bestMoves = []

    for move in moves:
        value = self.getQ(problem, state, move)

        if bestValue is None or value > bestValue:
            bestValue = value
            bestMoves = [move]

        elif value == bestValue:
            bestMoves.append(move)

    return random.choice(bestMoves)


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
    self.weights = [0.0, 0.0, 0.0, 0.0, 0.0]

  def __str__(self):
    return "Approximate Q-Learning"

  def getFeatures(self, problem, state, move):
      board, steps = state

      goal = board[0]
      position = board[1]

      newPosition = (
          position[0] + move[0],
          position[1] + move[1]
      )

      size = problem.size

      oldDistance = (
              abs(position[0] - goal[0])
              + abs(position[1] - goal[1])
      )

      newDistance = (
              abs(newPosition[0] - goal[0])
              + abs(newPosition[1] - goal[1])
      )

      snakeLength = 0

      if len(board) > 2:
          snakeLength = len(board) - 1

      return [
          1.0,
          oldDistance - newDistance,
          newDistance / (2 * (size - 1)),
          steps / (2 * size * size),
          snakeLength / (size * size)
      ]


  def getQ(self, problem, state, move):
      features = self.getFeatures(problem, state, move)

      value = 0.0

      for i in range(len(self.weights)):
          value += self.weights[i] * features[i]

      return value

  def update(self, problem, state, move,
               reward, nextState, done):
      future = self.getFutureQ(problem, nextState, done)

      target = reward + self.gamma * future

      error = target - self.getQ(problem, state, move)

      features = self.getFeatures(problem, state, move)

      for i in range(len(self.weights)):
          self.weights[i] += self.alpha * error * features[i]



class BayesianQLearningAgent(QLearningAgent):
    def __init__(self, gamma=0.95, prior_mean=0.0,
                 prior_var=10.0, observation_var=1.0):

        super().__init__(gamma=gamma, epsilon=0.0)

        self.prior_mean = prior_mean
        self.prior_var = prior_var
        self.observation_var = observation_var

        self.posterior = {}

    def __str__(self):
        return "Bayesian Q-Learning (approximate)"

    def getPosterior(self, state, move):
        return self.posterior.get(
            (state, move),
            (self.prior_mean, self.prior_var)
        )

    def getQ(self, problem, state, move):
        mean, variance = self.getPosterior(state, move)

        return mean

    def update(self, problem, state, move,
               reward, nextState, done):

        future = self.getFutureQ(problem, nextState, done)
        target = reward + self.gamma * future

        mean, variance = self.getPosterior(state, move)
        noise = self.observation_var

        newMean = (noise * mean + variance * target) / (variance + noise)

        newVar = (variance * noise) / (variance + noise)

        self.posterior[(state, move)] = (newMean, newVar)

    def getMove(self, problem):

        if not self.training:
            return super().getMove(problem)

        moves = problem.getLegalMoves()
        state = self.getState(problem)

        bestValue = None
        bestMove = None

        for move in moves:
            mean, variance = self.getPosterior(state, move)

            value = random.gauss(mean, variance ** 0.5)

            if bestValue is None or value > bestValue:
                bestValue = value
                bestMove = move

        return bestMove


if __name__ == "__main__":
    from problems import GridWorld, Snake

    agent = ApproxQLearningAgent()

    # GridWorld
    game = GridWorld(4)
    game.state = ((0, 2), (0, 0))
    game.ticks = 4

    state = agent.getState(game)

    print("GridWorld features:",
          agent.getFeatures(game, state, (0, 1)))

    # Snake
    game = Snake(4)
    game.stepsWithoutFood = 4

    state = agent.getState(game)

    print("Snake features:",
          agent.getFeatures(game, state, (-1, 0)))

    print("Weights:", agent.weights)
