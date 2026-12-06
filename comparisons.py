'''
This file will contain code for performing your comparisons. It should perform (or have a setting that lets us perform) ***ALL*** your comparisons when run. 
We recommend adding the ability to run a subset of the comparisons for testing purposes (as illustrated below). 
'''
import problems as prb
import algorithms as alg
import random
import numpy as np
import csv

def runEpisode(agent, problem):
  while not problem.isTerminal():
    state = agent.getState(problem)
    move = agent.getMove(problem)

    oldScore = problem.score
    problem.doMove(move)

    if isinstance(problem, prb.Snake):
        reward = problem.score - oldScore
    else:
        reward = -1

    nextState = agent.getState(problem)
    done = problem.isTerminal()

    if agent.training:
        agent.update(problem, state, move,
                     reward, nextState, done)

  return problem.score


def testAgent(agent, gameClass, size, tests=100):

  agent.setTraining(False)

  totalFood = 0
  found = 0
  totalSteps = 0

  for i in range(tests):
      game = gameClass(size)
      outcome = runEpisode(agent, game)

      if gameClass == prb.Snake:
          totalFood += outcome

      else:
          if outcome is None:
              totalSteps += 2 * size * size
          else:
              found += 1
              totalSteps += outcome

  agent.setTraining(True)

  if gameClass == prb.Snake:
      return totalFood / tests, None, None

  else:
      successRate = 100 * found / tests
      avgSteps = totalSteps / tests

      return None, successRate, avgSteps

def testSameConditions(agent, gameClass, size, seed, tests=100):

    savedRandom = random.getstate()
    savedNumpy = np.random.get_state()
    wasTraining = agent.training

    try:
        random.seed(10000 + seed)
        np.random.seed(10000 + seed)

        return testAgent(agent, gameClass, size, tests)

    finally:
        random.setstate(savedRandom)
        np.random.set_state(savedNumpy)
        agent.setTraining(wasTraining)

def saveCSV(filename, header, rows):
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

compsToRun = [0, 1, 2, 3]

if __name__ == "__main__":

    seeds = range(1, 11)

    checkpoints = [100, 500, 1000]
    checkEvery = 50

    games = [
        ("GridWorld", prb.GridWorld, 4),
        ("GridWorld", prb.GridWorld, 8),
        ("Snake", prb.Snake, 3),
        ("Snake", prb.Snake, 4)
    ]

    results = []
    efficiency = []
    transfer = []

    for gameName, gameClass, size in games:

        for seed in seeds:

            agents = [
                (0, "Q-Learning", alg.QLearningAgent()),

                (1, "Approximate Q-Learning",
                 alg.ApproxQLearningAgent()),

                (2, "Bayesian (weak prior)",
                 alg.BayesianQLearningAgent(prior_var=100)),

                (3, "Bayesian (informative prior)",
                 alg.BayesianQLearningAgent(prior_var=1))
            ]

            for compID, agentName, agent in agents:

                if compID in compsToRun:

                    random.seed(seed)
                    np.random.seed(seed)

                    firstReached = None

                    for episode in range(1, max(checkpoints) + 1):

                        runEpisode(agent, gameClass(size))

                        if episode % checkEvery == 0 or episode in checkpoints:

                            food, success, steps = testSameConditions(
                                agent, gameClass, size, seed
                            )

                            # Learning efficiency
                            if firstReached is None:

                                if gameClass == prb.Snake:
                                    if food >= 0.5 * (size * size - 2):
                                        firstReached = episode

                                else:
                                    if success >= 90:
                                        firstReached = episode

                            # Checkpoint results
                            if episode in checkpoints:

                                results.append([
                                    gameName, size, agentName, seed,
                                    episode, food, success, steps
                                ])

                                print(gameName, size, "x", size)
                                print(agentName)
                                print("Seed:", seed)
                                print("Episodes:", episode)

                                if gameClass == prb.Snake:
                                    print("Average food:", food)
                                else:
                                    print("Success rate:", success)
                                    print("Average steps:", steps)

                                # Transfer learning
                                if gameClass == prb.GridWorld and size == 4:
                                    _, transferSuccess, transferSteps = testSameConditions(
                                        agent, prb.GridWorld, 8, seed
                                    )

                                    transfer.append([
                                        agentName, seed, episode, 4, 8,
                                        transferSuccess, transferSteps
                                    ])

                                    print("Transfer success rate:",
                                          transferSuccess)

                                    print("Transfer average steps:",
                                          transferSteps)

                                print("----------------")

                    efficiency.append([
                        gameName, size, agentName, seed, firstReached
                    ])

                    print("First reached target:", firstReached)

    saveCSV(
        "results.csv",
        ["game", "size", "algorithm", "seed", "episodes",
         "average_food", "success_rate_percent",
         "average_capped_steps"],
        results
    )

    saveCSV(
        "learning_efficiency.csv",
        ["game", "size", "algorithm", "seed",
         "first_reached_episode"],
        efficiency
    )

    saveCSV(
        "transfer_results.csv",
        ["algorithm", "seed", "episodes", "train_size",
         "test_size", "success_rate_percent",
         "average_capped_steps"],
        transfer
    )
