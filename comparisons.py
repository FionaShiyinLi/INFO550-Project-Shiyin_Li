'''
This file will contain code for performing your comparisons. It should perform (or have a setting that lets us perform) ***ALL*** your comparisons when run. 
We recommend adding the ability to run a subset of the comparisons for testing purposes (as illustrated below). 
'''
import problems as prb
import algorithms as alg


def runEpisode(agent, problem):
  while not problem.isTerminal():
    state = agent.getState(problem)
    move = agent.getMove(problem)

    problem.doMove(move)

    reward = -1
    nextState = agent.getState(problem)
    done = problem.isTerminal()

    if agent.training:
      agent.update(problem, state, move,
                   reward, nextState, done)

  return problem.score

def testAgent(agent, size, tests=100):

  agent.setTraining(False)

  found = 0
  totalSteps = 0

  for i in range(tests):
    game = prb.GridWorld(size)
    outcome = runEpisode(agent, game)

    if outcome is None:
        totalSteps += 2 * size * size
    else:
        found += 1
        totalSteps += outcome

  agent.setTraining(True)

  successRate = 100 * found / tests
  avgSteps = totalSteps / tests

  return successRate, avgSteps


compsToRun = [0]

if __name__ == "__main__":

    if 0 in compsToRun:

        agent = alg.QLearningAgent()

        checkpoints = [100, 500, 1000]

        for episode in range(1, 1001):

            runEpisode(agent, prb.GridWorld(4))

            if episode in checkpoints:
                success, steps = testAgent(agent, 4)

                print("Episodes:", episode)
                print("Success rate:", success)
                print("Average steps:", steps)
                print("----------------")

    if 1 in compsToRun:

        agent = alg.ApproxQLearningAgent()

        checkpoints = [100, 500, 1000]

        for episode in range(1, 1001):

            runEpisode(agent, prb.GridWorld(4))

            if episode in checkpoints:
                success, steps = testAgent(agent, 4)

                print("Episodes:", episode)
                print("Weights:", agent.weights)
                print("Success rate:", success)
                print("Average steps:", steps)
  
