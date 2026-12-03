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

  results = []

  for i in range(tests):
    game = prb.GridWorld(size)
    outcome = runEpisode(agent, game)

    results.append(outcome)

  agent.setTraining(True)

  return results


compsToRun = [0]

if __name__ == "__main__":

    if 0 in compsToRun:

        agent = alg.QLearningAgent()

        # Training
        for i in range(100):
          runEpisode(agent, prb.GridWorld(4))

        # Testing
        results = testAgent(agent, 4, tests=10)

        print("Test results:", results)

  
