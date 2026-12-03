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

    agent.update(problem, state, move,
                 reward, nextState, done)

  return problem.score

compsToRun = [0]

if __name__ == "__main__":

    if 0 in compsToRun:

        agent = alg.QLearningAgent()

        for i in range(3):

            game = prb.GridWorld(4)
            outcome = runEpisode(agent, game)

            print("Episode:", i + 1)
            print("Outcome:", outcome)
            print("Q-table size:", len(agent.Q))
  
