import problems as prb
import algorithms as alg
from comparisons import runEpisode
import random
import numpy as np

'''
This file will contain the code needed to run a demonstration of your project. 

For the progress report, it should contain code that shows a brief demonstration of random agents attempting to solve each problem. 

For the final report, it should contain code that shows a brief demonstration of each algorithm attempting to solve each problem. 

In both cases, to make sure we can grade these all in time, please ensure that each demonstration is just long enough to show some
meaningful behavior. If your problem is chess playing, for example, you might show 5 moves from each player, where one player uses one 
algorithm and one player uses another. If your problem is snake, you might show game long enough for the player to eat two apples or die
(whichever comes first).
'''

if __name__ == "__main__":
    
    random.seed(1)
    np.random.seed(1)
    games = [
        ("GridWorld", prb.GridWorld, 4),
        ("Snake", prb.Snake, 3)
    ]

    for gameName, gameClass, size in games:

        agents = [
            ("Q-Learning", alg.QLearningAgent()),

            ("Approximate Q-Learning",
             alg.ApproxQLearningAgent()),

            ("Bayesian (weak prior)",
             alg.BayesianQLearningAgent(prior_var=100)),

            ("Bayesian (informative prior)",
             alg.BayesianQLearningAgent(prior_var=1))
        ]

        for agentName, agent in agents:

            print("----------------")
            print("Game:", gameName, size, "x", size)
            print("Training:", agentName)

            for episode in range(1000):
                runEpisode(agent, gameClass(size))

            agent.setTraining(False)

            print("Demonstrating:", agentName)

            game = prb.Game(gameClass(size), agent)
            game.playGame()