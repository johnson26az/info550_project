'''
This file will contain code for performing your comparisons. It should perform (or have a setting that lets us perform) ***ALL*** your comparisons when run. 
We recommend adding the ability to run a subset of the comparisons for testing purposes (as illustrated below). 
'''
import problems as prb
import algorithms as alg

compsToRun = [0]
'''
if 0 in compsToRun: 
  winsZero=0
  winsOne=0
  draws=0
   
  for i in range(100):
    compGame = prb.Game(prb.TicTacToe(),alg.RandomAgent(),alg.RandomAgent(),False)
    outcome  = compGame.playGame()
    if outcome == 0:
      winsZero+=1
    if outcome == 1:
      winsOne+=1
    if outcome == -1:
      draws+=1  
      
  print(f"P0 Wins: {winsZero}\nP1 Wins: {winsOne}\nDraws: {draws}")  

'''
#######################################################################
# Addition to the template for ISTA 450/INFO 550.
# comparisons.py
#######################################################################

from pathlib import Path

from crosswords.puzzle01 import crossword as crossword01
from crosswords.puzzle02 import crossword as crossword02
from crosswords.puzzle03 import crossword as crossword03
from crosswords.puzzle04 import crossword as crossword04
from crosswords.puzzle05 import crossword as crossword05

from problems import Crossword, CrosswordPuzzle, Specification

from algorithms import BacktrackingWithForwardCheckingAgent, CBJWithNoGoodLearningAgent
from algorithms import RequirementsBacktrackingWithForwardCheckingAgent, RequirementsCBJWithNoGoodLearningAgent

# constants for requirements problem
INPUT_FILE_NAME = 'requirements_only.csv'
INPUT_FILE = Path(__file__).parent / "data" / INPUT_FILE_NAME
REQ_SOLUTION_NAME = 'requirements_solution.csv'
REQ_SOLUTION_FILE = Path(__file__).parent / "data" / REQ_SOLUTION_NAME

# constants for crossword problem
CORRECT_SOLUTION = [list(row) for row in crossword02["solution_grid"]]

# helper functions
def print_elapsed_time(elapsed_seconds):
    print(f"Elapsed time: {elapsed_seconds:.3f} seconds")
    print(f"Elapsed time: {elapsed_seconds / 60:.3f} minutes\n")

print("\nStarting the comparisons...\n")










# comparison of the crossword solvers
