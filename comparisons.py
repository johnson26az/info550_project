'''
This file will contain code for performing your comparisons. It should perform (or have a setting that lets us perform) ***ALL*** your comparisons when run. 
We recommend adding the ability to run a subset of the comparisons for testing purposes (as illustrated below). 
'''
'''
import problems as prb
import algorithms as alg

compsToRun = [0]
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
import time

from crosswords.puzzle01 import crossword as crossword01
from crosswords.puzzle02 import crossword as crossword02
from crosswords.puzzle03 import crossword as crossword03
from crosswords.puzzle04 import crossword as crossword04
from crosswords.puzzle05 import crossword as crossword05

from problems import Crossword, CrosswordPuzzle, Specification

from algorithms import BacktrackingWithForwardCheckingAgent, CBJWithNoGoodLearningAgent, TFIDF_VSM_CosineSimilarityAgent
from algorithms import RequirementsBacktrackingWithForwardCheckingAgent, RequirementsCBJWithNoGoodLearningAgent, RequirementsTFIDFAgent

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


def print_agent_solution(agent, solution):
    if solution is None:
        print(f"\n{agent} did not find a solution.")
        return

    print(f"\n{agent} found a solution:")
    agent.print_solution(solution)


print("\nStarting the comparisons...\n")

# setting up the input and solution files for the requirements problem
# try to see if the input file exists
if not INPUT_FILE.exists():
  raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

# establishing the specification and loading the requirements
spec = Specification()
spec.load_req(INPUT_FILE)
# debug - check if the requirements were loaded correctly
print(f"Loaded {len(spec.requirements)} requirements")

# loading the expected parents from the solution file
if not REQ_SOLUTION_FILE.exists():
  raise FileNotFoundError(f"Solution file not found: {REQ_SOLUTION_FILE}")
requirements_solution = spec.load_correct_solution(REQ_SOLUTION_FILE)

spec.build_graph()
#spec.print_graph()

# requirement backtracking with forward checking agent
agent_req_backtracking = RequirementsBacktrackingWithForwardCheckingAgent(spec)
print(f"Running {agent_req_backtracking.__str__()}...")

# adding timer for solving the requirement decomposition problem
start_time = time.perf_counter()
solution = agent_req_backtracking.solve()

predict_top_1 = (agent_req_backtracking.predict_decomposition(k=1))
predict_top_3 = (agent_req_backtracking.predict_decomposition(k=3))
predict_top_5 = (agent_req_backtracking.predict_decomposition(k=5))

top_1_accuracy = spec.top_k_accuracy(predict_top_1, requirements_solution)
top_3_accuracy = spec.top_k_accuracy(predict_top_3, requirements_solution)
top_5_accuracy = spec.top_k_accuracy(predict_top_5, requirements_solution)

precission5, recall5, f1_score5 = spec.precision_recall_f1(predict_top_5, requirements_solution)
print(f"Precision: {precission5:.2f}, Recall: {recall5:.2f}, F1: {f1_score5:.2f}")

elapsed_seconds = time.perf_counter() - start_time
print_elapsed_time(elapsed_seconds)

print_agent_solution(agent_req_backtracking, solution)


# requirement cbj with no-good learning agent

agent_req_cbj = RequirementsCBJWithNoGoodLearningAgent(spec)
print(f"Running {agent_req_cbj.__str__()}...")

# adding timer for solving the requirement decomposition problem
start_time = time.perf_counter()
solution = agent_req_cbj.solve()

# making predictions for the CBJ agent
predict_top_1_cbj = (agent_req_cbj.predict_decomposition(k=1))
predict_top_3_cbj = (agent_req_cbj.predict_decomposition(k=3))
predict_top_5_cbj = (agent_req_cbj.predict_decomposition(k=5))

top_1_accuracy_cbj = spec.top_k_accuracy(predict_top_1_cbj, requirements_solution)
top_3_accuracy_cbj = spec.top_k_accuracy(predict_top_3_cbj, requirements_solution)  
top_5_accuracy_cbj = spec.top_k_accuracy(predict_top_5_cbj, requirements_solution)  

precission5_cbj, recall5_cbj, f1_score5_cbj = spec.precision_recall_f1(predict_top_5_cbj, requirements_solution)
print(f"Precision: {precission5_cbj:.2f}, Recall: {recall5_cbj:.2f}, F1: {f1_score5_cbj:.2f}")

elapsed_seconds = time.perf_counter() - start_time
print_elapsed_time(elapsed_seconds)

print_agent_solution(agent_req_cbj, solution)


# requirements TF-IDF
spec.reset_requirement_relationships()
req_tfidf_agent = RequirementsTFIDFAgent(spec)
print("\n\n")
print(f"Running {req_tfidf_agent.__str__()}...")

start_time = time.perf_counter()
req_tfidf_agent.decompose()
elapsed_seconds = time.perf_counter() - start_time

req_tfidf_solution = {
  requirement.req_id: {
    parent.req_id for parent in requirement.parents
  }

  for requirement in spec.requirements.values()
}

precision, recall, f1_score = spec.precision_recall_f1(
  req_tfidf_solution,
  requirements_solution
)

print(f"Precision: {precision:.2f}, Recall: {recall:.2f}, F1: {f1_score:.2f}")
print_elapsed_time(elapsed_seconds)
print("\nRequirements TF-IDF decomposition:")

for req_id, parent_ids in req_tfidf_solution.items():
  if parent_ids:
    print(f"{req_id} -> {', '.join(sorted(parent_ids))}")



# creating the crossword puzzle object
cw = Crossword(
  grid = crossword01["grid"], # loads the grid
  clues = crossword01["clues"], # loads the clues
  word_bank = crossword01["word_bank"] # loads the word bank
  )
cw.print_grid()
#cw.print_clues()
puzzle = CrosswordPuzzle(cw) # creating the crossword puzzle object


# Backtracking with forward checking agent
bactrackingwforwardagent = BacktrackingWithForwardCheckingAgent(puzzle)
print(f"Running {bactrackingwforwardagent.__str__()}...")

start_time = time.perf_counter()
try:
  solution = bactrackingwforwardagent.solve()
except Exception as e:
  print(f"Error occurred while solving the puzzle: {e}")
finally:
  elapsed_seconds = time.perf_counter() - start_time
  print_elapsed_time(elapsed_seconds)

print_agent_solution(bactrackingwforwardagent, solution)
print("\n\n")


# CBJ with no-good learning agent
cbj_puzzle = CrosswordPuzzle(cw) # creating a new crossword puzzle object for the CBJ agent
cbjagent = CBJWithNoGoodLearningAgent(cbj_puzzle)
print(f"Running {cbjagent.__str__()}...")

solution = cbjagent.solve()

print_agent_solution(cbjagent, solution)


# TF-IDF, VSM, cosine similarity
tfidf_agent = TFIDF_VSM_CosineSimilarityAgent(puzzle)
print("\n\n")
print(f"Running {tfidf_agent.__str__()}...")

solution = tfidf_agent.solve()

print_agent_solution(tfidf_agent, solution)
