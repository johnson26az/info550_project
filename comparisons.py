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
import time, csv
from multiprocessing import Process, Queue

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

TIME_SECONDS = 300  # 5 minutes timeout for each agent
TIME_SECONDS_1 = 120  # 2 minute timeout for each agent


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


def solve_agent_worker(agent, queue):
  try:
    solution = agent.solve()
    result = {
       "solution": solution,
       "solution_found": solution is not None,
       "nodes_expanded": getattr(agent, "nodes_expanded", None),
       "backtracks": getattr(agent, "backtracks", None),
       "backjumps": getattr(agent, "backjumps", None),
       "no_good_hits": getattr(agent, "no_good_hits", None),
       "no_goods_learned": getattr(agent, "no_goods_learned", None)
      }
    queue.put(result)

  except Exception as e:
    queue.put({"error": str(e)})

# using multiprocessing to run the agent with a timeout
# this helps to avoid infinite loops or long-running computations in the agents
def solve_agent_with_timeout(agent, timeout_seconds):
    queue = Queue()
    process = Process(target=solve_agent_worker, args=(agent, queue))

    process.start()
    process.join(timeout_seconds)
  
    if process.is_alive():
        print(f"\n{agent} timed out after {timeout_seconds} seconds.")
        process.terminate()
        process.join()

        return None  # Indicate that the agent did not finish in time

    if not queue.empty():
        result = queue.get()
        if "error" in result:
            print(f"\n{agent} raised an exception: {result['error']}")
            return None
        return result

    return None  # Indicate that no result was obtained


# main function to run the comparisons
# Windows guard for multiprocessing
def main():
  statistics = [] # for storing the statistics of each agent for later analysis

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
  solution = agent_req_backtracking.solve()  # no timeout for this agent

  predict_top_1 = (agent_req_backtracking.predict_decomposition(k=1))
  predict_top_3 = (agent_req_backtracking.predict_decomposition(k=3))
  predict_top_5 = (agent_req_backtracking.predict_decomposition(k=5))

  # storing the statistics for the backtracking agent
  top_1_accuracy = spec.top_k_accuracy(predict_top_1, requirements_solution)
  top_3_accuracy = spec.top_k_accuracy(predict_top_3, requirements_solution)
  top_5_accuracy = spec.top_k_accuracy(predict_top_5, requirements_solution)

  precission5, recall5, f1_score5 = spec.precision_recall_f1(predict_top_5, requirements_solution)
  print(f"Precision: {precission5:.2f}, Recall: {recall5:.2f}, F1: {f1_score5:.2f}")

  elapsed_seconds = time.perf_counter() - start_time
  print_elapsed_time(elapsed_seconds)

  print_agent_solution(agent_req_backtracking, solution)

  statistics.append({
    "problem": "Requirements Decomposition",
    "agent": agent_req_backtracking.__str__(),
    "precision": precission5,
    "recall": recall5,
    "f1_score": f1_score5,
    "top_1_accuracy": top_1_accuracy,
    "top_3_accuracy": top_3_accuracy,
    "top_5_accuracy": top_5_accuracy,
    "status": "solved" if solution is not None else "not solved",
    "elapsed_time": elapsed_seconds
  })


  # requirement cbj with no-good learning agent

  agent_req_cbj = RequirementsCBJWithNoGoodLearningAgent(spec)
  print(f"Running {agent_req_cbj.__str__()}...")

  # adding timer for solving the requirement decomposition problem
  start_time = time.perf_counter()
  solution = agent_req_cbj.solve()  # no timeout for this agent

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

  statistics.append({
    "problem": "Requirements Decomposition",
    "agent": agent_req_cbj.__str__(),
    "precision": precission5_cbj,
    "recall": recall5_cbj,
    "f1_score": f1_score5_cbj,
    "top_1_accuracy": top_1_accuracy_cbj,
    "top_3_accuracy": top_3_accuracy_cbj,
    "top_5_accuracy": top_5_accuracy_cbj,
    "status": "solved" if solution is not None else "not solved",
    "elapsed_time": elapsed_seconds
  })


  # requirements TF-IDF
  spec.reset_requirement_relationships()
  agent_req_tfidf = RequirementsTFIDFAgent(spec)
  print("\n\n")
  print(f"Running {agent_req_tfidf.__str__()}...")

  start_time = time.perf_counter()
  solution = agent_req_tfidf.solve()  # no timeout for this agent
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

  statistics.append({
    "problem": "Requirements Decomposition",
    "agent": agent_req_tfidf.__str__(),
    "precision": precision,
    "recall": recall,
    "f1_score": f1_score,
    "solution_found": solution is not None,
    "elapsed_time": elapsed_seconds
  })


  # Crossword puzzle comparisons
  status = ("Timeout"
            if solution is None
            else "Solved"
  )

  # creating the crossword puzzle object
  crossword_puzzles = {
    "crossword01": crossword01,
    "crossword02": crossword02
    #"crossword03": crossword03,
    #"crossword04": crossword04,
    #"crossword05": crossword05
    }

  for puzzle_name, crossword_data in crossword_puzzles.items():
    print(f"\n\nSolving {puzzle_name}...")

    cw = Crossword(
      grid = crossword_data['grid'],
      clues = crossword_data['clues'],
      word_bank = crossword_data['word_bank']
    )

    cw.print_grid()
    #cw.print_clues()
    puzzle = CrosswordPuzzle(cw) # creating the crossword puzzle object

    expected_solution = [list(row) for row in crossword_data['solution_grid']]

    # Backtracking with forward checking agent
    bactrackingwforwardagent = BacktrackingWithForwardCheckingAgent(puzzle)
    print(f"Running {bactrackingwforwardagent.__str__()}...")
    print(f"Solving {puzzle_name} ...")

    start_time = time.perf_counter()
    result = solve_agent_with_timeout(bactrackingwforwardagent, timeout_seconds=TIME_SECONDS)  # 5 minutes timeout
    elapsed_seconds = time.perf_counter() - start_time

    solution = result["solution"] if result is not None else None
    print_elapsed_time(elapsed_seconds)
    if result is not None:
      print_agent_solution(bactrackingwforwardagent, solution)
    else:
      print("No solution result was returned (timeout or worker error).")
    print("\n\n")

    # printing the result into the csv file
    if result is None:
      statistics.append({
        "problem": "Crossword Puzzle",
        "puzzle": puzzle_name,
        "agent": bactrackingwforwardagent.__str__(),
        "solution_found": False,
        "elapsed_time": elapsed_seconds,
        "nodes_expanded": None,
        "backtracks": None
      })
    else:  
      statistics.append({
        "problem": "Crossword Puzzle",
        "puzzle": puzzle_name,
        "agent": bactrackingwforwardagent.__str__(),
        "solution_found": result["solution_found"],
        "elapsed_time": elapsed_seconds,
        "nodes_expanded": result["nodes_expanded"],
        "backtracks": result["backtracks"]
      })


    # CBJ with no-good learning agent
    cbj_puzzle = CrosswordPuzzle(cw) # creating a new crossword puzzle object for the CBJ agent
    cbjagent = CBJWithNoGoodLearningAgent(cbj_puzzle)
    print(f"Running {cbjagent.__str__()}...")
    print(f"Solving {puzzle_name} ...")

    start_time = time.perf_counter()
    result = solve_agent_with_timeout(cbjagent, timeout_seconds=TIME_SECONDS)  # 5 minutes timeout
    elapsed_seconds = time.perf_counter() - start_time

    solution = result["solution"] if result is not None else None
    print_elapsed_time(elapsed_seconds)
    if result is not None:
      print_agent_solution(cbjagent, solution)
    else:
      print("No solution result was returned (timeout or worker error).")

    # printing the result into the csv file
    if result is None:
      statistics.append({
        "problem": "Crossword Puzzle",
        "puzzle": puzzle_name,
        "agent": cbjagent.__str__(),
        "solution_found": False,
        "elapsed_time": elapsed_seconds,
        "nodes_expanded": None,
        "backjumps": None,
        "no_good_hits": None,
        "no_goods_learned": None
      })
    else:
      statistics.append({
        "problem": "Crossword Puzzle",
        "puzzle": puzzle_name,
        "agent": cbjagent.__str__(),
        "solution_found": result["solution_found"],
        "elapsed_time": elapsed_seconds,
        "nodes_expanded": result["nodes_expanded"],
        "backjumps": result["backjumps"],
        "no_good_hits": result["no_good_hits"],
        "no_goods_learned": result["no_goods_learned"]
      })


    # TF-IDF, VSM, cosine similarity
    tfidf_puzzle = CrosswordPuzzle(cw) # creating a new crossword puzzle object for the TF-IDF agent
    tfidf_agent = TFIDF_VSM_CosineSimilarityAgent(tfidf_puzzle)
    print(f"Running {tfidf_agent.__str__()}...")
    print(f"Solving {puzzle_name} ...")

    start_time = time.perf_counter()
    result = solve_agent_with_timeout(tfidf_agent, timeout_seconds=TIME_SECONDS_1)
    elapsed_seconds = time.perf_counter() - start_time

    solution = result["solution"] if result is not None else None
    print_elapsed_time(elapsed_seconds)
    if result is not None:
      print_agent_solution(tfidf_agent, solution)
    else:
      print("No solution result was returned (timeout or worker error).")

    # printing the result into the csv file
    if result is None:
      statistics.append({
        "problem": "Crossword Puzzle",
        "puzzle": puzzle_name,
        "agent": tfidf_agent.__str__(),
        "solution_found": False,
        "elapsed_time": elapsed_seconds
      })
    else:
      statistics.append({
        "problem": "Crossword Puzzle",
        "puzzle": puzzle_name,
        "agent": tfidf_agent.__str__(),
        "solution_found": result["solution_found"],
        "elapsed_time": elapsed_seconds
      })

  print("\nAll comparisons completed.")

  print("\nPrinting statistics for all agents and problems...")
  ouput_file = Path(__file__).parent / "data" / "comparison_statistics.csv"
  with open(ouput_file, mode='w', newline='') as csvfile:
    fieldnames = list(dict.fromkeys(
      key for stat in statistics for key in stat
    ))
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

    writer.writeheader()
    for stat in statistics:
        writer.writerow(stat)

  print(f"Statistics saved to {ouput_file}")

if __name__ == "__main__":
    main()
