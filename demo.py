import csv
import re
import time

import problems as prb
import algorithms as alg

'''
This file will contain the code needed to run a demonstration of your project. 

For the progress report, it should contain code that shows a brief demonstration of random agents attempting to solve each problem. 

For the final report, it should contain code that shows a brief demonstration of each algorithm attempting to solve each problem. 

In both cases, to make sure we can grade these all in time, please ensure that each demonstration is just long enough to show some
meaningful behavior. If your problem is chess playing, for example, you might show 5 moves from each player, where one player uses one 
algorithm and one player uses another. If your problem is snake, you might show game long enough for the player to eat two apples or die
(whichever comes first).
'''

#demoGame = prb.Game(prb.TicTacToe(),alg.RandomAgent(),alg.RandomAgent())
#demoGame.playGame()

#######################################################################
# Addition to the template for ISTA 450/INFO 550.
# demo.py
#######################################################################

from crosswords.puzzle01 import crossword as crossword01
from crosswords.puzzle03 import crossword as crossword02

from problems import Crossword, CrosswordPuzzle, Specification

from algorithms import GreedyRandomAgent, TFIDF_VSM_CosineSimilarityAgent
from algorithms import Word2VecAgent, BacktrackingWithForwardCheckingAgent, CBJWithNoGoodLearningAgent
from algorithms import RequirementsBacktrackingWithForwardCheckingAgent, RequirementsCBJWithNoGoodLearningAgent
from algorithms import RequirementsTFIDFAgent

from pathlib import Path

# constansts for which agent and problem to run
IS_RANDOM_AGENT = False # set to True to run the random agent else False to run the Word2Vec agent
SOLVE_CROSSWORD = False # set to True to run the crossword puzzle else False to run the requirements problem
SOLVE_REQUIREMENTS = True # set to True to run the requirements problem else False to run the crossword puzzle

# constants for requirements problem
INPUT_FILE_NAME = 'requirements_only.csv'
INPUT_FILE = Path(__file__).parent / "data" / INPUT_FILE_NAME
REQ_SOLUTION_NAME = 'requirements_solution.csv'
REQ_SOLUTION_FILE = Path(__file__).parent / "data" / REQ_SOLUTION_NAME

# constants for demo setttings
MAX_ATTEMPTS = 10

# supporting functions in the demo.py file
def print_elapsed_time(elapsed_seconds):
    print(f"Elapsed time: {elapsed_seconds:.3f} seconds")
    print(f"Elapsed time: {elapsed_seconds / 60:.3f} minutes\n")


def test_word2vec_agent():
    print("\nTesting Word2VecAgent...")

    crossword = Crossword(
        grid = crossword02["grid"], # loads the grid
        clues = crossword02["clues"], # loads the clues
    )

    puzzle = CrosswordPuzzle(crossword)

    # verifying the numbering and slots
    print("\n====VALIDATION=====")
    print("slots valid:", puzzle.validate_slots())

    agent = Word2VecAgent(puzzle)

    print("\n====DOMAIN GENERATION TEST=====")
    for variable in puzzle.variables:
        clue = crossword.get_clue(variable)

        print("\n-------------------------")
        print(f"Variable: {variable}")
        print(f"Clue: {clue}")

        domain = agent.domains[variable]

        print(f"Domain size: {len(domain)}")

        print("\nTop Candidates:")
        for word, score in domain[:10]:  # print top 10 candidates
            print(f"{word}: {score:.4f}")


print("\nStarting the demo...\n"\
      "Current set up is: \n"\
      f"IS_RANDOM_AGENT: {IS_RANDOM_AGENT}\n"\
      f"SOLVE_CROSSWORD: {SOLVE_CROSSWORD}\n"
      f"SOLVE_REQUIREMENTS: {SOLVE_REQUIREMENTS}\n"\
      )

# the random agent is not up to date with the latest changes from Node2Vec to Word2Vec.
if IS_RANDOM_AGENT:
    CORRECT_SOLUTION = [list(row) for row in crossword03["solution_grid"]]

    cw = Crossword(
        grid = crossword03["grid"], # loads the grid
        clues = crossword03["clues"], # loads the clues
    )

    cw.print_grid()

    puzzle = CrosswordPuzzle(cw)
    puzzle.build_graph()

    random_agent = GreedyRandomAgent()
    random_agent.set_puzzle(puzzle)
    print(f"Running {random_agent.__str__()}...")
    game = PuzzleGame(puzzle, random_agent, MAX_ATTEMPTS, CORRECT_SOLUTION)

    start_time = time.perf_counter()
    try:
        game.solve_the_puzzle()
    finally:
        elapsed_seconds = time.perf_counter() - start_time
        print_elapsed_time(elapsed_seconds)
    start_time = 0 # reseting the timer for the next problem


    # preping the requirements decomposition
    # try to see if the input file exists
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    spec = Specification()
    spec.load_req(INPUT_FILE)
    print(f"Loaded requirements from {INPUT_FILE}")
    spec.build_graph()

    random_agent.set_spec(spec)

    # loading the expected parents from the solution file
    if not REQ_SOLUTION_FILE.exists():
        raise FileNotFoundError(f"Solution file not found: {REQ_SOLUTION_FILE}")
    requirements_solution = spec.load_correct_solution(REQ_SOLUTION_FILE)

    start_time = time.perf_counter()
    solution = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        spec.reset_requirement_relationships()
        solution = random_agent.solve()
        is_correct, mismatches = spec.check_requirement_solution(
            solution, requirements_solution
        )

        if is_correct:
            print(
                f"\nAGENT FOUND A CORRECT REQUIREMENTS SOLUTION "
                f"after {attempt} attempt(s)."
            )
            break

        print(f"Attempt {attempt}: agent solution did not match requirements_solution.csv.")
    else:
        print(
            f"\nAGENT FAILED TO FIND A CORRECT REQUIREMENTS SOLUTION "
            f"after {MAX_ATTEMPTS} attempts."
        )
        if mismatches:
            print("Example mismatch:", mismatches[0])

    elapsed_seconds = time.perf_counter() - start_time
    print_elapsed_time(elapsed_seconds)

    print(f"{random_agent.__str__()} solution:")
    random_agent.print_solution(solution)
else:
    if SOLVE_CROSSWORD:
        CORRECT_SOLUTION = [list(row) for row in crossword01["solution_grid"]]

        # testing calls
        #test_word2vec_agent()

        # creating the crossword puzzle object
        cw = Crossword(
            grid = crossword01["grid"], # loads the grid
            clues = crossword01["clues"], # loads the clues
            word_bank = crossword01["word_bank"] # loads the word bank
        )
        cw.print_grid()
        #cw.print_clues()
        puzzle = CrosswordPuzzle(cw) # creating the crossword puzzle object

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

        if solution:
            print("\nAgent found a solution:")
            bactrackingwforwardagent.print_solution(solution)
        else:
            print("\nAgent did not find a solution.")
            print("Agent's last attempted solution:")
            bactrackingwforwardagent.print_solution(solution)

        print("\n\n")

        cbj_puzzle = CrosswordPuzzle(cw) # creating a new crossword puzzle object for the CBJ agent
        cbjagent = CBJWithNoGoodLearningAgent(cbj_puzzle)
        print(f"Running {cbjagent.__str__()}...")

        solution = cbjagent.solve()

        if solution:
            print("\nAgent found a solution:")
            cbjagent.print_solution(solution)
        else:
            print("\nAgent did not find a solution.")
            print("Agent's last attempted solution:")
            cbjagent.print_solution(solution)


        # TF-IDF, VSM, cosine similarity demo
        tfidf_agent = TFIDF_VSM_CosineSimilarityAgent(puzzle)
        print("\n\n")
        print(f"Running {tfidf_agent.__str__()}...")

        solution = tfidf_agent.solve()

        if solution is not None:
            print("\nAgent found a solution:")
            tfidf_agent.print_solution(solution)
        else:
            print("\nAgent did not find a solution.")
            print("Agent's last attempted solution:")
            tfidf_agent.print_solution(solution)


    if SOLVE_REQUIREMENTS: # requirements problem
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

        # creating the agent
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

        print(f"{agent_req_backtracking.__str__()} solution:")
        agent_req_backtracking.print_solution(solution)


        # for the CBJ agent
        agent_req_cbj = RequirementsCBJWithNoGoodLearningAgent(spec)
        print(f"Running {agent_req_cbj.__str__()}...")

        # adding timer for solving the requirement decomposition problem
        start_time = time.perf_counter()
        solution = agent_req_cbj.solve()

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

        print(f"{agent_req_cbj.__str__()} solution:")
        agent_req_cbj.print_solution(solution)


        # TF-IDF requirement decomposition demo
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