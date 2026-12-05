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


#######################################################################
# Addition to the template for ISTA 450/INFO 550.
# algorithms.py
#######################################################################

# extending the RandomAgent to solve the crossoword and requirements
# decomposition problems using a greedy approach.
# NOTE: this class represents the old architecture: this was not updated to use the Word2Vec embeddings for the crossword puzzle and
# the Node2Vec embeddings for the requirements decomposition problem.
class GreedyRandomAgent(RandomAgent):
  def __str__(self):
    return "Greedy Random Agent"

  
  def __init__(self):
    self.puzzle = None
    self.spec = None
    self.model = None


  def set_puzzle(self, puzzle):
    self.puzzle = puzzle
    self.model = None


  def set_spec(self, spec):
    self.spec = spec
    self.model = None


  def initialize_embeddings(self, problem):
    if self.model is not None:
      return

    if not hasattr(problem, "build_graph"):
      return

    problem.build_graph()

    if problem.G.number_of_nodes() == 0:
      return

    if problem.G.number_of_edges() == 0:
      return

    node2vec = Node2Vec(
      problem.G,
      dimensions = 128,
      walk_length = 20,
      num_walks = 100,
      workers = 4
    )

    self.model = node2vec.fit(window=10, min_count=1)


  # this will check if the candidate word is consistent with the already assigned neighboring slots in the crossword puzzle
  def crossword_is_consistent(self, problem, slot_id, word):
    # check whether a candidate word agrees with already assigned neiboring slots
    for neighbor in problem.graph[slot_id]["neighbors"]:
      if neighbor not in problem.assignment:
        continue

      assigned_word = problem.assignment[neighbor]

      my_index, neighbor_index = problem.graph[slot_id]["intersections"][neighbor]

      if word[my_index] != assigned_word[neighbor_index]:
        return False

    return True


  # greedy heuristic score
  # for solving the crossword puzzle
  def crosssword_score_word(self, problem, slot_id, word):
    score = 0.0

    try:
      score += self.model.wv.similarity(slot_id, word)
    except KeyError:
      pass

    # reward compatibility with neighboring slots
    for neighbor in problem.graph[slot_id]["neighbors"]:
      if neighbor in problem.assignment:
        assigned_word = problem.assignment[neighbor]

        try:
          score += self.model.wv.similarity(word, assigned_word)
        except KeyError:
          pass
      else:
        my_index, neighbor_index = problem.graph[slot_id]["intersections"][neighbor]

        compatibility_count = 0

        for candidate in problem.domain[neighbor]:
          if candidate[neighbor_index] == word[my_index]:
            compatibility_count += 1

          score += compatibility_count

    return score


  def get_move(self, problem):

    # crossword puzzle
    if hasattr(problem, "slots"):
      return self._crossword_get_move(problem)
    
    # requirements decomposition problem
    elif hasattr(problem, "requirements"):
      return self._decomposition_get_move(problem)

    return None


  def _crossword_get_move(self, problem):
    if self.model is None:
      self.initialize_embeddings(problem)

    unassigned_slots = [
      slot_id
      for slot_id in problem.slots
      if slot_id not in problem.assignment
    ]

    if not unassigned_slots:
      return None

    # mrv heuristic
    slot_id = min(
      unassigned_slots,
      key=lambda s: len([
        w for w in problem.domain[s]
        if w not in problem.assignment.values()
      ])
    )

    # valid candidate words for the selected slot
    candidates = [
      word for word in problem.domain[slot_id]
      if word not in problem.assignment.values()
      and self.crossword_is_consistent(problem, slot_id, word)
    ]

    if not candidates:
      return None

    # score every candidate word based on the greedy heuristic
    scored_candidates = {}

    for word in candidates:
      scored_candidates[word] = self.crosssword_score_word(problem, slot_id, word)

    best_score = max(scored_candidates.values())
    best_words = [
      word for word, score in scored_candidates.items()
      if score == best_score
    ]

    # random tie-breaking among the best-scoring candidates
    chosen_word = random.choice(best_words)

    return slot_id, chosen_word
  

  # this will apply the solution to the crossword grid for ease of readability
  def apply_solution_to_grid(self, solution):
    cw = self.puzzle.crossword
  
    for slot_id, word in solution.items():
      slot = self.puzzle.variables[slot_id]
      cells = slot["cells"]
        
      for (row, col), letter in zip(cells, word):
        cw.set_cell_letter(row, col, letter)


  # functions for requirements decomposition problem
  def decomposition_score(self, problem, child_id, parent_id):
    child = problem.get_requirement(child_id)
    parent = problem.get_requirement(parent_id)

    child_words = problem.tokenize_text(child.req_text)
    parent_words = problem.tokenize_text(parent.req_text)

    overlap = len(child_words & parent_words)
    score = overlap * 2 # weighting the overlap more heavily

    if self.model is not None:
      try:
        score += max(
          0.0,
          self.model.wv.similarity(str(child_id), str(parent_id))
          )
      except KeyError:
        pass

    return score
  

  def _decomposition_get_move(self, problem):
    if self.model is None:
      self.initialize_embeddings(problem)

    unassigned = [
      variable
      for variable in problem.variables
      if len(problem.get_requirement(variable).parents) == 0
    ]

    if not unassigned:
      return None

    # mrv heuristic.  for optimization. will comment for now to make sure that we are purely using
    # greedy heuristic for parent selection.  this will be used to select the next child requirement to assign parents to.
    '''
    child_id = min(
      unassigned,
      key=lambda r:
        len(problem.legal_values(r))
    )
    '''

    child_id = random.choice(unassigned) # randomly selecting a child requirement to assign parents to.
    candidates = problem.legal_values(child_id)

    if not candidates:
      return None

    # greedy heuristic
    scores = {}
    for parent_id in candidates:
      scores[parent_id] = self.decomposition_score(problem, child_id, parent_id)

    # best value
    best_score = max(scores.values())

    # allow for some flexibility in parent selection, not just the absolute best
    # if the agent is assigning to many parents, this needs to be adjust to higher value
    threshold = best_score * 0.9

    chosen_parents = [
      parent_id
      for parent_id, score in scores.items()
      if score >= threshold
    ]

    return child_id, chosen_parents


  # this will apply the decomposition move to the specification requirements
  def apply_decomposition_move(self, problem, child_id, parent_ids):
    child = problem.get_requirement(child_id)

    for parent_id in parent_ids:
      parent = problem.get_requirement(parent_id)

      if child and parent:
        child.add_parent(parent)


  def solve(self):
    if self.spec is None:
      raise ValueError("A specification must be assigned before solving.")

    # building the csp
    self.spec.build_csp()

    assignment = {}

    while True:
      move = self._decomposition_get_move(self.spec)

      if move is None:
        break

      child_id, parent_ids = move

      self.apply_decomposition_move(self.spec, child_id, parent_ids)

      assignment[child_id] = set(parent_ids)

    return assignment


  def print_solution(self, assignment):
      print("\nRequirement Decomposition Solution:\n")
  
      for req_id, parent_ids in assignment.items():
        req = self.spec.get_requirement(req_id)
  
        if parent_ids is None:
          print(
            f"{req.req_id} "
            f"({req.req_level}) "
            f"-> ROOT"
          )
        else:
          parent_list = sorted(parent_ids)

          print(
            f"{req.req_id} ->"
            f" {', '.join(parent_list)}"
          )


'''
resources for understanding and using the Word2Vec model
- https://wiki.pathmind.com/word2vec
- https://www.youtube.com/watch?v=9Rd6sh-PmlY&t=2s
- https://towardsdatascience.com/word2vec-explained-49c52b4ccb71/
'''

# Word2Vec implementation
import gensim.downloader as api
import numpy as np
import re, os, gc, math

from collections import Counter
from matplotlib import text
from problems import STOP_WORDS

TOP_DOMAIN_SIZE = 20 # number of candidate words to consider for each clue

'''
class that implements a Word2Vec agent with base functionalities.
NOTES: word2vec is good at predicting semantics between two words, once trained. semantic matching.
'''
class Word2VecAgent:
  def __init__(self, puzzle):
    self.puzzle = puzzle

    print("Loading pre-trained Word2Vec model from Google News dataset...")
    self.model = self.load_model()
    self.clue_vectors = {} # store the clue vectors for each clue in the puzzle. variable -> clue vector

    # precompute clue embeddings
    self.compute_clue_vectors()

    # rank the CSP domains using word2vec similarity scores
    self.rank_domains()
    print("Word2Vec preprocessing complete.")

    del self.model # free up memory by deleting the model after pre-computation
    gc.collect() # force garbage collection to free up memory


  def __str__(self):
    return "Word2Vec Agent"


  # loading the pre-trained Word2Vec model from Google News dataset
  @staticmethod
  def load_model():
    model_folder = os.path.join(api.BASE_DIR, "word2vec-google-news-300")

    if os.path.exists(model_folder):
      print(f"Word2Vec model already exists at {model_folder}.")
    else:
      print("Downloading Word2Vec model from Google News dataset...")
      api.load("word2vec-google-news-300", return_path=True)

    return api.load("word2vec-google-news-300")


  # compute cosine similarity between two vectors
  @staticmethod
  def cosine_similarity(vec1, vec2):
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
      return 0.0

    return np.dot(vec1, vec2) / (norm1 * norm2)


  # computing the vector representation for each clue in the crossword puzzle using the Word2Vec model
  def compute_clue_vectors(self):
    print("Computing clue vectors...")

    for variable in self.puzzle.variables:
      clue = self.puzzle.get_clue(variable)
      self.clue_vectors[variable] = self.text_to_vector(clue)


  # this function will rank the domains for each slot in the crossword puzzle based on the clue vectors and the word embeddings from the Word2Vec model.
  def rank_domains(self):
    print("Ranking domains...")

    for variable in self.puzzle.variables:
      ranked_domain = self.rank_domain(variable)

      self.puzzle.set_domain(variable, ranked_domain)

      # for debugging and analysis, print the top candidates for each slot
      print(
        f"{variable} "
        f"({self.puzzle.get_length(variable)}) "
        f"-> {ranked_domain[:5]}"
      )

    print("Domain ranking complete.")


  # this function will rank the domain values for a given slot based on their similarity to the clue vector using cosine similarity.
  def rank_domain(self, variable):
    clue_vector = self.clue_vectors[variable]
    domain = self.puzzle.get_domain(variable)
    ranked = []

    for word in domain:
      word_vector = self.word_to_vector(word)

      if word_vector is None:
        score = -1.0
      else:
        score = self.cosine_similarity(clue_vector, word_vector)

      ranked.append((word, score))

    ranked.sort(key=lambda x: x[1], reverse=True)

    return ranked
      

  # this function to convert a clue into a vector representation using the Word2Vec model
  # returns the average vector of the words in the text, or a zero vector if none of the words are in the model's vocabulary.
  def text_to_vector(self, text):
    words = re.findall(r'\b\w+\b', text.lower())  # tokenize the text into words, ignoring punctuation and case

    vectors = [
      self.model[word]
      for word in words
      if word in self.model
    ]

    if not vectors:
      return np.zeros(self.model.vector_size)

    return np.mean(vectors, axis=0)


  # this function will convert a word into its vector representation using the Word2Vec model
  def word_to_vector(self, word):
    token = word.lower()

    if token in self.model:
      return self.model[token]

    return None


# a word2vec agent with CSP structure.
# this class will provide completion checking, consistency checking, domain ordering, and variable selection for the crossword puzzle.
class CSPAgent(Word2VecAgent):
  def is_complete(self, assignment):
    return len(assignment) == len(self.puzzle.variables)


  # checks if a word is consistent with the current assignment for a given variable (slot).
  def is_consistent(self, variable, word, assignment):
    required_length = (self.puzzle.get_length(variable))

    if len(word) != required_length:
      return False

    if word in assignment.values():
      return False

    for neighbor in self.puzzle.get_neighbors(variable):
      if neighbor not in assignment:
        continue

      i, j = self.puzzle.get_intersections(variable, neighbor)
      neighbor_word = assignment[neighbor]

      if word[i] != neighbor_word[j]:
        return False

    return True


  # this will order the domain values for a given slot based on their ranking.
  def order_domain_values(self, variable, domains):
    ranked = sorted(
      domains[variable],
      key=lambda item: item[1],
      reverse=True
    )

    return [word for word, score in ranked]


  # this will select the next unassigned variable (slot) based on the minimum remaining values (MRV) heuristic.
  # this will be the default ordering function
  def select_unassigned_variable_mrv(self, assignment, domains):
    unassigned = [
      variable
      for variable in self.puzzle.variables
      if variable not in assignment
    ]

    return min(
      unassigned,
      key=lambda variable:
      len(domains[variable])
    )


  # MRV with degree heuristic as a tie-breaker.  this will be used for the conflict-directed backjumping agent.
  def select_unassigned_variable_mrv_degree(self, assignment, domains):
    unassigned = [
      variable
      for variable in self.puzzle.variables
      if variable not in assignment
    ]

    return min(
      unassigned,
      key=lambda variable: (
        len(domains[variable]),
        -self.puzzle.get_degree(variable)
      )
    )


  # this will select the next unassigned variable (slot) based on the degree heuristic.
  def select_unassigned_variable_degree(self, assignment):
    unassigned = [
      variable
      for variable in self.puzzle.variables
      if variable not in assignment
    ]

    return max(
      unassigned,
      key=lambda variable: self.puzzle.get_degree(variable)
    )


  '''
  utility functions
  '''
  def apply_solution_to_grid(self, solution):
    crossword = self.puzzle.crossword
  
    for variable, word in solution.items():
      cells = self.puzzle.get_cells(variable)
        
      for (row, col), letter in zip(cells, word):
        crossword.set_cell_letter(row, col, letter)


  def print_solution(self, solution):
    grid = [row.copy() for row in self.puzzle.crossword.grid]

    for variable, word in solution.items():
      cells = self.puzzle.get_cells(variable)
      for (row, col), letter in zip(cells, word):
        grid[row][col] = letter

    print("\nAGENT's SOLUTION\n")
    for row in grid:
      print("".join(row))


# extention of the Word2VecAgent with backtracking search and forward checking to find a solution to the crossword puzzle.
class BacktrackingWithForwardCheckingAgent(CSPAgent):
  def __str__(self):
    return "Word2Vec Backtracking with Forward Checking Agent"


  def __init__(self, puzzle):
    super().__init__(puzzle)
    self.solution = None

    # for statistics
    self.nodes_expanded = 0
    self.backtracks = 0

  
  def solve(self):
    assignment = {}
    domains = {
      variable: list(self.puzzle.get_domain(variable))
      for variable in self.puzzle.variables
    }
        
    solution = self.backtrack(assignment, domains)
    
    if solution is not None:
      self.solution = solution
      self.apply_solution_to_grid(solution)

    # for debugging and analysis, print the statistics of the search process
    print(f"Nodes expanded: {self.nodes_expanded}")
    print(f"Backtracks: {self.backtracks}")
    
    return solution


  def forward_check(self, variable, word, assignment, domains):
    for neighbor in self.puzzle.get_neighbors(variable):

      # ignores already assignd neighbors
      if neighbor in assignment:
        continue

      # get crossing indeces for the current variable and its neighbor
      i, j = self.puzzle.get_intersections(variable, neighbor)

      # filter the domain of the neighbor based on the current assignment
      new_domain = []

      # check every value still available in the neighbor's domain
      # to see if it is consistent with the current assignment
      for candidate_word, score in domains[neighbor]:

        # all-different constraint
        if candidate_word in assignment.values():
          continue

        # crossing-letter constraint
        if candidate_word[j] == word[i]:
          new_domain.append((candidate_word, score))

      # replace neighbot's domain with the filtered domain
      domains[neighbor] = new_domain

      # domain wipe-out
      if len(new_domain) == 0:
        # debugging output
        print(
          f"Domain wipout: "
          f"{neighbor}"
        )
        return False

    return True


  # backtracking with forward checking
  # backtracking algorithm per figure 6.5 in the textbook (page 215).
  def backtrack(self, assignment, domains):
    if self.is_complete(assignment):
      return assignment

    self.nodes_expanded += 1

    if not assignment:
      # select the next unassigned variable using the degree heuristic
      variable = (self.select_unassigned_variable_degree(assignment))
    else:
      # select the next unassigned variable using the MRV heuristic
      variable = (self.select_unassigned_variable_mrv(assignment, domains))

    for word in self.order_domain_values(variable, domains):
      if self.is_consistent(variable, word, assignment):

        # for debugging
        print(f"Assigning {variable} -> {word}")
        assignment[variable] = word

        # save the current domains to restore later if needed
        saved_domains = {
          v: list(values)
          for v, values
          in domains.items()
        }

        if self.forward_check(variable, word, assignment, domains):
          result = self.backtrack(assignment, domains)
          
          if result:
            return result

        print(f"Backtracking on {variable}")

        assignment.pop(variable, None) # unassign the variable if no solution was found

        domains.clear()
        domains.update(saved_domains)

    self.backtracks += 1
    return None


# an agent with conflict-directed backjumping and no-good learning.
class CBJWithNoGoodLearningAgent(CSPAgent):
  def __str__(self):
    return "Word2Vec Conflict-Directed Backjumping with No-Good Learning Agent"


  def __init__(self, puzzle):
    super().__init__(puzzle)
    self.solution = None
    self.no_good = set()  # Store no-goods as frozensets for immutability
    self.conflict_sets = { # store conflicts for each slot
      variable: set()
      for variable in self.puzzle.variables
    }
    # adding statistics for comparison and analysis
    self.nodes_expanded = 0
    self.backjumps = 0
    self.no_good_hits = 0
    self.no_goods_learned = 0


  def solve(self):
    # reseting the statistics for each run
    self.nodes_expanded = 0
    self.backjumps = 0
    self.no_good_hits = 0
    self.no_goods_learned = 0
    self.no_good.clear()
    self.conflict_sets = {
      variable: set()
      for variable in self.puzzle.variables
    }

    # initializing the assignment and domains for the crossword puzzle
    assignment = {}
    domains = {
      variable: list(self.puzzle.get_domain(variable))
      for variable in self.puzzle.variables
    }

    solution, _ = self.conflict_directed_backjumping(assignment, domains)

    if solution is not None:
      self.solution = solution
      self.apply_solution_to_grid(solution)

    # for debugging and analysis, print the statistics of the search process
    print(f"Nodes expanded: {self.nodes_expanded}")
    print(f"Backjumps: {self.backjumps}")
    print(f"No-good hits: {self.no_good_hits}")
    print(f"No-goods learned: {self.no_goods_learned}")
    
    return solution


  # Check if the current assignment violates any no-good
  def violates_no_good(self, assignment):
    current = frozenset(assignment.items())

    for no_good in self.no_good:
      if no_good.issubset(current):
        self.no_good_hits += 1
        return True

    return False


  # checks if the assignment is consistent with the current slot and word, considering the no-goods learned so far.
  def consistency_conflict(self, variable, word, assignment):
    conflicts = set()

    # all-different constraint: check if the word is already assigned to another slot
    for assigned_variable, assigned_word in assignment.items():
      if word == assigned_word:
        conflicts.add(assigned_variable)

    # intersection constraint: check if the word is consistent with the assigned neighboring slots
    for neighbor in self.puzzle.get_neighbors(variable):
      if neighbor not in assignment:
        continue

      # get the crossing indices for the current variable and its neighbor
      i, j = self.puzzle.get_intersections(variable, neighbor)
      neighbor_word = assignment[neighbor]

      # check if the current word is consistent with the neighbor's assigned word
      if word[i] != neighbor_word[j]:
        conflicts.add(neighbor)

    return len(conflicts) == 0, conflicts

  
  # this will order the domain values for a given slot based on their ranking and the score cache.
  def order_domain_values_cbj(self, variable, domains):
    ranked = sorted(
      domains[variable],
      key=lambda item: item[1],
      reverse=True
    )

    return [word for word, score in ranked]


  # implementing conflict-directed backjumping with no-good learning
  # nogood learning is based on Constraint Porcessing by Rina Dechter, 2003.
  def conflict_directed_backjumping(self, assignment, domains):
    # if the assignment is complete, return it
    if self.is_complete(assignment):
      return dict(assignment), None

    self.nodes_expanded += 1 # increment the nodes expanded counter

    # select the next unassigned variable
    variable = self.select_unassigned_variable_mrv_degree(assignment, domains)

    self.conflict_sets[variable] = set()

    # for each value in the domain of the selected variable,
    # check if it is consistent with the current assignment and does not violate any no-good.
    # this is important. the no-good learning will help to prune the search space and avoid exploring paths that are known to be inconsistent.
    for word in self.order_domain_values_cbj(variable, domains):
      consistent, culprits = self.consistency_conflict(variable, word, assignment)

      if not consistent:
        self.conflict_sets[variable].update(culprits)

        if any(c in assignment for c in culprits):

          learned_no_good = frozenset(
            [
              (var, assignment[var])
              for var in self.conflict_sets[variable]
              if var in assignment
            ]
            + [(variable, word)]
          )
          if learned_no_good and learned_no_good not in self.no_good: # store the learned no-good only if it is not empty
            self.no_good.add(learned_no_good)
            self.no_goods_learned += 1

        continue

      assignment[variable] = word

      # check for no-good violation
      if self.violates_no_good(assignment):
        assignment.pop(variable, None)
        continue

      result, conflict_set = self.conflict_directed_backjumping(assignment, domains)

      if result is not None:
        return result, None

      if conflict_set is not None:
        # if the current variable is not in the conflict set, it means that the conflict is not related to the current variable, and we can backjump to the most recent variable in the conflict set.
        if variable not in conflict_set:
          self.backjumps += 1 # increment the backjumps counter

          assignment.pop(variable, None)

          return None, conflict_set

        conflict_set.discard(variable)
        self.conflict_sets[variable].update(conflict_set)

      assignment.pop(variable, None)

    # if we reach here, it means that we have explored all the values in the domain of the current slot and none of them led to a solution.
    # we will learn a new no-good based on the conflict set of the current slot and backjump to the most recent variable in the conflict set.
    learned_no_good = frozenset([
      (var, assignment[var])
      for var in self.conflict_sets[variable]
      if var in assignment
    ])

    if learned_no_good: # store the learned no-good only if it is not empty
      if learned_no_good not in self.no_good:
        self.no_good.add(learned_no_good)
        self.no_goods_learned += 1

    return None, set(self.conflict_sets[variable])


'''
Implementation of the Information Retrieval agent
'''
class TFIDFAgent():
  def __str__(self):
    return "TF-IDF Agent"


  def __init__(self, puzzle):
    self.puzzle = puzzle

    self.word_documents = {}
    self.word_vectors = {}

    self.documents = {}
    self.idf = {}

    self.clue_vectors = {}

    self.build_corpus()
    self.build_word_documents()
    self.compute_idf()
    self.compute_vectors()
    self.rank_domains()


  # since this cannot use external libraties to build the documents. instead, we will use the
  # clues and the word bank to build the corpus for the TF-IDF model.
  def build_corpus(self):
    self.documents = {}

    for variable in self.puzzle.variables:
      clue = self.puzzle.get_clue(variable)
      self.documents[variable] = self.tokenize(clue)


  # this will build the documents for each word in the word bank.  each document will be a single word, since the word bank is a list of words.
  def build_word_documents(self):
    self.word_documents = {}

    for word in self.puzzle.crossword.get_word_bank():
      tokens = []

      # using character trigrams to build the document for each word.  this will help to capture the character-level features of the words, which is important for the crossword puzzle.
      for i in range(len(word) - 2):
        tokens.append(word[i:i+3].lower())

      self.word_documents[word] = tokens


  def tokenize(self, text):
    return re.findall(r'\b\w+\b', text.lower())


  def compute_idf(self):
    self.idf = {}
    all_docs = (
      list(self.documents.values()) + list(self.word_documents.values())
    )

    N = len(all_docs)
    vocabulary = set()

    for doc in all_docs:
      vocabulary.update(doc)

    for term in vocabulary:
      df = sum(1 for doc in all_docs if term in doc)
      self.idf[term] = math.log(N / (1 + df))


  def compute_tf(self, terms):
    if not terms:
      return {}

    counts = Counter(terms)
    total_terms = len(terms)
    tf = {}

    for term, freq in counts.items():
      tf[term] = freq / total_terms

    return tf


  def create_tfidf_vector(self, tokens):
    tf = self.compute_tf(tokens)
    vector = {}

    for term, tf_value in tf.items():
      vector[term] = tf_value * self.idf.get(term, 0)

    return vector


  # this will compute the TF-IDF vector representation for each clue in the crossword puzzle.
  def compute_vectors(self):
    for variable, tokens in self.documents.items():
      self.clue_vectors[variable] = self.create_tfidf_vector(tokens)

    for word, tokens in self.word_documents.items():
      self.word_vectors[word] = self.create_tfidf_vector(tokens)


  # this will rank the domain values for each slot in the crossword puzzle based on their similarity to the clue vector using cosine similarity.
  def cosine_similarity(self, vec1, vec2):
    terms = (set(vec1.keys()) | set(vec2.keys()))
    dot_product = sum(vec1.get(term, 0) * vec2.get(term, 0) for term in terms)
    norm1 = math.sqrt(sum(value ** 2 for value in vec1.values()))
    norm2 = math.sqrt(sum(value ** 2 for value in vec2.values()))

    if not norm1 or not norm2:
      return 0.0
    else:
      return dot_product / (norm1 * norm2)


  # this will rank the domain values for a given slot based on their similarity to the clue vector using cosine similarity.
  def rank_domain(self, variable):
    clue_vector = self.clue_vectors.get(variable, {})
    ranked = []

    for value in self.puzzle.get_domain(variable):
      if isinstance(value, tuple):
        word = value[0]
      else:
        word = value

      word_vector = self.word_vectors.get(word, {})
      score = self.cosine_similarity(clue_vector, word_vector)
      ranked.append((word, score))

    ranked.sort(key=lambda item: item[1], reverse=True)

    return ranked

  # this will rank the domains for each slot in the crossword puzzle using the TF-IDF model.
  def rank_domains(self):
    for variable in self.puzzle.variables:
      ranked_domain = self.rank_domain(variable)
      self.puzzle.set_domain(variable, ranked_domain)

      # for debugging and analysis, print the top candidates for each slot
      print(
        f"{variable} "
        f"({self.puzzle.get_length(variable)}) "
        f"-> {ranked_domain[:5]}"
      )


  def order_domain_values(self, variable, domains):
    ranked = sorted(
      domains[variable],
      key=lambda item: item[1],
      reverse=True
    )

    return [word for word, score in ranked]


  '''
  utility functions. copied from CSPAgent for consistency and completeness checking, as well as domain ordering and variable selection.
  '''
  def apply_solution_to_grid(self, solution):
    crossword = self.puzzle.crossword
  
    for variable, word in solution.items():
      cells = self.puzzle.get_cells(variable)
        
      for (row, col), letter in zip(cells, word):
        crossword.set_cell_letter(row, col, letter)


  def print_solution(self, solution):
    grid = [row.copy() for row in self.puzzle.crossword.grid]

    for variable, word in solution.items():
      cells = self.puzzle.get_cells(variable)
      for (row, col), letter in zip(cells, word):
        grid[row][col] = letter

    print("\nAGENT's SOLUTION\n")
    for row in grid:
      print("".join(row))


class TFIDFCSPAgent(TFIDFAgent):
  def is_complete(self, assignment):
    return len(assignment) == len(self.puzzle.variables)


  def is_consistent(self, variable, word, assignment):
    required_length = (self.puzzle.get_length(variable))

    if len(word) != required_length:
      return False

    if word in assignment.values():
      return False

    for neighbor in self.puzzle.get_neighbors(variable):
      if neighbor not in assignment:
        continue

      i, j = self.puzzle.get_intersections(variable, neighbor)
      neighbor_word = assignment[neighbor]

      if word[i] != neighbor_word[j]:
        return False

    return True


class TFIDF_VSM_CosineSimilarityAgent(TFIDFCSPAgent):
  def __str__(self):
    return "TF-IDF VSM Cosine Similarity Agent"


  def __init__(self, puzzle):
    super().__init__(puzzle)
    self.solution = None
    self.vsm = {
      "clue_vectors": self.clue_vectors,
      "word_vectors": self.word_vectors
    }

    # for statistics
    self.nodes_expanded = 0
    self.backtracks = 0


  def select_unassigned_variable_mrv(self, assignment, domains):
    unassigned = [
      variable
      for variable in self.puzzle.variables
      if variable not in assignment
    ]

    return min(
      unassigned,
      key=lambda variable:
      len(domains[variable])
    )


  def solve(self):
    assignment = {}
    domains = {
      variable: list(self.puzzle.get_domain(variable))
      for variable in self.puzzle.variables
    }
        
    while not self.is_complete(assignment):
      self.nodes_expanded += 1
      variable = self.select_unassigned_variable_mrv(assignment, domains)

      assigned = False

      # debug
      print(f"Selecting: {variable}")

      for word in self.order_domain_values(variable, domains):
        print(f"Trying {variable} -> {word}")

        if self.is_consistent(variable, word, assignment):
          assignment[variable] = word
          assigned = True
          break
        
        if not assigned:
          self.backtracks += 1

          # for debugging and analysis, print the statistics of the search process
          print(f"Nodes expanded: {self.nodes_expanded}")
          print(f"Backtracks: {self.backtracks}")

          return None

    self.solution = assignment
    self.apply_solution_to_grid(assignment)
    self.print_solution(assignment)

    # for debugging and analysis, print the statistics of the search process
    print(f"Nodes expanded: {self.nodes_expanded}")
    print(f"Backtracks: {self.backtracks}")

    return assignment
  


'''
requirements decomposition agents
will leverage the same architecture as the Word2VecAgent, but will be adapted to handle the requirements decomposition problem.
'''
class RequirementsWord2VecAgent(Word2VecAgent):
  def __str__(self):
    return "Requirements Word2Vec Agent"


  def __init__(self, spec):
    self.spec = spec

    print("Loading pre-trained Word2Vec model from Google News dataset...")
    self.model = self.load_model()

    self.spec.build_csp() # build the CSP for the requirements decomposition problem
    self.compute_requirement_vectors()
    self.rank_domains()

    del self.model # free up memory by deleting the model after pre-computation
    gc.collect() # force garbage collection to free up memory


  # this will compute the vector representation for each requirement in the specification using the Word2Vec model.
  def compute_requirement_vectors(self):
    print("Computing requirement vectors...")

    for req in self.spec.requirements.values():
      req.embedding = self.text_to_vector(req.get_requirement_text())


  # this function will convert a requirement's text into a vector representation using the Word2Vec model
  def text_to_vector(self, text):
    words = re.findall(r'\b\w+\b', text.lower())  # tokenize the text into words, ignoring punctuation and case

    vectors = [
      self.model[word]
      for word in words
      if word in self.model
    ]

    if not vectors:
      return np.zeros(self.model.vector_size)

    return np.mean(vectors, axis=0)
  

  # this will rank the domain values for each requirement based on their similarity to the requirement vector using cosine similarity.
  def rank_domains(self):
    for variable in self.spec.variables:
      ranked_domain = (self.rank_domain(variable))

      self.spec.set_domain(variable, ranked_domain)


  def rank_domain(self, variable):
    child_req = (self.spec.get_requirement(variable))
    child_vector = (child_req.embedding)
    ranked = []

    for parent_id in self.spec.get_domain(variable):
      parent = (self.spec.get_requirement(parent_id))

      if parent.embedding is None:
        score = -1.0
      else:
        score = self.cosine_similarity(child_vector, parent.embedding)
      
      ranked.append((parent_id, score))

    ranked.sort(key=lambda item: item[1], reverse=True)

    return ranked


# reusing the same architecture as the CSPAgent for the requirements decomposition problem.
class RequirementsCSPAgent(RequirementsWord2VecAgent):
  def is_complete(self, assignment):
    return len(assignment) == len(self.spec.variables)


  # this will check if the candidate parent requirement is consistent with the already assigned parents for the child requirement.
  def creates_cycle(self, child_id, parent_id, assignment):
    current = parent_id

    while current in assignment:
      if current == child_id:
        return True

      current = assignment[current]

    return False


  # this will check if the candidate parent requirement is consistent
  # with the already assigned parents for the child requirement.
  def is_consistent(self, child_id, parent_id, assignment):
    if not self.spec.constraint_no_self(child_id, parent_id):
      return False

    if not self.spec.constraint_level(child_id, parent_id):
      return False

    if self.creates_cycle(child_id, parent_id, assignment):
      return False

    return True


  def order_domain_values(self, variable, domains):
    ranked = sorted(
      domains[variable],
      key=lambda item: item[1],
      reverse=True
    )

    return [parent for parent, score in ranked]


  # this will select the next unassigned variable (child requirement) based on the minimum remaining values (MRV) heuristic.
  def initialize_search_statistics(self):
    self.nodes_expanded = 0

    if hasattr(self, "backtracks"):
      self.backtracks = 0

    if hasattr(self, "backjumps"):
      self.backjumps = 0

    if hasattr(self, "no_good_hits"):
      self.no_good_hits = 0

    if hasattr(self, "no_goods_learned"):
      self.no_goods_learned = 0


  # this will select the next unassigned variable (child requirement) based on the minimum remaining values (MRV) heuristic.
  def select_unassigned_variable_mrv_degree(self, assignment, domains):
    return min(
      [
        variable
        for variable in self.spec.variables
        if variable not in assignment
      ],
      key=lambda r: len(domains[r])
    )


  '''
  utility functions
  '''
  def print_solution(self, solution):
    print("\nRequirement Decomposition Solution:\n")

    for child_id in sorted(solution):
      parent_id = solution[child_id]
      print(
        f"{child_id} -> {parent_id}"
      )

  
  # this will predict the top k parent requirements for a given child requirement based on the ranking of the domain values.
  def predict_top_k_parents(self, child_id, k=5):
    ranked_domain = self.spec.get_domain(child_id)

    return [parent_id for parent_id, score in ranked_domain[:k]]


  # this will predict the top k parent requirements for all child requirements in the specification.
  def predict_decomposition(self, k=5):
    predictions = {}

    for variable in self.spec.variables:
      predictions[variable] = self.predict_top_k_parents(variable, k)

    return predictions


  # this will evaluate the overlap between the predicted parent requirements and the expected parent requirements for each child requirement in the specification.
  def evaluate_overlap(self, predicted, expected):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for req_id in expected:
      actual = set(expected[req_id])
      pred = set(predicted.get(req_id, []))

      tp = len(pred & actual)
      fp = len(pred - actual)
      fn = len(actual - pred)

      total_tp += tp
      total_fp += fp
      total_fn += fn

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1_score


# reusing the same architecture as the BacktrackingWithForwardCheckingAgent for the requirements decomposition problem.
class RequirementsBacktrackingWithForwardCheckingAgent(RequirementsCSPAgent):
  def __str__(self):
    return "Requirements Backtracking with Forward Checking Agent"


  def __init__(self, spec):
    super().__init__(spec)
    self.solution = None

    # for statistics
    self.backtracks = 0
    self.initialize_search_statistics()

  # this will perform forward checking for the requirements decomposition problem.
  def forward_check(self, child_id, parent_id, assignment, domains):
    for variable in self.spec.variables:
      if variable in assignment:
        continue

      filtered_domain = []

      for candidate_parent_id, score in domains[variable]:
        if self.is_consistent(variable, candidate_parent_id, assignment):
          filtered_domain.append((candidate_parent_id, score))

      if not filtered_domain:
        return False

      domains[variable] = filtered_domain

    return True


  def backtrack(self, assignment, domains):
    # goal test: if the assignment is complete, return it
    if self.is_complete(assignment):
      return dict(assignment)

    self.nodes_expanded += 1

    # mrv heuristic: select the next unassigned variable (child requirement) with the fewest legal values in its domain
    child_id = self.select_unassigned_variable_mrv_degree(assignment, domains)

    # try parent requirements for the selected child requirement in order of their ranking
    for parent_id in self.order_domain_values(child_id, domains):
      if not self.is_consistent(child_id, parent_id, assignment):
        continue

      assignment[child_id] = parent_id

      # save the current domains to restore later if needed
      saved_domains = {
        v: list(values)
        for v, values
        in domains.items()
      }

      # forward checking: prune the domains of unassigned child requirements based on the current assignment
      if self.forward_check(child_id, parent_id, assignment, domains):
        result = self.backtrack(assignment, domains)

        if result is not None:
          return result


      # restore the domains if no solution was found with the current assignment
      assignment.pop(child_id, None)
      domains.clear()
      domains.update(saved_domains)

    self.backtracks += 1
    return None


  def solve(self):
    self.initialize_search_statistics()
    assignment = {}

    domains = {
      variable: list(self.spec.get_domain(variable))
      for variable in self.spec.variables
    }

    solution = self.backtrack(assignment, domains)
    self.solution = solution

    print(f"Nodes expanded: {self.nodes_expanded}")
    print(f"Backtracks: {self.backtracks}")

    return solution


# reusing the same architecture as the CBJWithNoGoodLearningAgent for the requirements decomposition problem.
class RequirementsCBJWithNoGoodLearningAgent(RequirementsCSPAgent):
  def __str__(self):
    return "Requirements Conflict-Directed Backjumping with No-Good Learning Agent"


  def __init__(self, spec):
    super().__init__(spec)
    self.solution = None
    self.no_good = set()  # Store no-goods as frozensets for immutability
    self.conflict_sets = { # store conflicts for each requirement
      variable: set()
      for variable in self.spec.variables
    }
    # adding statistics for comparison and analysis
    self.nodes_expanded = 0
    self.backjumps = 0
    self.no_good_hits = 0
    self.no_goods_learned = 0


  # this will check if the assignment is consistent with the current child requirement and candidate parent requirement, considering the no-goods learned so far.
  def consistency_conflict(self, child_id, parent_id, assignment):
    conflicts = set()

    if not self.spec.constraint_no_self(child_id, parent_id):
      conflicts.add(child_id)

    if not self.spec.constraint_level(child_id, parent_id):
      conflicts.add(child_id)

    if self.creates_cycle(child_id, parent_id, assignment):
      current = parent_id

      while current in assignment:
        conflicts.add(current)
        current = assignment[current]

      conflicts.add(child_id)

    return len(conflicts) == 0, conflicts


  def violates_no_good(self, assignment):
    assignment_set = frozenset(assignment.items())

    for no_good in self.no_good:
      if no_good.issubset(assignment_set):
        self.no_good_hits += 1
        return True

    return False


  def solve(self):
    # reseting the statistics for each run
    self.initialize_search_statistics()
    self.no_good.clear()
    self.conflict_sets = {
      variable: set()
      for variable in self.spec.variables
    }

    # initializing the assignment and domains for the requirements decomposition problem
    assignment = {}
    domains = {
      variable: list(self.spec.get_domain(variable))
      for variable in self.spec.variables
    }

    solution, _ = self.conflict_directed_backjumping(assignment, domains)

    if solution is not None:
      self.solution = solution

    # for debugging and analysis, print the statistics of the search process
    print(f"Nodes expanded: {self.nodes_expanded}")
    print(f"Backjumps: {self.backjumps}")
    print(f"No-good hits: {self.no_good_hits}")
    print(f"No-goods learned: {self.no_goods_learned}")

    return solution


  def conflict_directed_backjumping(self, assignment, domains):
    # if the assignment is complete, return it
    if self.is_complete(assignment):
      return dict(assignment), None

    self.nodes_expanded += 1 # increment the nodes expanded counter

    # select the next unassigned variable
    variable = self.select_unassigned_variable_mrv_degree(assignment, domains)

    self.conflict_sets[variable] = set()

    # for each value in the domain of the selected variable,
    # check if it is consistent with the current assignment and does not violate any no-good.
    for parent_id in self.order_domain_values(variable, domains):
      consistent, culprits = self.consistency_conflict(variable, parent_id, assignment)

      if not consistent:
        self.conflict_sets[variable].update(culprits)

        if any(c in assignment for c in culprits):

          learned_no_good = frozenset(
            [
              (var, assignment[var])
              for var in self.conflict_sets[variable]
              if var in assignment
            ]
            + [(variable, parent_id)]
          )
          if learned_no_good and learned_no_good not in self.no_good: # store the learned no-good only if it is not empty
            self.no_good.add(learned_no_good)
            self.no_goods_learned += 1

        continue

      assignment[variable] = parent_id

      # check for no-good violation
      if self.violates_no_good(assignment):
        assignment.pop(variable, None)
        continue

      result, conflict_set = self.conflict_directed_backjumping(assignment, domains)

      if result is not None:
        return result, None

      if conflict_set is not None:
        # if the current variable is not in the conflict set, it means that the conflict is not related to the current variable, and we can backjump to the most recent variable in the conflict set.
        if variable not in conflict_set:
          self.backjumps += 1 # increment the backjumps counter

          assignment.pop(variable, None)

          assigned_conflicts = {
            var
            for var in conflict_set
            if var in assignment
          }

          return None, assigned_conflicts

        # if the current variable is in the conflict set, we will update its conflict set with the new conflicts and continue exploring other values in its domain.
        if conflict_set is not None:
          conflict_set.discard(variable)
          self.conflict_sets[variable].update(conflict_set)

      assignment.pop(variable, None)

    # if we reach here, it means that we have explored all the values in the domain of the current slot and none of them led to a solution.
    # we will learn a new no-good based on the conflict set of the current slot and backjump to the most recent variable in the conflict set.
    learned_no_good = frozenset([
      (var, assignment[var])
      for var in self.conflict_sets[variable]
      if var in assignment
    ])
    if learned_no_good and learned_no_good not in self.no_good:
      self.no_good.add(learned_no_good)
      self.no_goods_learned += 1

    return None, self.conflict_sets[variable]


# tf-idf for requirements decomposition agent
class RequirementsTFIDFAgent():
  def __str__(self):
    return "Requirements TF-IDF Agent"


  def __init__(self, spec):
    self.spec = spec

    self.documents = {}
    self.idf = {}
    self.requirement_vectors = {}
    self.build_corpus()
    self.compute_idf()
    self.compute_vectors()


  def tokenize(self, text):
    words = re.findall(r'\b\w+\b', text.lower())

    return [word for word in words if word not in STOP_WORDS]


  def build_corpus(self):
    self.documents = {}

    for requirement in (self.spec.requirements.values()):
      self.documents[requirement.req_id] = self.tokenize(requirement.get_requirement_text())


  def compute_idf(self):
    self.idf = {}
    all_docs = list(self.documents.values())
    N = len(all_docs)
    vocabulary = set()

    for doc in all_docs:
      vocabulary.update(doc)

    for term in vocabulary:
      df = sum(1 for doc in all_docs if term in doc)
      self.idf[term] = (
        math.log((N + 1) / (1 + df)) + 1 # smoothing to avoid division by zero and to ensure that terms that appear in all documents do not get an IDF of zero
      )


  def compute_tf(self, terms):
    if not terms:
      return {}

    counts = Counter(terms)
    total_terms = len(terms)
    tf = {}

    for term, freq in counts.items():
      tf[term] = freq / total_terms

    return tf


  def create_tfidf_vector(self, tokens):
    tf = self.compute_tf(tokens)
    vector = {}

    for term, tf_value in tf.items():
      vector[term] = tf_value * self.idf.get(term, 0)

    return vector


  def compute_vectors(self):
    for requirement_id, tokens in self.documents.items():
      self.requirement_vectors[requirement_id] = self.create_tfidf_vector(tokens)


  def cosine_similarity(self, vec1, vec2):
    terms = (set(vec1.keys()) | set(vec2.keys()))
    dot_product = sum(vec1.get(term, 0) * vec2.get(term, 0) for term in terms)
    norm1 = math.sqrt(sum(value ** 2 for value in vec1.values()))
    norm2 = math.sqrt(sum(value ** 2 for value in vec2.values()))

    if not norm1 or not norm2:
      return 0.0
    else:
      return dot_product / (norm1 * norm2)


  # this will rank the candidate parent requirements for a given child requirement based on their similarity to the child requirement vector using cosine similarity.
  def rank_parent_candidates(self, requirement):
    child_vector = self.requirement_vectors.get(requirement.req_id, {})
    ranked = []
    candidates = (requirement.get_parent_candidates(self.spec))
    for parent in candidates:
      if parent is None:
        continue

      parent_vector = (self.requirement_vectors.get(parent.req_id, {}))
      score = self.cosine_similarity(child_vector, parent_vector)
      ranked.append((parent, score))

    ranked.sort(key=lambda item: item[1], reverse=True)

    return ranked


  def decompose(self):
    for requirement in self.spec.requirements.values():
      candidates = self.rank_parent_candidates(requirement)

      if not candidates:
        print(f"No candidates found for requirement {requirement.req_id}. Skipping...")
        continue

      # highest-ranked parent requirement is selected as the parent for the current child requirement
      parent, score = candidates[0]

      print(f"Assigning parent {parent.req_id} to child {requirement.req_id} with score {score:.4f}")

      requirement.add_parent(parent)
      