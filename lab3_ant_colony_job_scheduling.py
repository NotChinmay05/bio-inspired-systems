
import random

n = int(input("Enter the number of jobs: "))
processing_time = []

for i in range(n):
    t = float(input(f"Enter processing time for Job {i + 1}: "))
    processing_time.append(t)

ants = int(input("Enter number of ants: "))
iterations = int(input("Enter number of iterations: "))

alpha = 1.0       # Pheromone importance
beta = 2.0        # Heuristic importance
evaporation = 0.5 # Pheromone evaporation rate
Q = 100           # Pheromone deposit factor

pheromone = [[1.0] * n for _ in range(n)]

best_sequence = []
best_cost = float("inf")

def calculate_cost(sequence):
    total_time = 0
    total_completion = 0

    for job in sequence:
        total_time += processing_time[job]
        total_completion += total_time

    return total_completion

# Ant Colony Optimization
for iteration in range(iterations):
    all_sequences = []
    all_costs = []

    for ant in range(ants):
        unvisited = list(range(n))
        sequence = []

        # Choose the first job randomly
        current = random.choice(unvisited)
        sequence.append(current)
        unvisited.remove(current)

        # Build a complete job sequence
        while unvisited:
            probabilities = []

            for job in unvisited:
                tau = pheromone[current][job] ** alpha
                eta = (1 / processing_time[job]) ** beta
                probabilities.append(tau * eta)

            total = sum(probabilities)
            probabilities = [p / total for p in probabilities]

            next_job = random.choices(
                unvisited, weights=probabilities, k=1
            )[0]

            sequence.append(next_job)
            unvisited.remove(next_job)
            current = next_job

        cost = calculate_cost(sequence)
        all_sequences.append(sequence)
        all_costs.append(cost)

        if cost < best_cost:
            best_cost = cost
            best_sequence = sequence.copy()

    for i in range(n):
        for j in range(n):
            pheromone[i][j] *= (1 - evaporation)

    for sequence, cost in zip(all_sequences, all_costs):
        deposit = Q / cost

        for i in range(len(sequence) - 1):
            a = sequence[i]
            b = sequence[i + 1]
            pheromone[a][b] += deposit
            pheromone[b][a] += deposit

print("\nBest Job Sequence:")
print(" -> ".join(f"Job {job + 1}" for job in best_sequence))
