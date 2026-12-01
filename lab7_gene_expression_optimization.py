import random

def express_sequence(sequence, x):
    weight, bias = sequence
    return weight * x + bias

def evaluate_fitness(sequence, historical_prices):
    total_error = 0
    for day, actual_price in enumerate(historical_prices):
        predicted_price = express_sequence(sequence, day)
        total_error += (actual_price - predicted_price) ** 2
    mse = total_error / len(historical_prices)
    return 1 / (1 + mse)

def crossover(parent1, parent2):
    return [parent1[0], parent2[1]]

def mutate(sequence, mutation_rate=0.2):
    new_seq = sequence[:]
    if random.random() < mutation_rate:
        new_seq[0] += random.uniform(-0.5, 0.5)
    if random.random() < mutation_rate:
        new_seq[1] += random.uniform(-2.0, 2.0)
    return new_seq

def gene_expression_optimisation(historical_prices, pop_size=20, generations=100):
    population = [
        [random.uniform(-5, 5), random.uniform(min(historical_prices), max(historical_prices))]
        for _ in range(pop_size)
    ]
    next_day_index = len(historical_prices)

    for gen in range(1, generations + 1):
        scored_population = [
            (evaluate_fitness(seq, historical_prices), seq) for seq in population
        ]
        
        scored_population.sort(key=lambda x: x[0], reverse=True)
        
        if gen % 25 == 0:
            current_best_seq = scored_population[0][1]
            current_best_sol = express_sequence(current_best_seq, next_day_index)
            print(f"Iteration {gen}: Best Solution = ${current_best_sol:.2f}")

        top_half = [seq for _, seq in scored_population[:pop_size // 2]] 

        next_generation = top_half[:]
        while len(next_generation) < pop_size:
            p1, p2 = random.sample(top_half, 2)
            child = crossover(p1, p2)
            child = mutate(child)
            next_generation.append(child)

        population = next_generation

    best_sequence = max(population, key=lambda seq: evaluate_fitness(seq, historical_prices))
    best_solution = express_sequence(best_sequence, next_day_index)

    return best_solution, best_sequence

if __name__ == "__main__":
    user_input = input("Enter past daily stock prices (separated by spaces): ")
    prices = [float(p) for p in user_input.split()]

    print()
    forecasted_price, best_genes = gene_expression_optimisation(prices)

    print(f"\nFinal Forecasted Next-Day Stock Price (Best Solution): ${forecasted_price:.2f}")
