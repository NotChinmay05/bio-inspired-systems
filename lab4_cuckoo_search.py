import math
import numpy as np

n_assets = int(input("Enter number of assets: "))

print("Enter expected returns for each asset:", end=" ")
returns = np.array(list(map(float, input().split())))

print(f"\nEnter the {n_assets}x{n_assets} covariance matrix row by row:")
cov_matrix = []
for i in range(n_assets):
    row = list(map(float, input(f"Asset {i+1}: ").split()))
    cov_matrix.append(row)
cov_matrix = np.array(cov_matrix)

print()
risk_aversion = float(input("Enter risk aversion factor: "))
n_nests = int(input("Enter number of nests: "))
max_iter = int(input("Enter maximum iterations: "))

pa = 0.25


def normalize_weights(weights):
    weights = np.maximum(weights, 0)
    if np.sum(weights) == 0:
        weights = np.ones(len(weights))
    return weights / np.sum(weights)


def evaluate_fitness(weights):
    port_return = np.dot(weights, returns)
    port_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    return port_return - risk_aversion * port_variance


def levy_flight(dim, beta=1.5):
    sigma = (
        math.gamma(1 + beta)
        * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
    ) ** (1 / beta)
    u = np.random.normal(0, sigma, dim)
    v = np.random.normal(0, 1, dim)
    step = u / (np.abs(v) ** (1 / beta))
    return 0.01 * step


def cuckoo_search():
    nests = np.array(
        [normalize_weights(np.random.rand(n_assets)) for _ in range(n_nests)]
    )

    fitness = np.array([evaluate_fitness(nest) for nest in nests])

    best_idx = np.argmax(fitness)
    best_nest = nests[best_idx].copy()
    best_fitness = fitness[best_idx]

    for _ in range(max_iter):
        cuckoo_idx = np.random.randint(0, n_nests)
        new_solution = nests[cuckoo_idx] + levy_flight(n_assets) * (
            nests[cuckoo_idx] - best_nest
        )
        new_solution = normalize_weights(new_solution)
        new_fitness = evaluate_fitness(new_solution)

        rand_idx = np.random.randint(0, n_nests)

        if new_fitness > fitness[rand_idx]:
            nests[rand_idx] = new_solution
            fitness[rand_idx] = new_fitness

        n_abandon = int(pa * n_nests)
        worst_indices = np.argsort(fitness)[:n_abandon]

        for idx in worst_indices:
            nests[idx] = normalize_weights(np.random.rand(n_assets))
            fitness[idx] = evaluate_fitness(nests[idx])

        current_best_idx = np.argmax(fitness)
        if fitness[current_best_idx] > best_fitness:
            best_fitness = fitness[current_best_idx]
            best_nest = nests[current_best_idx].copy()

    return best_nest, best_fitness


optimal_weights, optimal_fitness = cuckoo_search()

print("\nOptimal Portfolio Solution")
for i, w in enumerate(optimal_weights):
    print(f"Asset {i+1} Weight: {w:.4f} ({w*100:.2f}%)")

opt_return = np.dot(optimal_weights, returns)
opt_risk = np.sqrt(np.dot(optimal_weights.T, np.dot(cov_matrix, optimal_weights)))

print(f"Expected Portfolio Return: {opt_return:.4f}")
print(f"Portfolio Risk (Std Dev):  {opt_risk:.4f}")
