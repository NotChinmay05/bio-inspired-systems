import random

num_cities = int(input("Enter number of cities: "))

print("Enter the distance matrix:")

distance = []

for i in range(num_cities):
    row = list(map(int, input(f"Row {i + 1}: ").split()))
    distance.append(row)


POP_SIZE = 10
GENERATIONS = 10
MUTATION_RATE = 0.1


def route_distance(route):
    total = 0

    for i in range(num_cities):
        current = route[i]
        next_city = route[(i + 1) % num_cities]

        total += distance[current][next_city]

    return total


def create_population():
    population = []

    for _ in range(POP_SIZE):
        route = list(range(num_cities))
        random.shuffle(route)
        population.append(route)

    return population


def select_parent(population):
    population.sort(key=route_distance)

    # Select randomly from better half
    return random.choice(population[:POP_SIZE // 2])


def crossover(parent1, parent2):

    size = len(parent1)

    start, end = sorted(random.sample(range(size), 2))

    child = [None] * size

    # Copy part of parent1
    child[start:end] = parent1[start:end]

    # Fill remaining positions using parent2
    position = end

    for city in parent2:

        if city not in child:

            if position == size:
                position = 0

            child[position] = city
            position += 1

    return child


def mutate(route):

    if random.random() < MUTATION_RATE:

        i, j = random.sample(range(num_cities), 2)

        route[i], route[j] = route[j], route[i]

    return route


population = create_population()


for generation in range(GENERATIONS):

    # print("\n")
    # print("Generation", generation + 1)

    # for i, route in enumerate(population):

    #     print(
    #         f"Route {i + 1}: {route} "
    #         f"Distance = {route_distance(route)}"
    #     )

    new_population = []

    for _ in range(POP_SIZE):

        parent1 = select_parent(population)
        parent2 = select_parent(population)

        child = crossover(parent1, parent2)

        child = mutate(child)

        new_population.append(child)

    population = new_population

best_route = min(population, key=route_distance)

print("\n")
print("FINAL RESULT")

print("Best route:", best_route)
print("Minimum distance:", route_distance(best_route))

print("Complete tour:", end=" ")

for city in best_route:
    print(city, end=" -> ")

print(best_route[0])