import random

def evaluate_fitness(threshold, pixel_intensity):
    if pixel_intensity >= threshold:
        return threshold - abs(pixel_intensity - threshold)
    else:
        return -abs(pixel_intensity - threshold)

def get_neighbors(grid, r, c, rows, cols):
    neighbors = []
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            neighbors.append(grid[nr][nc])
    return neighbors

def parallel_cellular_algorithm(scan_grid, iterations):
    rows = len(scan_grid)
    cols = len(scan_grid[0])

    cell_grid = [
        [{'solution': random.randint(50, 250), 'fitness': 0} for _ in range(cols)]
        for _ in range(rows)
    ]

    for r in range(rows):
        for c in range(cols):
            sol = cell_grid[r][c]['solution']
            cell_grid[r][c]['fitness'] = evaluate_fitness(sol, scan_grid[r][c])

    best_global_solution = None
    best_global_fitness = float('-inf')

    for _ in range(iterations):
        next_grid = [[dict(cell_grid[r][c]) for c in range(cols)] for r in range(rows)]

        for r in range(rows):
            for c in range(cols):
                neighbors = get_neighbors(cell_grid, r, c, rows, cols)
                best_neighbor = max(neighbors, key=lambda n: n['fitness'])

                current_sol = cell_grid[r][c]['solution']
                if best_neighbor['fitness'] > cell_grid[r][c]['fitness']:
                    new_sol = (current_sol + best_neighbor['solution']) // 2
                else:
                    new_sol = current_sol

                new_fit = evaluate_fitness(new_sol, scan_grid[r][c])
                next_grid[r][c] = {'solution': new_sol, 'fitness': new_fit}

                if new_fit > best_global_fitness:
                    best_global_fitness = new_fit
                    best_global_solution = new_sol

        cell_grid = next_grid

    return best_global_solution

if __name__ == "__main__":
    rows = int(input("Enter number of rows: "))
    cols = int(input("Enter number of columns: "))

    print("\nEnter grid intensity values for each row(space-separated):")
    scan_grid = []
    for i in range(rows):
        row_vals = list(map(int, input(f"Row {i+1}: ").split()))
        scan_grid.append(row_vals)

    iterations = int(input("\nEnter number of iterations: "))

    optimal_threshold = parallel_cellular_algorithm(scan_grid, iterations)

    print(f"\nOptimal Tumor Detection: {optimal_threshold}")
    print("\nDetected Tumor Mask (1 = Tumor, 0 = Normal Tissue):")
    for r in range(rows):
        mask_row = [1 if scan_grid[r][c] >= optimal_threshold else 0 for c in range(cols)]
        print(" ".join(map(str, mask_row)))
