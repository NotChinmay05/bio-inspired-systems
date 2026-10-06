import numpy as np


# CROP YIELD & FITNESS MODEL
def predict_crop_yield(total_npk):
    ideal_npk = np.array([140.0, 60.0, 90.0])
    
    deviation = total_npk - ideal_npk
    
    yield_score = 10.0 - 0.0005 * np.sum(deviation**2)
    
    return max(0.0, yield_score)

def fitness_function(fertilizer_guess, current_soil_npk):
    total_npk = current_soil_npk + fertilizer_guess
    
    yield_output = predict_crop_yield(total_npk)
    
    cost_per_unit = np.array([0.5, 0.6, 0.4])
    fertilizer_cost = np.sum(fertilizer_guess * cost_per_unit)
    
    fitness = -yield_output + (0.01 * fertilizer_cost)
    return fitness

def optimize_npk(current_soil_npk):
    # PSO Hyperparameters
    num_particles = 30
    iterations = 50
    w = 0.5   # Inertia weight
    c1 = 1.5  # Personal confidence weight
    c2 = 1.5  # Swarm confidence weight
    
    min_bound = np.array([0.0, 0.0, 0.0])
    max_bound = np.array([200.0, 200.0, 200.0])
    
    positions = np.random.uniform(min_bound, max_bound, (num_particles, 3))
    velocities = np.random.uniform(-10, 10, (num_particles, 3))
    
    p_best_positions = np.copy(positions)
    p_best_scores = np.array([fitness_function(p, current_soil_npk) for p in positions])
    
    g_best_index = np.argmin(p_best_scores)
    g_best_position = np.copy(p_best_positions[g_best_index])
    g_best_score = p_best_scores[g_best_index]
    
    # Optimization loop
    for _ in range(iterations):
        for i in range(num_particles):
            # Update velocity
            r1, r2 = np.random.rand(3), np.random.rand(3)
            velocities[i] = (w * velocities[i] + 
                             c1 * r1 * (p_best_positions[i] - positions[i]) + 
                             c2 * r2 * (g_best_position - positions[i]))
            
            # Update position
            positions[i] += velocities[i]
            
            # Clip positions to ensure they stay within real-world boundaries [0, 200]
            positions[i] = np.clip(positions[i], min_bound, max_bound)
            
            # Evaluate new fitness
            score = fitness_function(positions[i], current_soil_npk)
            
            # Update personal best
            if score < p_best_scores[i]:
                p_best_scores[i] = score
                p_best_positions[i] = np.copy(positions[i])
                
                # Update global best
                if score < g_best_score:
                    g_best_score = score
                    g_best_position = np.copy(positions[i])
                    
    return g_best_position

if __name__ == "__main__":
    try:
        current_n = float(input("Enter current Soil Nitrogen (N) in ppm: "))
        current_p = float(input("Enter current Soil Phosphorus (P) in ppm: "))
        current_k = float(input("Enter current Soil Potassium (K) in ppm: "))
        
        current_soil = np.array([current_n, current_p, current_k])
        
        best_fertilizer_plan = optimize_npk(current_soil)
        
        final_soil = current_soil + best_fertilizer_plan
        expected_yield = predict_crop_yield(final_soil)

        print("\n")
        print(f"Add Nitrogen (N)    : {max(0.0, best_fertilizer_plan[0]):.2f} kg/hectare")
        print(f"Add Phosphorus (P)  : {max(0.0, best_fertilizer_plan[1]):.2f} kg/hectare")
        print(f"Add Potassium (K)   : {max(0.0, best_fertilizer_plan[2]):.2f} kg/hectare")
        print("\n")
        print(f"Predicted Net Yield : {expected_yield:.2f} tons/acre")

    except ValueError:
        print("Error: Please enter valid numerical values for soil metrics.")
