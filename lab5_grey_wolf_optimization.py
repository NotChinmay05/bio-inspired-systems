import numpy as np


def webster_delay(green_times, cycle_length, flows, sat_flows):
  total_delay = 0.0
  penalty = 0.0

  for i in range(len(green_times)):
    g = green_times[i]
    q = flows[i]
    s = sat_flows[i]

    lam = g / cycle_length
    y = q / s
    x = y / lam

    if x >= 0.98:
      penalty += 10000.0 * (x - 0.98)
      x = 0.98

    term1 = (cycle_length * (1 - lam) ** 2) / (2 * (1 - lam * x))
    term2 = (x**2) / (2 * q * (1 - x))

    phase_delay = (term1 + term2) * q
    total_delay += phase_delay

  return total_delay + penalty


def repair_solution(raw_weights, min_green, available_green):
  weights = np.clip(raw_weights, 0.01, 1.0)
  extra_green = available_green - (len(weights) * min_green)

  if extra_green <= 0:
    return np.full(len(weights), min_green)

  green_times = min_green + (weights / np.sum(weights)) * extra_green
  return green_times


def grey_wolf_optimizer(
    num_phases,
    flows,
    sat_flows,
    cycle_length,
    lost_time,
    min_green,
    num_wolves=20,
    max_iter=50,
):
  available_green = cycle_length - lost_time

  positions = np.random.uniform(0, 1, (num_wolves, num_phases))

  alpha_pos = np.zeros(num_phases)
  alpha_score = float("inf")

  beta_pos = np.zeros(num_phases)
  beta_score = float("inf")

  delta_pos = np.zeros(num_phases)
  delta_score = float("inf")

  for iter in range(max_iter):
    for i in range(num_wolves):
      green_times = repair_solution(positions[i], min_green, available_green)
      fitness = webster_delay(green_times, cycle_length, flows, sat_flows)

      if fitness < alpha_score:
        delta_score, delta_pos = beta_score, beta_pos.copy()
        beta_score, beta_pos = alpha_score, alpha_pos.copy()
        alpha_score, alpha_pos = fitness, positions[i].copy()
      elif fitness < beta_score:
        delta_score, delta_pos = beta_score, beta_pos.copy()
        beta_score, beta_pos = fitness, positions[i].copy()
      elif fitness < delta_score:
        delta_score, delta_pos = fitness, positions[i].copy()

    a = 2.0 - iter * (2.0 / max_iter)

    for i in range(num_wolves):
      for j in range(num_phases):
        r1, r2 = np.random.random(), np.random.random()
        A1 = 2 * a * r1 - a
        C1 = 2 * r2
        D_alpha = abs(C1 * alpha_pos[j] - positions[i][j])
        X1 = alpha_pos[j] - A1 * D_alpha

        r1, r2 = np.random.random(), np.random.random()
        A2 = 2 * a * r1 - a
        C2 = 2 * r2
        D_beta = abs(C2 * beta_pos[j] - positions[i][j])
        X2 = beta_pos[j] - A2 * D_beta

        r1, r2 = np.random.random(), np.random.random()
        A3 = 2 * a * r1 - a
        C3 = 2 * r2
        D_delta = abs(C3 * delta_pos[j] - positions[i][j])
        X3 = delta_pos[j] - A3 * D_delta

        positions[i][j] = np.clip((X1 + X2 + X3) / 3.0, 0.01, 1.0)

  best_green_times = repair_solution(alpha_pos, min_green, available_green)
  return best_green_times, alpha_score


if __name__ == "__main__":

  num_phases = int(input("Enter number of intersection phases: "))
  cycle_length = float(input("Enter total cycle length in seconds: "))
  lost_time = float(
      input("Enter total lost/yellow time per cycle in seconds: ")
  )
  min_green = float(
      input("Enter minimum green time per phase in seconds: ")
  )

  flows = []
  sat_flows = []

  print("\nEnter traffic details for each phase (in vehicles/hour):")
  for p in range(num_phases):
    q = float(input(f"  Phase {p+1} - Traffic flow: "))
    s = float(input(f"  Phase {p+1} - Saturation flow: "))
    flows.append(q / 3600.0)
    sat_flows.append(s / 3600.0)

  if num_phases * min_green > (cycle_length - lost_time):
    print(
        "\nError: Minimum green times exceed available green time in the"
        " cycle!"
    )
  else:
    optimal_greens, min_delay = grey_wolf_optimizer(
        num_phases, flows, sat_flows, cycle_length, lost_time, min_green
    )

    print("\nOptimal Signal Timing Results for Green Light (in seconds)")
    for p in range(num_phases):
      print(f"Phase {p+1}: {optimal_greens[p]:.2f}")
