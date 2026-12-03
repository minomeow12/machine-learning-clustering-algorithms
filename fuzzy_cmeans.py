import numpy as np
import matplotlib.pyplot as plt

#load dataset
data = np.loadtxt("545_cluster_dataset programming 3.txt")

#calculate squared distance btw a point and a cluster
def calculate_distance(point, center):
  x_diff = point[0] - center[0]
  y_diff = point[1] - center[1]
  return x_diff**2 + y_diff**2

#calcu.ate memberships weights for each point
def calculate_membership(data, centers, m):
  
  memberships = []

  for point in data:
    distances = []

    #calculate quared distances to all centers
    for center in centers:
      distance = calculate_distance(point, center)
      distances.append(distance)
    
    weights = []
    #handle a point located exactly at a center
    if 0 in distances:
      nearest_cluster = distances.index(0)
    
      for j in range(len(centers)):
        if j == nearest_cluster:
          weights.append(1.0)
        else: 
          weights.append(0.0)
    else:
      inverse_distances = []

      for distance in distances:
        inverse = 1/ (distance ** (1/(m-1)))
        inverse_distances.append(inverse)
    
      total = sum(inverse_distances)

      for inverse in inverse_distances:
        weight = inverse / total
        weights.append(weight)

    #save weights
    memberships.append(weights)
  return np.array(memberships)



#fuzzy c-mean algorithm
def fuzzy_cmeans(data, num_clusters, m=2, max_iter=100, tol=0.0001):
  #step 1: randomly choose initial cluster centers
  indices = np.random.choice(len(data), num_clusters, replace=False)
  centers = data[indices].copy()
  history = [centers.copy()] #save initial cluster center for plotting

  for iteration in range(max_iter):
    #step 2: calculate membership weight
    memberships = calculate_membership(data, centers, m)

    #step 3: calculate new cluster centers
    new_centers = centers.copy()

    for j in range(num_clusters):
      x_total = 0
      y_total = 0
      weight_total = 0

      for i in range(len(data)):
        weight = memberships[i][j] ** m

        x_total = x_total + weight * data[i][0]
        y_total = y_total + weight * data[i][1]

        weight_total = weight_total + weight

      if weight_total > 0:
        new_centers[j][0] = x_total / weight_total
        new_centers[j][1] = y_total / weight_total

    #step 4: check convergence
    change = np.linalg.norm(new_centers - centers)
      
    centers = new_centers
    history.append(centers.copy())

    if change < tol:
      break
    
  #recalculate memberships using final centers
  memberships = calculate_membership(data, centers, m)

  #step5: calcualte sse
  sse = 0
  for i in range(len(data)):
    for j in range(num_clusters):
      weight = memberships[i][j] ** m
      distance = calculate_distance(data[i], centers[j])

      sse = sse + weight * distance

  return centers, memberships, sse, history

  #run fuzzy 
  # Run Fuzzy C-Means multiple times
def run_fuzzy_cmeans(data, num_clusters, num_runs=10, m=2):

  best_sse = float("inf")
  best_result = None

  for run in range(num_runs):

    centers, memberships, sse, history = fuzzy_cmeans(
      data, num_clusters, m
    )

    print("Run", run + 1, "SSE:", sse)

    if sse < best_sse:
      best_sse = sse
      best_result = (centers, memberships, sse, history)

  return best_result

# Plot clusters at a specific iteration
def plot_clusters(data, centers, k, iteration, m=2):

  memberships = calculate_membership(data, centers, m)

  labels = []

  for weights in memberships:
    nearest_cluster = np.argmax(weights)
    labels.append(nearest_cluster)

  plt.figure(figsize=(8, 6))

  plt.scatter(
    data[:, 0],
    data[:, 1],
    c=labels,
    cmap="viridis",
    s=10
  )

  plt.scatter(
    centers[:, 0],
    centers[:, 1],
    color="red",
    marker="X",
    s=150,
    label="Cluster Centers"
  )

  plt.xlabel("X")
  plt.ylabel("Y")
  plt.title(f"Fuzzy C-Means: K={k}, Iteration={iteration}")
  plt.legend()

  plt.savefig(
    f"fcm_k{k}_iteration{iteration}.png",
    dpi=300
  )

  plt.close()

# Run the experiment
np.random.seed(42)

k_values = [2, 3, 4, 5, 6]
sse_results = []

for k in k_values:

  print("\nNumber of clusters:", k)

  centers, memberships, sse, history = run_fuzzy_cmeans(data, k)

  sse_results.append(sse)

  print("Best SSE:", sse)
  print("Iterations:", len(history) - 1)

  # Plot several iterations for K = 3
  if k == 3:

    plot_clusters(data, history[0], k, 0)

    plot_clusters(data, history[1], k, 1)

    middle = len(history) // 2
    plot_clusters(data, history[middle], k, middle)

    final = len(history) - 1
    plot_clusters(data, history[final], k, final)

# Print final results
print("\nFinal SSE Results:")

for i in range(len(k_values)):
  print("K =", k_values[i], "SSE =", sse_results[i])

plt.figure(figsize=(8, 6))

plt.plot(k_values, sse_results, marker="o")

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Weighted Sum of Squared Errors")
plt.title("Fuzzy C-Means SSE vs K")
plt.xticks(k_values)
plt.grid(True)

plt.savefig("fcm_sse.png", dpi=300)
plt.show()



