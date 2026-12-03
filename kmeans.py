import numpy as np
import matplotlib.pyplot as plt

#load dataset
data = np.loadtxt("545_cluster_dataset programming 3.txt")

#calculate squared distance btw a point and a cluster
def calculate_distance(point, center):
  x_diff = point[0] - center[0]
  y_diff = point[1] - center[1]
  return x_diff**2 + y_diff**2

#k means algorithm
def kmeans(data, num_clusters, max_iter=100, tol=0.0001):

  #step 1: randomly choose initial cluster centers
  indices = np.random.choice(len(data), num_clusters, replace=False)
  centers = data[indices].copy()
  history = [centers.copy()] #save initial cluster center for plotting


  for iteration in range(max_iter):
    #step 2: create clusters to store points
    clusters = []
    for i in range(num_clusters):
      clusters.append([])

    #step 3: assign each point to its nearest cluster
    for point in data:
      distances = []

      for center in centers:
        distance = calculate_distance(point, center)
        distances.append(distance)

      #find the nearest cluster
      smallest_distance = min(distances)
      nearest_cluster = distances.index(smallest_distance)

      #add the point to that cluster
      clusters[nearest_cluster].append(point)
      
    #step 4: calculate new cluster center
    new_centers = centers.copy()
    for j in range(num_clusters):
      if len(clusters[j]) > 0:
        new_centers[j] = np.mean(clusters[j], axis=0)

    #step5: check how much the centers moved
    change = np.linalg.norm(new_centers - centers)

    centers = new_centers
    history.append(centers.copy())

    #stop if centers barely move (change < tol = 0.0001):
    if change < tol:
      break

  #step6: calculate final cluster labels and SSE
  labels = []
  sse = 0
  
  for point in data:
    distances = []
    for center in centers:
      distance = calculate_distance(point, center)
      distances.append(distance)

    smallest_distance = min(distances)
    nearest_cluster = distances.index(smallest_distance)

    labels.append(nearest_cluster)
    sse = sse + smallest_distance
  
  return centers, np.array(labels), sse, history

# Plot clusters at a specific iteration
def plot_clusters(data, centers, k, iteration):

  labels = []

  # Assign each point to its nearest center
  for point in data:
    distances = []

    for center in centers:
      distance = calculate_distance(point, center)
      distances.append(distance)

    smallest_distance = min(distances)
    nearest_cluster = distances.index(smallest_distance)

    labels.append(nearest_cluster)

  # Plot data points
  plt.figure(figsize=(8, 6))

  plt.scatter(
    data[:, 0],
    data[:, 1],
    c=labels,
    cmap="viridis",
    s=10
  )

  # Plot cluster centers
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
  plt.title(f"K-Means: K={k}, Iteration={iteration}")
  plt.legend()

  plt.savefig(
    f"kmeans_k{k}_iteration{iteration}.png",
    dpi=300
  )

  plt.close()




# Run K-Means multiple times
def run_kmeans(data, num_clusters, num_runs=10):

  best_sse = float("inf")
  best_result = None

  for run in range(num_runs):

    # Run K-Means
    centers, labels, sse, history = kmeans(data, num_clusters)

    print("Run", run + 1, "SSE:", sse)

    # Save the result if it has a lower SSE
    if sse < best_sse:
      best_sse = sse
      best_result = (centers, labels, sse, history)

  return best_result

 
# Run the experiment
np.random.seed(42)

# Different numbers of clusters
k_values = [2, 3, 4, 5, 6]

# Store the best SSE for each K
sse_results = []

for k in k_values:

  print("\nNumber of clusters:", k)

  centers, labels, sse, history = run_kmeans(data, k)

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


# Print final SSE results
print("\nFinal SSE Results:")

for i in range(len(k_values)):
  print("K =", k_values[i], "SSE =", sse_results[i])


# Plot SSE against K
plt.figure(figsize=(8, 6))

plt.plot(k_values, sse_results, marker="o")

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Sum of Squared Errors (SSE)")
plt.title("K-Means SSE vs K")
plt.xticks(k_values)
plt.grid(True)

plt.savefig("kmeans_sse.png", dpi=300)
plt.show()

