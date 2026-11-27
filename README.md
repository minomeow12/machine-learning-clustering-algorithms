# Machine Learning Clustering Algorithms


## Overview

This project implements and evaluates two unsupervised machine learning clustering algorithms:

1. **K-Means Clustering**
2. **Fuzzy C-Means (FCM) Clustering**

The objective is to investigate how these algorithms partition overlapping data distributions, examine their convergence behavior, and compare their clustering performance using sum of squared errors (SSE).


## Dataset

The dataset consists of 1,500 two-dimensional data points generated from three Gaussian distributions, with 500 samples from each distribution.

The Gaussian distributions have considerable overlap, making the dataset useful for evaluating hard and fuzzy clustering methods.

## Assignment 1: K-Means Clustering

K-Means is a hard clustering algorithm that assigns each data point to exactly one cluster.

### Implementation

- Randomly initialize K centroids using data points.
- Assign each data point to its nearest centroid.
- Update centroids based on assigned cluster members.
- Repeat until convergence.
- Perform multiple runs with different random initializations.
- Select the solution with the lowest SSE.

### Experiments

The algorithm is evaluated using multiple values of K. The experiments examine clustering performance, convergence behavior, and sensitivity to centroid initialization.

## Assignment 2: Fuzzy C-Means Clustering

Fuzzy C-Means is a soft clustering algorithm that allows each data point to belong to multiple clusters with different membership weights.

### Implementation

- Randomly initialize cluster centroids.
- Calculate fuzzy membership weights.
- Update centroids using weighted data points.
- Repeat until convergence.
- Perform multiple runs with different random initializations.
- Select the best solution based on the specified error metric.

The fuzzifier parameter m controls the degree of fuzziness in cluster assignments.

### Experiments

FCM is evaluated using multiple values of K to investigate clustering performance and convergence.

## Evaluation

Both algorithms are evaluated using:

- Sum of squared errors (SSE)
- Multiple random initializations
- Convergence behavior
- Cluster assignments and visualization
- Performance across different values of K

The experiments include two-dimensional plots showing cluster assignments and centroid positions over multiple iterations.



## Technologies

- Python
- NumPy
- Matplotlib

