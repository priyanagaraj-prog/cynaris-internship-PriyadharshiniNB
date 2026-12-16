import numpy as np

print("Welcome to NumPy Fundamentals!")

arr_1d = np.array([10, 20, 30, 40])

print("\n1D Array:", arr_1d)
print("1D Shape:", arr_1d.shape)

arr_2d = np.array([[1, 2, 3], [4, 5, 6]])

print("\n2D Array:\n", arr_2d)
print("2D Shape:", arr_2d.shape)

arr_3d = np.array([[[1, 2], [3, 4]]])

print("\n3D Array:\n", arr_3d)
print("3D Shape:", arr_3d.shape) 

print("\n--- Broadcasting ---")

numbers = np.array([10, 20, 30, 40])
result = numbers + 5

print("Original:", numbers)
print("After adding 5:", result)

print("\n--- Vectorised Operations ---")

a = np.array([1, 2, 3, 4])
b = np.array([5, 6, 7, 8])

print("Addition:", a + b)
print("Subtraction:", a - b)
print("Multiplication:", a * b)
print("Division:", a / b)
print("Square:", a ** 2)

print("\n--- Matrix Multiplication ---")

matrix_a = np.array([
    [1, 2],
    [3, 4]
])

matrix_b = np.array([
    [5, 6],
    [7, 8]
])

result = np.matmul(matrix_a, matrix_b)

print("Matrix A:\n", matrix_a)
print("Matrix B:\n", matrix_b)
print("Matrix Multiplication Result:\n", result) 

import pandas as pd

print("\n--- Dataset Statistics ---")

df = pd.read_csv("iris.csv")


data = df[["sepal length (cm)", "petal length (cm)"]].to_numpy()

sepal_length = data[:, 0]
petal_length = data[:, 1]

print("Mean Sepal Length:", np.mean(sepal_length))
print("Standard Deviation:", np.std(sepal_length))

print("Mean Petal Length:", np.mean(petal_length))
print("Standard Deviation:", np.std(petal_length))

correlation = np.corrcoef(sepal_length, petal_length)

print("\nCorrelation Matrix:\n", correlation)
print("\nDataset Shape:", data.shape)