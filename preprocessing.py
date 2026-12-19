import pandas as pd

from models.recommendation import build_transaction_matrix

students = pd.read_csv("dataset/students.csv")
courses = pd.read_csv("dataset/courses.csv")

# A course counts in a student's "basket" only if the grade is >= 60
matrix = build_transaction_matrix(students, courses, pass_grade=60)

matrix.to_csv("dataset/transaction_matrix.csv", index=False)

print("transaction_matrix.csv saved")
print("Shape:", matrix.shape)
print("Avg courses per student:", round(matrix.sum(axis=1).mean(), 2))
