
import pandas as pd

from models.recommendation import build_transaction_matrix

# Load cleaned datasets
students = pd.read_csv(
    "dataset/cleaned/students_cleaned.csv"
)

courses = pd.read_csv(
    "dataset/cleaned/courses_cleaned.csv"
)

# Build transaction matrix
matrix = build_transaction_matrix(
    students,
    courses,
    pass_grade=60
)

# Save processed transaction matrix
matrix.to_csv(
    "dataset/processed/transaction_matrix.csv",
    index=False
)

print("Cleaned Transaction Matrix generated successfully!")

print("Shape:", matrix.shape)

print(
    "Average courses per student:",
    round(matrix.sum(axis=1).mean(), 2)
)