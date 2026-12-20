
import os
import pandas as pd

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    MinMaxScaler
)

from models.recommendation import parse_grades

# ==========================================
# 1. LOAD CLEANED DATA
# ==========================================

students = pd.read_csv("dataset/cleaned/students_cleaned.csv")
courses = pd.read_csv("dataset/cleaned/courses_cleaned.csv")

print("Original Students Shape:", students.shape)
print("Original Courses Shape:", courses.shape)

# ==========================================
# 2. STUDENT FEATURE ENGINEERING
# ==========================================

prepared_students = students.copy()

# Extract information from grades
grades_dicts = prepared_students["grades"].apply(parse_grades)

prepared_students["average_grade"] = grades_dicts.apply(
    lambda grades: sum(grades.values()) / len(grades)
    if grades else 70.0
)

prepared_students["completed_courses_count"] = grades_dicts.apply(
    lambda grades: len(grades)
)

prepared_students["passed_courses_count"] = grades_dicts.apply(
    lambda grades: sum(grade >= 60 for grade in grades.values())
)

prepared_students["failed_courses_count"] = grades_dicts.apply(
    lambda grades: sum(grade < 60 for grade in grades.values())
)

# Calculate behavior score using the existing project formula
completion_score = (
    prepared_students["completion_rate"] / 100
).clip(0, 1)

hours_score = (
    prepared_students["learning_hours"] / 50
).clip(0, 1)

prepared_students["behavior_score"] = (
    0.6 * completion_score + 0.4 * hours_score
)

print("\nStudent Features Created Successfully!")

# ==========================================
# 3. ENCODING STUDENT CATEGORICAL FEATURES
# ==========================================

student_encoder = OneHotEncoder(
    handle_unknown="ignore"
)

student_categorical = prepared_students[
    ["interest", "preferred_learning_style"]
]

encoded_students_array = student_encoder.fit_transform(
    student_categorical
)

if hasattr(encoded_students_array, "toarray"):
    encoded_students_array = encoded_students_array.toarray()

encoded_student_columns = student_encoder.get_feature_names_out(
    ["interest", "preferred_learning_style"]
)

encoded_students = pd.DataFrame(
    encoded_students_array,
    columns=encoded_student_columns,
    index=prepared_students.index
)

# ==========================================
# 4. SCALING NUMERICAL FEATURES
# ==========================================

standard_scaler = StandardScaler()

prepared_students[
    ["learning_hours_scaled", "average_grade_scaled"]
] = standard_scaler.fit_transform(
    prepared_students[
        ["learning_hours", "average_grade"]
    ]
)

minmax_scaler = MinMaxScaler()

prepared_students["completion_rate_scaled"] = (
    minmax_scaler.fit_transform(
        prepared_students[["completion_rate"]]
    )
)

# ==========================================
# 5. BUILD MODEL FEATURES
# ==========================================

numeric_features = prepared_students[
    [
        "learning_hours_scaled",
        "average_grade_scaled",
        "completion_rate_scaled",
        "completed_courses_count",
        "passed_courses_count",
        "failed_courses_count",
        "behavior_score"
    ]
].reset_index(drop=True)

encoded_students = encoded_students.reset_index(drop=True)

student_features = pd.concat(
    [
        numeric_features,
        encoded_students
    ],
    axis=1
)

# Keep student ID for identification, not as a model feature
student_features.insert(
    0,
    "student_id",
    prepared_students["student_id"].values
)

# ==========================================
# 6. PREPARE COURSE FEATURES
# ==========================================

prepared_courses = courses.copy()

course_encoder = OneHotEncoder(
    handle_unknown="ignore"
)

course_categorical = prepared_courses[
    ["category", "level"]
]

encoded_courses_array = course_encoder.fit_transform(
    course_categorical
)

if hasattr(encoded_courses_array, "toarray"):
    encoded_courses_array = encoded_courses_array.toarray()

encoded_course_columns = course_encoder.get_feature_names_out(
    ["category", "level"]
)

encoded_courses = pd.DataFrame(
    encoded_courses_array,
    columns=encoded_course_columns,
    index=prepared_courses.index
)

prepared_courses = pd.concat(
    [
        prepared_courses,
        encoded_courses
    ],
    axis=1
)

# ==========================================
# 7. SAVE PREPARED DATA
# ==========================================

os.makedirs("dataset/processed", exist_ok=True)

prepared_students.to_csv(
    "dataset/processed/students_prepared.csv",
    index=False
)

prepared_courses.to_csv(
    "dataset/processed/courses_prepared.csv",
    index=False
)

student_features.to_csv(
    "dataset/processed/student_features.csv",
    index=False
)

# ==========================================
# 8. RESULTS
# ==========================================

print("\n========== PREPARATION RESULTS ==========")

print("Prepared Students Shape:", prepared_students.shape)
print("Prepared Courses Shape:", prepared_courses.shape)
print("Student Features Shape:", student_features.shape)

print("\nMissing Values in Student Features:")
print(student_features.isnull().sum().sum())

print("\nGenerated Files:")
print("1. students_prepared.csv")
print("2. courses_prepared.csv")
print("3. student_features.csv")

print("\nFeature Engineering and Data Preparation Completed!")