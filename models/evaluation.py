
import os
import sys
import random
import time

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from models.recommendation import (
    build_transaction_matrix,
    mine_rules,
    recommend_for_student,
    get_mastered_knowledge,
    has_prerequisites,
    parse_grades,
    PASS_GRADE,
)

# ==========================================
# CONFIGURATION
# ==========================================

random.seed(42)

MIN_SUPPORT = 0.05
MIN_CONFIDENCE = 0.5

K_VALUES = [3, 5]

N_NEIGHBORS = 20

# ==========================================
# 1. LOAD DATA
# ==========================================

students = pd.read_csv("dataset/students.csv")
courses = pd.read_csv("dataset/courses.csv")

# ==========================================
# 2. TRAIN / TEST SPLIT
# ==========================================

ids = students["student_id"].tolist()

random.shuffle(ids)

cut = int(0.8 * len(ids))

train_ids = set(ids[:cut])
test_ids = set(ids[cut:])

train_students = students[
    students["student_id"].isin(train_ids)
].reset_index(drop=True)

test_students = students[
    students["student_id"].isin(test_ids)
].reset_index(drop=True)

# Build interaction matrix using training students only.
train_matrix = build_transaction_matrix(
    train_students,
    courses
)

train_matrix = train_matrix.reset_index(drop=True)

print("Training students:", len(train_students))
print("Testing students:", len(test_students))

# ==========================================
# 3. APRIORI VS FP-GROWTH
# ==========================================

print("\n" + "=" * 60)
print("1) Apriori vs FP-Growth")
print("=" * 60)

mining = {}

comparison_rows = []

for algorithm in ["apriori", "fpgrowth"]:

    times = []

    for _ in range(5):

        rules, itemsets, elapsed = mine_rules(
            train_matrix,
            algorithm,
            MIN_SUPPORT,
            MIN_CONFIDENCE
        )

        times.append(elapsed)

    mining[algorithm] = rules

    comparison_rows.append({
        "algorithm": algorithm,
        "frequent_itemsets": len(itemsets),
        "rules": len(rules),
        "avg_time_sec": round(
            sum(times) / len(times), 5
        )
    })

comparison = pd.DataFrame(comparison_rows)

print(comparison.to_string(index=False))

comparison.to_csv(
    "dataset/algorithm_comparison.csv",
    index=False
)

# ==========================================
# 4. HIDE ONE COURSE PER TEST STUDENT
# ==========================================

prereq_of = dict(
    zip(
        courses["course_name"],
        courses["prerequisite"]
    )
)

def make_test_case(student):

    grades = parse_grades(student["grades"])

    passed = [
        course
        for course, grade in grades.items()
        if grade >= PASS_GRADE
    ]

    leaves = [
        course
        for course in passed
        if not any(
            prereq_of.get(other) == course
            for other in passed
        )
    ]

    if not leaves or len(passed) < 2:
        return None

    hidden = random.choice(leaves)

    modified_student = student.copy()

    remaining = [
        course.strip()
        for course in str(
            student["completed_courses"]
        ).split("|")
        if course.strip() != hidden
    ]

    modified_student["completed_courses"] = "|".join(
        remaining
    )

    modified_student["grades"] = "|".join(
        f"{course}:{grade}"
        for course, grade in grades.items()
        if course != hidden
    )

    # Exclude cases where the hidden course is
    # already inferred through knowledge equivalencies.
    mastered = get_mastered_knowledge(set(remaining))

    if hidden in mastered:
        return None

    return modified_student, hidden

cases = []

for _, student in test_students.iterrows():

    case = make_test_case(student)

    if case is not None:
        cases.append(case)

print("\nTest cases:", len(cases))

if not cases:
    raise ValueError(
        "No valid test cases were generated."
    )

# ==========================================
# 5. POPULARITY BASELINE
# ==========================================

popularity = train_matrix.sum().to_dict()

def popularity_recs(student, top_n):

    completed = {
        course.strip()
        for course in str(
            student["completed_courses"]
        ).split("|")
        if course.strip()
    }

    mastered = get_mastered_knowledge(completed)

    eligible = []

    for _, info in courses.iterrows():

        name = info["course_name"]

        if name in mastered:
            continue

        if not has_prerequisites(info, mastered):
            continue

        eligible.append((
            popularity.get(name, 0),
            name
        ))

    eligible.sort(reverse=True)

    return [
        {"course": name}
        for _, name in eligible[:top_n]
    ]

# ==========================================
# 6. COLLABORATIVE FILTERING
# ==========================================

def collaborative_filtering_recs(
    student,
    top_n,
    n_neighbors=N_NEIGHBORS
):
    """
    User-Based Collaborative Filtering.

    Similarity is calculated between the test student
    and training students only.

    The test student is never included in the
    training interaction matrix.
    """

    # Get the test student's remaining completed courses.
    completed = {
        course.strip()
        for course in str(
            student["completed_courses"]
        ).split("|")
        if course.strip()
    }

    mastered = get_mastered_knowledge(completed)

    # Create the target student's interaction vector.
    target_vector = [
        int(course in completed)
        for course in train_matrix.columns
    ]

    # Avoid cosine similarity for an empty vector.
    if sum(target_vector) == 0:
        return []

    # Calculate similarity against training students only.
    similarities = cosine_similarity(
        [target_vector],
        train_matrix.values
    )[0]

    # Select the most similar training students.
    neighbor_indices = (
        pd.Series(similarities)
        .sort_values(ascending=False)
    )

    neighbor_indices = neighbor_indices[
        neighbor_indices > 0
    ].head(n_neighbors).index.tolist()

    if not neighbor_indices:
        return []

    neighbor_similarities = similarities[
        neighbor_indices
    ]

    total_similarity = neighbor_similarities.sum()

    if total_similarity == 0:
        return []

    recommendations = []

    # Evaluate every available course.
    for course in train_matrix.columns:

        if course in mastered:
            continue

        info = courses[
            courses["course_name"] == course
        ]

        if info.empty:
            continue

        info = info.iloc[0]

        # Respect course prerequisites.
        if not has_prerequisites(info, mastered):
            continue

        # Get the neighbors' interactions with this course.
        course_interactions = train_matrix.loc[
            neighbor_indices,
            course
        ].astype(float)

        # Weighted score based on neighbor similarity.
        cf_score = (
            neighbor_similarities
            * course_interactions.values
        ).sum() / total_similarity

        if cf_score <= 0:
            continue

        recommendations.append({
            "course": course,
            "cf_score": float(cf_score)
        })

    recommendations.sort(
        key=lambda item: item["cf_score"],
        reverse=True
    )

    return recommendations[:top_n]

# ==========================================
# 7. RECOMMENDATION SYSTEMS
# ==========================================

systems = {

    "Popularity baseline":
        lambda student, k:
        popularity_recs(student, k),

    "Interest-only":
        lambda student, k:
        recommend_for_student(
            student,
            courses,
            pd.DataFrame(),
            k
        ),

    "Hybrid + Apriori":
        lambda student, k:
        recommend_for_student(
            student,
            courses,
            mining["apriori"],
            k
        ),

    "Hybrid + FP-Growth":
        lambda student, k:
        recommend_for_student(
            student,
            courses,
            mining["fpgrowth"],
            k
        ),

    "Collaborative Filtering":
        lambda student, k:
        collaborative_filtering_recs(
            student,
            k
        ),
}

# ==========================================
# 8. EVALUATION METRICS
# ==========================================

print("\n" + "=" * 60)
print("2) Recommendation Quality")
print("=" * 60)

result_rows = []

for system_name, recommend_function in systems.items():

    row = {
        "system": system_name
    }

    for k in K_VALUES:

        hits = 0
        reciprocal_rank_sum = 0.0
        total_time = 0.0

        for student, hidden in cases:

            start = time.perf_counter()

            recommendations = recommend_function(
                student,
                k
            )

            elapsed = time.perf_counter() - start

            total_time += elapsed

            recommended_names = [
                item["course"]
                for item in recommendations
            ]

            if hidden in recommended_names:

                hits += 1

                rank = (
                    recommended_names.index(hidden) + 1
                )

                reciprocal_rank_sum += 1 / rank

        total = len(cases)

        # HitRate@K
        row[f"HitRate@{k}"] = round(
            hits / total,
            3
        )

        # Precision@K
        # There is one hidden relevant course per test case.
        row[f"Precision@{k}"] = round(
            hits / (total * k),
            3
        )

        # MRR@K
        row[f"MRR@{k}"] = round(
            reciprocal_rank_sum / total,
            3
        )

        # Average recommendation execution time.
        row[f"Avg_Time_ms@{k}"] = round(
            (total_time / total) * 1000,
            3
        )

    result_rows.append(row)

# ==========================================
# 9. SAVE RESULTS
# ==========================================

results = pd.DataFrame(result_rows)

print(results.to_string(index=False))

results.to_csv(
    "dataset/evaluation_results.csv",
    index=False
)

print("\nEvaluation completed successfully!")

print(
    "Saved: dataset/algorithm_comparison.csv"
)

print(
    "Saved: dataset/evaluation_results.csv"
)