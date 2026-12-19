from sklearn.metrics.pairwise import cosine_similarity
import time
import pandas as pd
from functools import lru_cache
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

# ==========================================
# 1. INTEREST CATEGORIES
# ==========================================

interest_categories = {
    "Web Development": ["Web Development", "Programming", "Database"],
    "Data Science": ["Data Science", "Programming", "Database"],
    "Artificial Intelligence": [
        "Artificial Intelligence", "Data Science", "Programming"
    ],
    "Cybersecurity": ["Cybersecurity", "Programming", "Database"],
    "Mobile Development": ["Mobile Development", "Programming", "Database"],
}

# ==========================================
# 2. KNOWLEDGE EQUIVALENCIES
# ==========================================

equivalent_knowledge = {
    "Python Advanced": {"Python Basics"},
    "Data Structures": {"Python Basics"},
    "Algorithms": {"Data Structures"},
    "React Development": {"JavaScript", "HTML and CSS"},
    "Django Development": {"Python Basics"},
    "SQL Advanced": {"Database Fundamentals"},
    "Machine Learning": {"Statistics"},
    "Deep Learning": {"Machine Learning"},
    "Network Security": {"Networking Fundamentals"},
    "Ethical Hacking": {"Network Security"},
    "Flutter Development": {"Mobile Development Basics"},
}

PASS_GRADE = 60

# ==========================================
# 3. SCORE WEIGHTS
# ==========================================

WEIGHTS = {
    "association": 0.35,
    "interest": 0.25,
    "academic": 0.20,
    "behavior": 0.10,
    "learning_style": 0.10,
}

# ==========================================
# 4. HELPERS: GRADES + TRANSACTION MATRIX
# ==========================================

def parse_grades(grades_str):
    """Convert course:grade text into a dictionary."""

    result = {}

    for item in str(grades_str).split("|"):

        if ":" not in item:
            continue

        name, score = item.rsplit(":", 1)

        try:
            result[name.strip()] = float(score)

        except ValueError:
            continue

    return result

def build_transaction_matrix(students, courses, pass_grade=PASS_GRADE):
    """Create a student x course boolean matrix."""

    names = courses["course_name"].tolist()
    rows = []

    for _, student in students.iterrows():

        grades = parse_grades(student["grades"])

        passed = {
            course
            for course, grade in grades.items()
            if grade >= pass_grade
        }

        rows.append({
            course: course in passed
            for course in names
        })

    return pd.DataFrame(rows, columns=names)

# ==========================================
# 5. ASSOCIATION RULE MINING
# ==========================================

def mine_rules(
    data,
    algorithm="apriori",
    min_support=0.05,
    min_confidence=0.5
):

    data = data.astype(bool)

    if algorithm == "apriori":
        miner = apriori

    elif algorithm == "fpgrowth":
        miner = fpgrowth

    else:
        raise ValueError(
            "Algorithm must be 'apriori' or 'fpgrowth'."
        )

    start = time.perf_counter()

    itemsets = miner(
        data,
        min_support=min_support,
        use_colnames=True
    )

    elapsed = time.perf_counter() - start

    if itemsets.empty:
        return pd.DataFrame(), itemsets, elapsed

    try:

        try:
            rules = association_rules(
                itemsets,
                metric="confidence",
                min_threshold=min_confidence,
                num_itemsets=len(data)
            )

        except TypeError:
            rules = association_rules(
                itemsets,
                metric="confidence",
                min_threshold=min_confidence
            )

    except ValueError:
        return pd.DataFrame(), itemsets, elapsed

    if not rules.empty:

        rules = rules.sort_values(
            by=["confidence", "lift"],
            ascending=False
        )

    return rules, itemsets, elapsed

@lru_cache(maxsize=4)
def load_recommendation_data(
    algorithm="apriori",
    min_support=0.05,
    min_confidence=0.5
):

    students = pd.read_csv("dataset/students.csv")
    courses = pd.read_csv("dataset/courses.csv")
    data = pd.read_csv("dataset/transaction_matrix.csv")

    rules, itemsets, elapsed = mine_rules(
        data,
        algorithm,
        min_support,
        min_confidence
    )

    print(
        f"[{algorithm}] "
        f"students={len(students)} "
        f"courses={len(courses)} "
        f"itemsets={len(itemsets)} "
        f"rules={len(rules)} "
        f"time={elapsed:.4f}s"
    )

    itemsets.to_csv(
        "dataset/frequent_itemsets.csv",
        index=False
    )

    rules.to_csv(
        "dataset/association_rules.csv",
        index=False
    )

    return students, courses, rules

# ==========================================
# 6. COLLABORATIVE FILTERING
# ==========================================

def collaborative_filtering_recommendations(
    student,
    students,
    courses,
    top_n=5,
    n_neighbors=20
):
    """
    User-Based Collaborative Filtering.

    Find students with similar completed courses,
    then recommend courses they passed.
    """

    # Load student-course interaction matrix
    matrix = pd.read_csv("dataset/transaction_matrix.csv")

    # Make sure rows match the students dataset
    if len(matrix) != len(students):
        raise ValueError(
            "Students and transaction matrix have different sizes."
        )

    matrix = matrix.astype(int)

    # Find target student's position
    student_id = str(student["student_id"])

    student_positions = students.index[
        students["student_id"].astype(str) == student_id
    ].tolist()

    if not student_positions:
        return []

    target_index = student_positions[0]

    # Calculate similarity between students
    similarities = cosine_similarity(matrix)

    target_similarities = similarities[target_index].copy()

    # Exclude the target student
    target_similarities[target_index] = 0

    # Select the most similar students
    neighbor_indices = (
        pd.Series(target_similarities)
        .sort_values(ascending=False)
    )

    neighbor_indices = neighbor_indices[
        neighbor_indices > 0
    ].head(n_neighbors).index.tolist()

    if not neighbor_indices:
        return []

    # Get target student's completed courses
    completed = {
        course.strip()
        for course in str(
            student["completed_courses"]
        ).split("|")
        if course.strip()
    }

    mastered = get_mastered_knowledge(completed)

    # Calculate weighted recommendation scores
    neighbor_similarities = target_similarities[
        neighbor_indices
    ]

    total_similarity = neighbor_similarities.sum()

    recommendations = []

    for course in matrix.columns:

        # Do not recommend completed courses
        if course in mastered:
            continue

        # Find course information
        info = courses[
            courses["course_name"] == course
        ]

        if info.empty:
            continue

        info = info.iloc[0]

        # Check prerequisites
        if not has_prerequisites(info, mastered):
            continue

        # Students who passed this course
        course_interactions = matrix.loc[
            neighbor_indices, course
        ]

        # Similarity-weighted score
        cf_score = (
            neighbor_similarities * course_interactions
        ).sum() / total_similarity

        if cf_score <= 0:
            continue

        recommendations.append({
            "course": course,
            "category": info["category"],
            "level": info["level"],
            "learning_styles": info.get(
                "learning_styles", ""
            ),
            "cf_score": float(cf_score),
            "recommendation_source": "Collaborative Filtering",
            "reason": (
                "Recommended because similar students "
                "successfully completed this course."
            )
        })

    recommendations.sort(
        key=lambda item: item["cf_score"],
        reverse=True
    )

    return recommendations[:top_n]
# ==========================================
# 6. SCORE CALCULATIONS
# ==========================================

def calculate_interest_score(interest, category):

    if category == interest:
        return 1.0

    if category in interest_categories.get(interest, []):
        return 0.75

    return 0.25

def calculate_grade_score(average_grade, level):

    if average_grade >= 85:

        scores = {
            "Beginner": 0.55,
            "Intermediate": 0.80,
            "Advanced": 1.0
        }

    elif average_grade >= 70:

        scores = {
            "Beginner": 0.70,
            "Intermediate": 1.0,
            "Advanced": 0.65
        }

    else:

        scores = {
            "Beginner": 1.0,
            "Intermediate": 0.75,
            "Advanced": 0.45
        }

    return scores.get(level, 0.5)

def calculate_behavior_score(student):

    completion_score = max(
        0,
        min(float(student["completion_rate"]) / 100, 1)
    )

    hours_score = max(
        0,
        min(float(student["learning_hours"]) / 50, 1)
    )

    return (
        0.6 * completion_score
        + 0.4 * hours_score
    )

def calculate_learning_style_score(student, course_info):

    preferred_style = str(
        student["preferred_learning_style"]
    ).strip()

    available_styles = str(
        course_info.get("learning_styles", "")
    )

    course_styles = {
        style.strip()
        for style in available_styles.split("|")
        if style.strip()
    }

    if not course_styles:
        return 0.0

    return 1.0 if preferred_style in course_styles else 0.0

def calculate_average_grade(student):

    values = list(
        parse_grades(student["grades"]).values()
    )

    return sum(values) / len(values) if values else 70

# ==========================================
# 7. KNOWLEDGE + PREREQUISITES
# ==========================================

def get_mastered_knowledge(completed):

    mastered = set(completed)

    changed = True

    while changed:

        changed = False

        for course in list(mastered):

            new_knowledge = (
                equivalent_knowledge.get(course, set())
                - mastered
            )

            if new_knowledge:

                mastered.update(new_knowledge)
                changed = True

    return mastered

def has_prerequisites(course_info, mastered):

    prerequisite = course_info["prerequisite"]

    if pd.isna(prerequisite):
        return True

    prerequisite = str(prerequisite).strip()

    if prerequisite in ["", "None", "nan"]:
        return True

    return prerequisite in mastered

# ==========================================
# 8. FINAL HYBRID SCORE
# ==========================================

def calculate_final_score(
    association_score,
    interest_score,
    grade_score,
    behavior_score,
    learning_style_score
):

    return (
        WEIGHTS["association"] * association_score
        + WEIGHTS["interest"] * interest_score
        + WEIGHTS["academic"] * grade_score
        + WEIGHTS["behavior"] * behavior_score
        + WEIGHTS["learning_style"] * learning_style_score
    )

# ==========================================
# 9. CORE RECOMMENDER
# ==========================================

def recommend_for_student(
    student,
    courses,
    rules,
    top_n=5
):

    completed = {
        course.strip()
        for course in str(
            student["completed_courses"]
        ).split("|")
        if course.strip()
    }

    mastered = get_mastered_knowledge(completed)

    interest = student["interest"]

    average_grade = calculate_average_grade(student)

    behavior_score = calculate_behavior_score(student)

    related_categories = interest_categories.get(
        interest,
        []
    )

    recommendations = {}

    # --------------------------------------
    # PART A: ASSOCIATION RULES
    # --------------------------------------

    if rules is not None and not rules.empty:

        for _, rule in rules.iterrows():

            antecedents = set(rule["antecedents"])
            consequents = set(rule["consequents"])

            confidence = float(rule["confidence"])
            support = float(rule["support"])
            lift = float(rule["lift"])

            if lift <= 1:
                continue

            if not antecedents.issubset(mastered):
                continue

            for course in consequents:

                if course in mastered:
                    continue

                info = courses[
                    courses["course_name"] == course
                ]

                if info.empty:
                    continue

                info = info.iloc[0]

                if not has_prerequisites(info, mastered):
                    continue

                association_score = (
                    0.7 * confidence
                    + 0.3 * min(lift / 5, 1)
                )

                interest_score = calculate_interest_score(
                    interest,
                    info["category"]
                )

                grade_score = calculate_grade_score(
                    average_grade,
                    info["level"]
                )

                learning_style_score = (
                    calculate_learning_style_score(
                        student,
                        info
                    )
                )

                final_score = calculate_final_score(
                    association_score,
                    interest_score,
                    grade_score,
                    behavior_score,
                    learning_style_score
                )

                if (
                    course not in recommendations
                    or final_score >
                    recommendations[course]["final_score"]
                ):

                    recommendations[course] = {

                        "course": course,
                        "category": info["category"],
                        "level": info["level"],

                        "learning_styles": info.get(
                            "learning_styles",
                            ""
                        ),

                        "confidence": confidence,
                        "support": support,
                        "lift": lift,

                        "association_score": association_score,
                        "interest_score": interest_score,
                        "grade_score": grade_score,
                        "behavior_score": behavior_score,
                        "learning_style_score": learning_style_score,

                        "final_score": final_score,

                        "recommendation_source": "Association Rules",

                        "reason": (
                            "Students who completed "
                            + " + ".join(sorted(antecedents))
                            + f" often take this course "
                            + f"(confidence {confidence:.0%}, "
                            + f"lift {lift:.2f})"
                        )
                    }

    # --------------------------------------
    # PART B: INTEREST-BASED FALLBACK
    # --------------------------------------

    for _, info in courses.iterrows():

        course = info["course_name"]

        if course in mastered or course in recommendations:
            continue

        if (
            info["category"] not in related_categories
            and info["category"] != interest
        ):
            continue

        if not has_prerequisites(info, mastered):
            continue

        # Weak association evidence for fallback candidates.
        association_score = 0.2

        interest_score = calculate_interest_score(
            interest,
            info["category"]
        )

        grade_score = calculate_grade_score(
            average_grade,
            info["level"]
        )

        learning_style_score = calculate_learning_style_score(
            student,
            info
        )

        final_score = calculate_final_score(
            association_score,
            interest_score,
            grade_score,
            behavior_score,
            learning_style_score
        )

        recommendations[course] = {

            "course": course,
            "category": info["category"],
            "level": info["level"],

            "learning_styles": info.get(
                "learning_styles",
                ""
            ),

            "confidence": 0.0,
            "support": 0.0,
            "lift": 0.0,

            "association_score": association_score,
            "interest_score": interest_score,
            "grade_score": grade_score,
            "behavior_score": behavior_score,
            "learning_style_score": learning_style_score,

            "final_score": final_score,

            "recommendation_source": "Interest-Based",

            "reason": (
                f"Matches your interest in {interest} "
                "and your prerequisites are satisfied"
            )
        }

    result = sorted(
        recommendations.values(),
        key=lambda item: item["final_score"],
        reverse=True
    )

    return result[:top_n]

# ==========================================
# 10. PUBLIC RECOMMENDATION FUNCTION
# ==========================================

def get_recommendations(
    student_id,
    top_n=5,
    algorithm="apriori"
):

    students, courses, rules = load_recommendation_data(
        algorithm
    )

    row = students[
        students["student_id"].astype(str)
        == str(student_id)
    ]

    if row.empty:
        return []

    return recommend_for_student(
        row.iloc[0],
        courses,
        rules,
        top_n
    )

# ==========================================
# 11. QUICK TEST
# ==========================================

if __name__ == "__main__":

    recs = get_recommendations(
        student_id=6,
        top_n=5
    )

    print("\n====================================")
    print("PERSONALIZED COURSE RECOMMENDATIONS")
    print("====================================")

    if not recs:
        print("No suitable recommendations found.")

    for i, recommendation in enumerate(recs, start=1):

        print(
            f"\n{i}. {recommendation['course']} "
            f"({recommendation['category']} - "
            f"{recommendation['level']})"
        )

        print(
            "   Source:",
            recommendation["recommendation_source"]
        )

        print(
            "   Learning Styles:",
            recommendation["learning_styles"]
        )

        print(
            f"   Learning Style Match: "
            f"{recommendation['learning_style_score']:.0%}"
        )

        print(
            f"   Final Score: "
            f"{recommendation['final_score']:.2%}"
        )

        print(
            "   Why:",
            recommendation["reason"]
        )
    students = pd.read_csv("dataset/students.csv")
    courses = pd.read_csv("dataset/courses.csv")

    student = students[
        students["student_id"].astype(str) == "6"
    ]

    if not student.empty:

        cf_recs = collaborative_filtering_recommendations(
            student.iloc[0],
            students,
            courses,
            top_n=5
        )

        print("\n====================================")
        print("COLLABORATIVE FILTERING")
        print("====================================")

        for i, rec in enumerate(cf_recs, start=1):

            print(
                f"\n{i}. {rec['course']}"
            )

            print(
                f"   Similarity Score: "
                f"{rec['cf_score']:.2%}"
            )

            print(
                "   Why:",
                rec["reason"]
            )