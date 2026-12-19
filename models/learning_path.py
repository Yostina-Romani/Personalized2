
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COURSES_PATH = os.path.join(BASE_DIR, "dataset", "courses.csv")


def load_courses():
    return pd.read_csv(COURSES_PATH)


def get_completed_courses(student):
    completed = student.get("completed_courses", "")

    if pd.isna(completed):
        return set()

    return {
        course.strip()
        for course in str(completed).split("|")
        if course.strip()
    }


def get_prerequisite(course):
    prerequisite = course["prerequisite"]

    if pd.isna(prerequisite) or prerequisite == "None":
        return None

    return str(prerequisite).strip()


def build_learning_path(target_course, courses, completed_courses):
    learning_path = []
    visited = set()

    course_lookup = {
        row["course_name"]: row
        for _, row in courses.iterrows()
    }

    def visit(course_name, is_target=False):
        if course_name in visited:
            return

        if course_name not in course_lookup:
            return

        visited.add(course_name)

        course = course_lookup[course_name]
        prerequisite = get_prerequisite(course)

        if prerequisite:
            visit(prerequisite)

        status = (
            "Completed"
            if course_name in completed_courses
            else "Target Course" if is_target
            else "Prerequisite"
        )

        learning_path.append({
            "course_name": course_name,
            "category": course["category"],
            "level": course["level"],
            "status": status
        })

    visit(target_course, is_target=True)

    return learning_path


def generate_learning_path(student, target_course):
    courses = load_courses()
    completed_courses = get_completed_courses(student)

    return build_learning_path(
        target_course,
        courses,
        completed_courses
    )


if __name__ == "__main__":
    students_path = os.path.join(BASE_DIR, "dataset", "students.csv")
    students = pd.read_csv(students_path)

    student = students.iloc[5]
    target_course = "Deep Learning"

    path = generate_learning_path(student, target_course)

    print(f"\nLearning Path for {target_course}\n")

    for index, course in enumerate(path, start=1):
        print(f"{index}. {course['course_name']}")
        print(f"   Category: {course['category']}")
        print(f"   Level: {course['level']}")
        print(f"   Status: {course['status']}")
        print()
