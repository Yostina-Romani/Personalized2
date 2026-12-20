
import pandas as pd
import random
import os

random.seed(42)

os.makedirs("dataset", exist_ok=True)

# ==========================================
# COURSES
# ==========================================
courses = [
    (101, "Python Basics", "Programming", "Beginner", "None"),
    (102, "Python Advanced", "Programming", "Intermediate", "Python Basics"),
    (103, "Object Oriented Programming", "Programming", "Intermediate", "Python Basics"),
    (104, "Data Structures", "Programming", "Intermediate", "Python Basics"),
    (105, "Algorithms", "Programming", "Advanced", "Data Structures"),
    (106, "HTML and CSS", "Web Development", "Beginner", "None"),
    (107, "JavaScript", "Web Development", "Beginner", "HTML and CSS"),
    (108, "React Development", "Web Development", "Advanced", "JavaScript"),
    (109, "Django Development", "Web Development", "Intermediate", "Python Basics"),
    (110, "REST API Development", "Web Development", "Intermediate", "Python Basics"),
    (111, "Database Fundamentals", "Database", "Beginner", "None"),
    (112, "SQL Advanced", "Database", "Intermediate", "Database Fundamentals"),
    (113, "MongoDB", "Database", "Intermediate", "Database Fundamentals"),
    (114, "Statistics", "Data Science", "Beginner", "None"),
    (115, "Data Analysis with Python", "Data Science", "Intermediate", "Python Basics"),
    (116, "Data Visualization", "Data Science", "Intermediate", "Data Analysis with Python"),
    (117, "Machine Learning", "Data Science", "Advanced", "Statistics"),
    (118, "Deep Learning", "Artificial Intelligence", "Advanced", "Machine Learning"),
    (119, "Natural Language Processing", "Artificial Intelligence", "Advanced", "Machine Learning"),
    (120, "Computer Vision", "Artificial Intelligence", "Advanced", "Machine Learning"),
    (121, "Artificial Intelligence Basics", "Artificial Intelligence", "Beginner", "Python Basics"),
    (122, "Networking Fundamentals", "Cybersecurity", "Beginner", "None"),
    (123, "Linux Fundamentals", "Cybersecurity", "Beginner", "None"),
    (124, "Network Security", "Cybersecurity", "Intermediate", "Networking Fundamentals"),
    (125, "Ethical Hacking", "Cybersecurity", "Advanced", "Network Security"),
    (126, "Cryptography", "Cybersecurity", "Advanced", "Network Security"),
    (127, "Mobile Development Basics", "Mobile Development", "Beginner", "Python Basics"),
    (128, "Flutter Development", "Mobile Development", "Intermediate", "Mobile Development Basics"),
    (129, "Firebase", "Mobile Development", "Intermediate", "Mobile Development Basics"),
    (130, "Mobile App Deployment", "Mobile Development", "Advanced", "Flutter Development"),
]

courses_df = pd.DataFrame(
    courses,
    columns=[
        "course_id",
        "course_name",
        "category",
        "level",
        "prerequisite"
    ],
)

# ==========================================
# COURSE LEARNING STYLES
# ==========================================
course_learning_styles = {
    "Python Basics": "Video|Reading|Practical Projects",
    "Python Advanced": "Video|Reading|Practical Projects",
    "Object Oriented Programming": "Video|Reading|Practical Projects",
    "Data Structures": "Video|Reading|Interactive Exercises",
    "Algorithms": "Video|Reading|Interactive Exercises",

    "HTML and CSS": "Video|Practical Projects",
    "JavaScript": "Video|Reading|Practical Projects",
    "React Development": "Video|Practical Projects",
    "Django Development": "Video|Reading|Practical Projects",
    "REST API Development": "Video|Reading|Practical Projects",

    "Database Fundamentals": "Video|Reading|Practical Projects",
    "SQL Advanced": "Video|Reading|Interactive Exercises",
    "MongoDB": "Video|Reading|Practical Projects",

    "Statistics": "Video|Reading|Interactive Exercises",
    "Data Analysis with Python": "Video|Reading|Practical Projects",
    "Data Visualization": "Video|Practical Projects",
    "Machine Learning": "Video|Reading|Practical Projects",

    "Deep Learning": "Video|Reading|Practical Projects",
    "Natural Language Processing": "Video|Reading|Practical Projects",
    "Computer Vision": "Video|Practical Projects",
    "Artificial Intelligence Basics": "Video|Reading|Interactive Exercises",

    "Networking Fundamentals": "Video|Reading|Interactive Exercises",
    "Linux Fundamentals": "Video|Reading|Practical Projects",
    "Network Security": "Video|Reading|Practical Projects",
    "Ethical Hacking": "Video|Practical Projects",
    "Cryptography": "Video|Reading|Interactive Exercises",

    "Mobile Development Basics": "Video|Practical Projects",
    "Flutter Development": "Video|Practical Projects",
    "Firebase": "Video|Reading|Practical Projects",
    "Mobile App Deployment": "Video|Practical Projects",
}

courses_df["learning_styles"] = courses_df["course_name"].map(
    course_learning_styles
)

# ==========================================
# LEARNING PATHS
# ==========================================
learning_paths = {
    "Web Development": [
        "Python Basics", "Python Advanced",
        "HTML and CSS", "JavaScript",
        "React Development", "Django Development",
        "REST API Development", "Database Fundamentals",
        "SQL Advanced",
    ],

    "Data Science": [
        "Python Basics", "Python Advanced",
        "Statistics", "Database Fundamentals",
        "SQL Advanced", "Data Analysis with Python",
        "Data Visualization", "Machine Learning",
    ],

    "Artificial Intelligence": [
        "Python Basics", "Python Advanced",
        "Statistics", "Data Structures",
        "Machine Learning", "Deep Learning",
        "Natural Language Processing",
        "Computer Vision", "Artificial Intelligence Basics",
    ],

    "Cybersecurity": [
        "Python Basics", "Networking Fundamentals",
        "Linux Fundamentals", "Network Security",
        "Ethical Hacking", "Cryptography",
    ],

    "Mobile Development": [
        "Python Basics", "Mobile Development Basics",
        "Flutter Development", "Firebase",
        "Mobile App Deployment", "Database Fundamentals",
    ],
}

learning_styles = [
    "Video",
    "Reading",
    "Practical Projects",
    "Interactive Exercises"
]

prereq = dict(
    zip(courses_df["course_name"], courses_df["prerequisite"])
)

def pick_courses(path, n):
    """Pick courses in a logical order."""

    completed = []

    while len(completed) < n:

        options = [
            course for course in path
            if course not in completed
            and (
                prereq[course] == "None"
                or prereq[course] in completed
            )
        ]

        if not options:
            break

        completed.append(random.choice(options))

    return completed

# ==========================================
# STUDENTS
# ==========================================
students = []

NUMBER_OF_STUDENTS = 700

for i in range(1, NUMBER_OF_STUDENTS + 1):

    interest = random.choice(list(learning_paths.keys()))
    path = learning_paths[interest]

    completed = pick_courses(
        path,
        random.randint(3, 6)
    )

    ability = random.gauss(75, 12)

    grades = {}

    for course in completed:

        grade = round(ability + random.gauss(0, 8))

        grades[course] = max(
            50,
            min(100, grade)
        )

    students.append({
        "student_id": i,
        "name": f"Student_{i:03d}",
        "interest": interest,
        "completed_courses": "|".join(completed),
        "grades": "|".join(
            f"{course}:{grade}"
            for course, grade in grades.items()
        ),
        "learning_hours": random.randint(5, 100),
        "preferred_learning_style": random.choice(learning_styles),
        "completion_rate": random.randint(50, 100),
    })

students_df = pd.DataFrame(students)

# ==========================================
# SAVE DATASETS
# ==========================================
students_df.to_csv(
    "dataset/students.csv",
    index=False
)

courses_df.to_csv(
    "dataset/courses.csv",
    index=False
)

print("Dataset generated successfully!")

print(f"Number of students: {len(students_df)}")
print(f"Number of courses: {len(courses_df)}")

print("\nCourses preview:")
print(courses_df.head())

print("\nStudents preview:")
print(students_df.head())