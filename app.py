
import streamlit as st
import pandas as pd

from models.recommendation import (
    get_recommendations,
    collaborative_filtering_recommendations
)

from models.learning_path import generate_learning_path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Personalized Course Recommendation",
    page_icon="🎓",
    layout="wide"
)


# ==========================================
# 2. CUSTOM STYLE
# ==========================================

st.markdown("""
<style>
    .main {
        background-color: #f8f9fc;
    }

    .main-title {
        font-size: 36px;
        font-weight: bold;
        color: #5b3cc4;
        text-align: center;
    }

    .subtitle {
        text-align: center;
        color: #777777;
        font-size: 17px;
    }

    .course-title {
        color: #5b3cc4;
        font-size: 22px;
        font-weight: bold;
    }

    .section-title {
        color: #5b3cc4;
        font-size: 25px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    students = pd.read_csv("dataset/students.csv")

    courses = pd.read_csv("dataset/courses.csv")

    return students, courses


try:

    students, courses = load_data()

except Exception as e:

    st.error(f"Error loading dataset: {e}")

    st.stop()


# ==========================================
# 4. SESSION STATE
# ==========================================

if "recommendations" not in st.session_state:

    st.session_state["recommendations"] = []


if "recommendations_student_id" not in st.session_state:

    st.session_state["recommendations_student_id"] = None


if "recommendations_algorithm" not in st.session_state:

    st.session_state["recommendations_algorithm"] = None


if "learning_path" not in st.session_state:

    st.session_state["learning_path"] = None


if "learning_path_target" not in st.session_state:

    st.session_state["learning_path_target"] = None


# ==========================================
# 5. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🎓 Personalized Course Recommendation</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover courses tailored to your interests, academic performance '
    'and learning behavior.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ==========================================
# 6. ALGORITHM SELECTION
# ==========================================

st.subheader("⚙️ Choose Recommendation Algorithm")

algorithm_options = {

    "Apriori": "apriori",

    "FP-Growth": "fpgrowth",

    "Collaborative Filtering": "collaborative"

}


selected_algorithm_name = st.selectbox(

    "Select Algorithm",

    list(algorithm_options.keys())

)


selected_algorithm = algorithm_options[

    selected_algorithm_name

]


# ==========================================
# 7. PROJECT STATISTICS
# ==========================================

col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Total Students",
        len(students)
    )


with col2:

    st.metric(
        "Available Courses",
        len(courses)
    )


with col3:

    st.metric(
        "Selected Algorithm",
        selected_algorithm_name
    )


st.divider()


# ==========================================
# 8. STUDENT SELECTION
# ==========================================

st.subheader("👤 Select Your Student Profile")


student_options = students["student_id"].astype(str).tolist()


selected_student_id = st.selectbox(

    "Choose Student ID",

    student_options

)


# ==========================================
# 9. DISPLAY STUDENT INFORMATION
# ==========================================

student_data = students[

    students["student_id"].astype(str)

    == selected_student_id

]


if student_data.empty:

    st.error("Student not found.")

    st.stop()


student = student_data.iloc[0]


st.subheader("📋 Student Information")


col1, col2 = st.columns(2)


with col1:

    st.write(f"**Name:** {student['name']}")

    st.write(f"**Interest:** {student['interest']}")

    st.write(
        f"**Learning Hours:** {student['learning_hours']}"
    )


with col2:

    st.write(
        f"**Completion Rate:** {student['completion_rate']}%"
    )

    st.write(
        f"**Preferred Learning Style:** "
        f"{student['preferred_learning_style']}"
    )


st.write("**Completed Courses:**")


completed_value = student.get("completed_courses", "")

if pd.isna(completed_value):

    completed_courses = []

else:

    completed_courses = [

        course.strip()

        for course in str(completed_value).split("|")

        if course.strip()

    ]


if completed_courses:

    for course in completed_courses:

        st.write(f"✅ {course}")

else:

    st.write("No completed courses yet.")


st.divider()


# ==========================================
# 10. COURSE CATALOG
# ==========================================

with st.expander("📚 View All Available Courses"):

    st.dataframe(

        courses,

        width="stretch",

        hide_index=True

    )


# ==========================================
# 11. GENERATE RECOMMENDATIONS
# ==========================================

st.subheader("✨ Personalized Course Recommendations")


top_n = st.slider(

    "Number of recommendations",

    min_value=1,

    max_value=10,

    value=5

)


if st.button(

    "🚀 Generate Recommendations",

    width="stretch"

):

    with st.spinner("Analyzing your learning profile..."):

        try:

            # ----------------------------------
            # COLLABORATIVE FILTERING
            # ----------------------------------

            if selected_algorithm == "collaborative":

                recommendations = (
                    collaborative_filtering_recommendations(

                        student=student,

                        students=students,

                        courses=courses,

                        top_n=top_n

                    )
                )


            # ----------------------------------
            # APRIORI / FP-GROWTH
            # ----------------------------------

            else:

                recommendations = get_recommendations(

                    student_id=selected_student_id,

                    top_n=top_n,

                    algorithm=selected_algorithm

                )


            # Save recommendations in session state

            st.session_state["recommendations"] = recommendations

            st.session_state["recommendations_student_id"] = (
                selected_student_id
            )

            st.session_state["recommendations_algorithm"] = (
                selected_algorithm
            )


            # Reset previous learning path

            st.session_state["learning_path"] = None

            st.session_state["learning_path_target"] = None


        except Exception as e:

            st.error(f"Recommendation Error: {e}")

            st.stop()


# ==========================================
# 12. DISPLAY RECOMMENDATIONS
# ==========================================

recommendations = st.session_state["recommendations"]


same_student = (

    st.session_state["recommendations_student_id"]

    == selected_student_id

)


same_algorithm = (

    st.session_state["recommendations_algorithm"]

    == selected_algorithm

)


if recommendations and same_student and same_algorithm:

    st.success(

        f"Found {len(recommendations)} personalized recommendations!"

    )


    for index, course in enumerate(

        recommendations,

        start=1

    ):

        with st.container(border=True):

            st.markdown(

                f"### {index}. {course['course']}"

            )


            col1, col2 = st.columns(2)


            with col1:

                st.write(

                    f"**Category:** {course['category']}"

                )


            with col2:

                st.write(

                    f"**Level:** {course['level']}"

                )


            # ==================================
            # COLLABORATIVE FILTERING
            # ==================================

            if selected_algorithm == "collaborative":

                st.success(

                    "Source: Collaborative Filtering"

                )


                st.write("**Similarity Score**")


                cf_score = float(course["cf_score"])


                st.progress(

                    max(0.0, min(1.0, cf_score))

                )


                st.write(

                    f"{cf_score:.2%}"

                )


            # ==================================
            # APRIORI / FP-GROWTH
            # ==================================

            else:

                source = course["recommendation_source"]


                if source == "Association Rules":

                    st.success(

                        f"Source: Association Rules "
                        f"({selected_algorithm_name})"

                    )

                else:

                    st.info(

                        "Source: Interest-Based Recommendation"

                    )


                col1, col2, col3 = st.columns(3)


                with col1:

                    st.write(

                        f"**Confidence:** "
                        f"{course['confidence']:.2%}"

                    )


                with col2:

                    st.write(

                        f"**Lift:** {course['lift']:.2f}"

                    )


                with col3:

                    st.write(

                        f"**Interest Match:** "
                        f"{course['interest_score']:.0%}"

                    )


                col1, col2, col3 = st.columns(3)


                with col1:

                    st.write(

                        f"**Academic Score:** "
                        f"{course['grade_score']:.0%}"

                    )


                with col2:

                    st.write(

                        f"**Learning Behavior:** "
                        f"{course['behavior_score']:.0%}"

                    )


                with col3:

                    st.write(

                        f"**Learning Style Match:** "
                        f"{course['learning_style_score']:.0%}"

                    )


                st.write(

                    f"**Association Score:** "
                    f"{course['association_score']:.0%}"

                )


            # ==================================
            # COMMON COURSE INFORMATION
            # ==================================

            st.caption(

                f"Available Learning Styles: "
                f"{course['learning_styles']}"

            )


            st.info(

                f"Why recommended? {course['reason']}"

            )


            # ==================================
            # FINAL SCORE
            # ==================================

            if selected_algorithm != "collaborative":

                st.write(

                    "**Final Recommendation Score**"

                )


                final_score = float(course["final_score"])


                st.progress(

                    max(0.0, min(1.0, final_score))

                )


                st.write(

                    f"{final_score:.2%}"

                )


elif recommendations and not same_student:

    st.info(

        "Generate recommendations for the selected student."

    )


elif recommendations and not same_algorithm:

    st.info(

        "Generate recommendations again using the selected algorithm."

    )



# ==========================================
# 13. PERSONALIZED LEARNING PATH
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '🗺️ Personalized Learning Path'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "Choose one of your recommended courses to generate "
    "an ordered learning path based on its prerequisites."
)

if recommendations and same_student and same_algorithm:

    recommended_course_names = [
        course["course"]
        for course in recommendations
    ]

    selected_target_course = st.selectbox(
        "Choose your target course",
        recommended_course_names,
        key="target_course_select"
    )

    if st.button(
        "📚 Generate Learning Path",
        width="stretch"
    ):

        with st.spinner("Building your learning path..."):

            try:

                learning_path = generate_learning_path(
                    student=student,
                    target_course=selected_target_course
                )

                st.session_state["learning_path"] = learning_path

                st.session_state["learning_path_target"] = (
                    selected_target_course
                )

            except Exception as e:

                st.error(f"Learning Path Error: {e}")

    # ======================================
    # DISPLAY LEARNING PATH
    # ======================================

    learning_path = st.session_state["learning_path"]

    if (
        learning_path is not None
        and st.session_state["learning_path_target"]
        in recommended_course_names
    ):

        target = st.session_state["learning_path_target"]

        st.markdown("---")

        st.subheader(f"🎯 Learning Path for {target}")

        if not learning_path:

            st.success(
                "Congratulations! You have already completed "
                "this course and all its prerequisites."
            )

        else:

            # ----------------------------------
            # COUNT COURSE STATUSES
            # ----------------------------------

            completed_count = sum(
                1 for course in learning_path
                if course["status"] == "Completed"
            )

            remaining_count = len(learning_path) - completed_count

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Total Courses",
                    len(learning_path)
                )

            with col2:
                st.metric(
                    "Completed",
                    completed_count
                )

            with col3:
                st.metric(
                    "Remaining",
                    remaining_count
                )

            # ----------------------------------
            # LEARNING PATH PROGRESS
            # ----------------------------------

            progress = completed_count / len(learning_path)

            st.write("**Your Learning Progress**")

            st.progress(progress)

            st.caption(
                f"{progress:.0%} of your learning path completed"
            )

            # ----------------------------------
            # DISPLAY EACH COURSE
            # ----------------------------------

            for index, course in enumerate(
                learning_path,
                start=1
            ):

                with st.container(border=True):

                    st.markdown(
                        f"### {index}. {course['course_name']}"
                    )

                    col1, col2 = st.columns(2)

                    with col1:
                        st.write(
                            f"**Category:** {course['category']}"
                        )

                    with col2:
                        st.write(
                            f"**Level:** {course['level']}"
                        )

                    status = course["status"]

                    if status == "Completed":

                        st.success(
                            "✅ Status: Completed"
                        )

                    elif status == "Prerequisite":

                        st.warning(
                            "📌 Status: Prerequisite"
                        )

                    elif status == "Target Course":

                        st.info(
                            "🎯 Status: Target Course"
                        )

            st.caption(
                "Courses are ordered according to their prerequisites."
            )

else:

    st.info(
        "Generate course recommendations first to create "
        "your personalized learning path."
    )

# ==========================================
# 14. FOOTER
# ==========================================

st.divider()


st.markdown(

    """
    <div style="text-align:center; color:gray;">

        Personalized Course Recommendation System

        <br>

        Powered by Apriori, FP-Growth and Collaborative Filtering

        <br>

        Personalized Learning Paths

    </div>
    """,

    unsafe_allow_html=True

)
