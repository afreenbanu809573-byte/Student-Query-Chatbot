
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Student Help Bot",
    page_icon="🎓"
)

# Student questions
questions = [
    "What courses are available?",
    "How can I check my attendance?",
    "When are examinations conducted?",
    "How can I pay college fees?",
    "Where is the college library?",
    "How can I contact the college?"
]

# Chatbot answers
answers = [
    "Please check the college prospectus for available courses.",
    "You can check attendance through your college portal.",
    "Please check the official examination timetable.",
    "Contact the college office for fee payment details.",
    "Please check the college campus directory for the library location.",
    "Please contact the official college office."
]

# AI model
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

def chatbot_reply(user_question):
    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(
        user_vector, question_vectors
    )

    best_match = similarity.argmax()

    if similarity[0][best_match] < 0.2:
        return "Sorry, I don't understand. Please try another question."

    return answers[best_match]


# Session settings
if "messages" not in st.session_state:
    st.session_state.messages = []

if "exited" not in st.session_state:
    st.session_state.exited = False


# Website heading
st.title("🎓 Student Help Bot")
st.write("Welcome! Ask me your student-related questions.")

# Exit screen
if st.session_state.exited:

    st.success("Thank you for using Student Help Bot!")

    if st.button("🔄 Restart Chat"):
        st.session_state.messages = []
        st.session_state.exited = False
        st.rerun()

    st.stop()


# Exit button
if st.button("🚪 Exit Chat"):
    st.session_state.messages = []
    st.session_state.exited = True
    st.rerun()


# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# Student input
user_question = st.chat_input("Type your question here...")

if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    answer = chatbot_reply(user_question)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    st.rerun()
