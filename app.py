"""Streamlit prototype: SMS and email spam / phishing detection.

Run from the prototype folder:
    streamlit run app.py

The app loads the 4 model files from the models folder (see README.md).
"""

import streamlit as st

from predict import MODELS_DIR, Predictor

st.set_page_config(page_title="SMS and Email Spam Detection",
                   page_icon="🛡️", layout="wide")

EXAMPLE_SPAM_EMAIL = (
    "Subject: Your account is suspended\n\n"
    "Dear valued customer, our security team detected unusual activity on your account. "
    "You must verify your details within 24 hours or your account will be closed. "
    "Click here to confirm your password and billing information: http://secure-check.example.com \n"
    "Thank you, Account Support Team"
)

EXAMPLE_HAM_EMAIL = (
    "Subject: Re: Mini Project II meeting\n\n"
    "Hi, thanks for sending the literature review matrix. I have read it and I think the "
    "comparison table is clear. Can we meet on Monday at 3 pm in the lab to discuss the "
    "experiment plan? Please bring the results of the classical models. Regards, Priya"
)

EXAMPLES = {
    "SMS": [
        ("Spam SMS", "Congratulations! You have won a £1000 cash prize. Call 09061701461 now to claim."),
        ("Legitimate SMS", "Hey, are we still meeting at 6 for dinner?"),
    ],
    "Email": [
        ("Phishing email", EXAMPLE_SPAM_EMAIL),
        ("Legitimate email", EXAMPLE_HAM_EMAIL),
    ],
}


@st.cache_resource
def get_predictor():
    return Predictor(MODELS_DIR)


def show_result(title, result, error):
    st.subheader(title)
    if result is None:
        st.warning("This model is not loaded.\n\n" + (error or ""))
        return
    if result["label"] == "Spam/Phishing":
        st.error(f"**{result['label']}**")
    else:
        st.success(f"**{result['label']}**")
    st.write(f"Spam/phishing score: **{result['probability']:.1%}**")
    st.progress(min(max(result["probability"], 0.0), 1.0))
    st.caption(f"Model: {result['model_name']}  |  Decision threshold: {result['threshold']:.2f}")


st.title("SMS and Email Spam / Phishing Detection")
st.write(
    "Type a message below. The app shows the result of the **classical model** "
    "(TF-IDF + machine learning) and **DistilBERT** side by side."
)

task_label = st.radio("Message type", ["SMS", "Email"], horizontal=True)
task = task_label.lower()

st.write("Or load an example message:")
cols = st.columns(len(EXAMPLES[task_label]))
for col, (button_label, example_text) in zip(cols, EXAMPLES[task_label]):
    if col.button(button_label, use_container_width=True):
        st.session_state["message"] = example_text

text = st.text_area(
    "Message text",
    key="message",
    height=180,
    placeholder="Paste an SMS or an email here, then click Analyse.",
)

analyze = st.button("Analyse", type="primary")

if analyze:
    if not text or not text.strip():
        st.warning("Please type a message or load an example first.")
    else:
        with st.spinner("Running the models. The first DistilBERT run can take a few seconds..."):
            result = get_predictor().predict(task, text)

        left, right = st.columns(2)
        with left:
            show_result("Classical model", result["classical"], result["errors"].get("classical"))
        with right:
            show_result("DistilBERT", result["distilbert"], result["errors"].get("distilbert"))

        if result["agree"] is True:
            st.info("Both models agree on the label.")
        elif result["agree"] is False:
            st.warning("The models disagree. Read both scores with care.")

with st.expander("How to read these results"):
    st.write(
        "- A score of 0.50 or more means **Spam/Phishing**. A lower score means **Legitimate**. "
        "The threshold is stored in each model's info file.\n"
        "- The classical model is fast and was trained on SMS messages for the SMS task and on "
        "long mailing-list emails for the email task. A short hand-written email can get a false "
        "alarm. This is the domain-shift effect that the E2 cross-dataset experiment measures.\n"
        "- This tool is a study prototype. Do not use it as a real security filter."
    )
