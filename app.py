from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load trained ML model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

responses = {

    "admission":
    """
Admissions are available through AP EAPCET and Management Quota.

Required Documents:
• 10th Marks Memo
• Intermediate Marks Memo
• Transfer Certificate
• Aadhar Card
• Passport Size Photos

Eligibility:
• Intermediate (MPC) or equivalent qualification.
""",

    "fees":
    """
Fee Structure:

• Tuition Fee: ₹70,000/year
• University Fee: ₹5,000/year
• Library Fee: ₹2,000/year
• Exam Fee: As per university norms

Scholarships may be available based on eligibility.
""",

    "hostel":
    """
Hostel Facilities:

• Separate hostels for boys and girls
• Wi-Fi enabled campus
• 24×7 security
• Mess facility
• RO drinking water
• Medical support

Hostel Fee: ₹60,000/year
""",

    "placements":
    """
Placement Information:

• Highest Package: ₹12 LPA
• Average Package: ₹4.5 LPA
• Placement Rate: 85%

Top Recruiters:
• TCS
• Infosys
• Wipro
• Accenture
• Cognizant
• Capgemini
"""
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/get", methods=["POST"])
def chatbot():

    user_message = request.form["msg"]

    query_vector = vectorizer.transform([user_message])

    probabilities = model.predict_proba(query_vector)

    confidence = max(probabilities[0])

    predicted_intent = model.predict(query_vector)[0]

    print("\n==============================")
    print("User Query:", user_message)
    print("Predicted Intent:", predicted_intent)
    print("Confidence:", round(confidence, 2))
    print("==============================\n")

    # Lower threshold for better demo experience
    if confidence < 0.25:

        return """
Sorry, I could not clearly understand your question.

Please try asking about:

• Admissions
• Fees
• Hostel Facilities
• Placements
"""

    return responses.get(
        predicted_intent,
        "Sorry, I couldn't understand your query."
    )


if __name__ == "__main__":
    app.run(debug=True)