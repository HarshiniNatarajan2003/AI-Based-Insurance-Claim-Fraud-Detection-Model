import pandas as pd

data = pd.read_csv("../data/form_responses.csv")

data = data.drop(columns=["Timestamp"])

data.columns = [
"age_group",
"insurance_awareness",
"damage_type",
"claim_amount",
"report_time",
"exaggeration",
"fraud_common",
"claim_validity"
]

data["age_group"] = data["age_group"].map({
"Below 25": 20,
"25–35": 30,
"35–50": 45,
"Above 50": 60
})

data["claim_amount"] = data["claim_amount"].map({
"Below ₹5000": 3000,
"₹5000–₹20000": 10000,
"₹20000–₹50000": 30000,
"Above ₹50000": 60000
})

data["report_time"] = data["report_time"].map({
"Immediately": 0,
"Within 1 day": 1,
"Within 3 days": 3,
"After a week": 7
})

data["fraud_reported"] = data["claim_validity"].map({
"Completely Valid": 0,
"Slightly Doubtful": 0,
"Highly Doubtful": 1
})

data = data.drop(columns=["claim_validity"])

data = pd.get_dummies(data)

data.to_csv("../data/cleaned_data.csv", index=False)

print("Data cleaned successfully!")