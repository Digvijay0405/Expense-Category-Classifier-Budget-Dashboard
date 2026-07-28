import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st
import matplotlib.pyplot as plt

# Load data
data = pd.read_csv("expenses.csv")

X = data["Description"]
y = data["Category"]

# Train model
vectorizer = CountVectorizer()
X_vectors = vectorizer.fit_transform(X)
model = MultinomialNB()
model.fit(X_vectors, y)

# UI Layout
st.set_page_config(page_title="Expense Tracker", layout="wide")

st.title("💰 Expense Category Classifier")
st.markdown("Type an expense name and see its predicted category. Also view your budget and category breakdown.")

# Sidebar for budget
budget = int(open("budget.txt").read().strip())
st.sidebar.header("Budget Overview")
st.sidebar.metric("Total Budget", f"₹{budget}")

# Input box
expense = st.text_input("Enter Expense Name")

if expense:
    expense_vector = vectorizer.transform([expense])
    prediction = model.predict(expense_vector)
    st.success(f"Predicted Category: **{prediction[0]}**")

# Category distribution chart
st.subheader("📊 Expense Categories Distribution")
category_counts = data["Category"].value_counts()

# Reduce graph size here
fig, ax = plt.subplots(figsize=(6, 3))  # width=6, height=3
category_counts.plot(kind="bar", ax=ax, color="skyblue")
ax.set_ylabel("Count")
ax.set_xlabel("Category")
st.pyplot(fig)

