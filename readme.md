# Loan Approval Prediction System

A Flask web application that predicts whether a loan application will be **Approved**
or **Rejected** using a Decision Tree classifier.

> **Disclaimer:** This is a demonstration only. Do not use it for real lending decisions.

## Screenshot

![Home page](assets/home.png)

## Features

- User registration, login and logout with hashed passwords
- Add, view, edit and delete your own loan applications
- Automatic prediction with approval probability and decision path
- Search, filter and pagination
- Dashboard with approval and rejection statistics
- Rule-based chatbot for loan questions

## Tech Stack

Python, Flask, Bootstrap 5, SQLite, scikit-learn, pandas, NumPy, joblib, Chart.js

## Inputs

| Input             | Range                               |
| ----------------- | ----------------------------------- |
| Applicant name    | Up to 60 characters                 |
| Annual income (₹) | Above 0                             |
| Age               | 18 to 70                            |
| Credit score      | 300 to 900                          |
| Loan amount (₹)   | Above 0                             |
| Employment status | Salaried, Self-Employed, Unemployed |

## Project Structure

```text
project/
├── assets/
│   └── home.png
├── templates/
│   ├── base.html
│   ├── register.html
│   ├── login.html
│   ├── index.html
│   ├── form.html
│   ├── dashboard.html
│   └── chat.html
├── app.py
├── model.py
├── model.pkl      (generated)
├── db.sqlite      (generated)
└── README.md
```

## Installation and Usage

```bash
pip install flask pandas numpy scikit-learn joblib
python app.py
```

Open http://127.0.0.1:5000 and register an account. The model trains on the first run.

## Machine Learning Model

- Decision Tree classifier (maximum depth 5, minimum 20 samples per leaf)
- 2,000 synthetic loan applications
- Stratified 80/20 train-test split
- Evaluated with accuracy, precision, recall, F1-score and confusion matrix

## Limitations

- The data is synthetic and does not reflect real lending behaviour.
- The chatbot uses fixed rules and does not explain the model's reasoning.
- Bootstrap and Chart.js need an internet connection.
