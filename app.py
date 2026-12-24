import pickle
import secrets
import sqlite3
from contextlib import closing
from pathlib import Path

from flask import (Flask, abort, flash, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from model import EMPLOYMENT, FEATURES, MODEL_FILE, make_features, train

DB = Path(__file__).resolve().parent / "db.sqlite"
INPUTS = ["income", "age", "credit_score", "loan_amount", "employment"]

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

try:
    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)
except Exception:
    model = train()


def query(sql, args=()):
    with closing(sqlite3.connect(DB)) as con, con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(sql, args).fetchall()]


def init_db():
    query("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL, password TEXT NOT NULL)""")
    query("""CREATE TABLE IF NOT EXISTS loans (
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
        name TEXT, income REAL, age INTEGER, credit_score INTEGER,
        loan_amount REAL, employment TEXT, result TEXT, confidence REAL)""")


def predict(data):
    X = make_features(*[data[k] for k in INPUTS])
    probs = model.predict_proba(X)[0]
    best = probs.argmax()
    return str(model.classes_[best]), round(float(probs[best]) * 100, 1)


def get_loan(loan_id):
    rows = query("SELECT * FROM loans WHERE id=? AND user_id=?",
                 (loan_id, session["user_id"]))
    if not rows:
        abort(404)
    return rows[0]


@app.before_request
def protect():
    session.setdefault("token", secrets.token_hex(16))
    if request.method == "POST" and request.form.get("token") != session["token"]:
        abort(400, "Form expired. Reload the page.")
    public = {"login", "register", "static"}
    if request.endpoint not in public and "user_id" not in session:
        return redirect(url_for("login"))


# ---------- Authentication ----------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        if len(username) < 3 or len(password) < 8:
            flash("Username needs 3+ characters and password 8+.", "danger")
        else:
            try:
                query("INSERT INTO users (username, password) VALUES (?,?)",
                      (username, generate_password_hash(password)))
            except sqlite3.IntegrityError:
                flash("Username already taken.", "danger")
            else:
                flash("Account created. Please log in.", "success")
                return redirect(url_for("login"))
    return render_template("auth.html", title="Register")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        rows = query("SELECT * FROM users WHERE username=?",
                     (request.form["username"].strip(),))
        if rows and check_password_hash(rows[0]["password"], request.form["password"]):
            session.clear()
            session["user_id"] = rows[0]["id"]
            session["username"] = rows[0]["username"]
            return redirect(url_for("index"))
        flash("Wrong username or password.", "danger")
    return render_template("auth.html", title="Login")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------- CRUD ----------
@app.route("/")
def index():
    q = request.args.get("q", "").strip()
    loans = query("SELECT * FROM loans WHERE user_id=? AND name LIKE ? ORDER BY id DESC",
                  (session["user_id"], f"%{q}%"))
    approved = sum(l["result"] == "Approved" for l in loans)
    return render_template("index.html", loans=loans, q=q, approved=approved)


def read_form():
    f = request.form
    try:
        data = {"name": f["name"].strip(), "income": float(f["income"]),
                "age": int(f["age"]), "credit_score": int(f["credit_score"]),
                "loan_amount": float(f["loan_amount"]), "employment": f["employment"]}
    except (KeyError, ValueError):
        raise ValueError("Fill in every field with valid numbers.")
    if not (data["name"] and 0 < data["income"] < 1e10 and 18 <= data["age"] <= 70
            and 300 <= data["credit_score"] <= 900 and 0 < data["loan_amount"] < 1e11
            and data["employment"] in EMPLOYMENT):
        raise ValueError("Check the values: age 18-70, credit score 300-900, amounts above 0.")
    return data


@app.route("/add", methods=["GET", "POST"])
@app.route("/edit/<int:loan_id>", methods=["GET", "POST"])
def loan_form(loan_id=None):
    loan = get_loan(loan_id) if loan_id else {}
    if request.method == "POST":
        loan = request.form
        try:
            data = read_form()
        except ValueError as e:
            flash(str(e), "danger")
        else:
            data["result"], data["confidence"] = predict(data)
            if loan_id:
                sets = ",".join(f"{k}=?" for k in data)
                query(f"UPDATE loans SET {sets} WHERE id=? AND user_id=?",
                      [*data.values(), loan_id, session["user_id"]])
            else:
                data["user_id"] = session["user_id"]
                marks = ",".join("?" * len(data))
                query(f"INSERT INTO loans ({','.join(data)}) VALUES ({marks})",
                      list(data.values()))
            flash(f"{data['name']}: {data['result']}", "info")
            return redirect(url_for("index"))
    return render_template("form.html", loan=loan, employment=EMPLOYMENT,
                           editing=bool(loan_id))


@app.route("/delete/<int:loan_id>", methods=["POST"])
def delete(loan_id):
    query("DELETE FROM loans WHERE id=? AND user_id=?", (loan_id, session["user_id"]))
    flash("Record deleted.", "warning")
    return redirect(url_for("index"))


# ---------- Chatbot ----------
def explain(loan):
    """List the actual decision tree rules this application passed through."""
    X = make_features(*[loan[k] for k in INPUTS])
    tree = model.tree_
    steps = []
    for node in model.decision_path(X).indices:
        if tree.children_left[node] == -1:  # leaf
            continue
        name = FEATURES[tree.feature[node]]
        value, limit = X.iloc[0][name], tree.threshold[node]
        sign = "<=" if value <= limit else ">"
        if name == "employment":
            text = f"employment is {loan['employment']}"
        else:
            text = f"{name.replace('_', ' ')} {value:,.2f} {sign} {limit:,.2f}"
        steps.append("- " + text)
    return "\n".join(steps)


def suggest(loan):
    """Try one change at a time and report which ones flip the result."""
    ideas = []
    for score in range(loan["credit_score"] + 10, 901, 10):
        if predict({**loan, "credit_score": score})[0] == "Approved":
            ideas.append(f"- Raise your credit score to about {score}.")
            break
    for percent in range(90, 0, -10):
        amount = loan["loan_amount"] * percent / 100
        if predict({**loan, "loan_amount": amount})[0] == "Approved":
            ideas.append(f"- Ask for a smaller loan, about ₹{amount:,.0f}.")
            break
    if not ideas:
        return "Changing only the credit score or loan amount does not change the result."
    return "According to this model:\n" + "\n".join(ideas)


def reply(question, loan):
    text = question.lower()
    if any(w in text for w in ["why", "reason"]):
        if not loan:
            return "Select an application first."
        return (f"{loan['name']} was {loan['result']}. Rules the tree followed:\n"
                + explain(loan))
    if any(w in text for w in ["improve", "approve", "chance", "how"]):
        if not loan:
            return "Pay bills on time, keep debts low and borrow an amount that suits your income."
        if loan["result"] == "Approved":
            return "This application is already approved by the model."
        return suggest(loan)
    if "credit" in text:
        return "A credit score shows how reliably you have repaid debt. This app accepts 300 to 900."
    return "Ask: 'Why was this rejected?' or 'How can I improve my approval chance?'"


@app.route("/chat", methods=["GET", "POST"])
def chat():
    loans = query("SELECT id, name FROM loans WHERE user_id=?", (session["user_id"],))
    loan_id = request.values.get("loan_id", type=int)
    question, answer = request.form.get("question", "").strip(), None
    if question:
        answer = reply(question, get_loan(loan_id) if loan_id else None)
    return render_template("chat.html", loans=loans, loan_id=loan_id,
                           question=question, answer=answer)


init_db()

if __name__ == "__main__":
    app.run(debug=True)