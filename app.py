import os
import joblib
import torch
import numpy as np
import mysql.connector
import smtplib

from email.mime.text import MIMEText 
from itsdangerous import URLSafeTimedSerializer

from flask import Flask, render_template, request, redirect, session, url_for, flash
from werkzeug.security import generate_password_hash, check_password_hash
from transformers import BertTokenizer, BertModel
from xgboost import XGBClassifier

import warnings
warnings.filterwarnings("ignore")

# ==========================================================
# FLASK INIT
# ==========================================================

app = Flask(__name__)
app.secret_key = "amp_secret_key"

# ==========================================================
# EMAIL CONFIG
# ==========================================================

EMAIL_ADDRESS = "rithwikguruprasad0@gmail.com"
EMAIL_PASSWORD = "etsesgfyaxbhbpiv"

app.config["SECURITY_PASSWORD_SALT"] = "amp_password_reset"

serializer = URLSafeTimedSerializer(app.secret_key)

# ==========================================================
# MYSQL CONFIG
# ==========================================================

db_config = {
    "host": "localhost",
    "user": "root",
    "password": "yourpassword",
    "database": "flask_ecommerce"
}

def get_db_connection():
    return mysql.connector.connect(**db_config)

# ==========================================================
# DATABASE TABLES
# ==========================================================

def init_db():

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS user(
        id INT AUTO_INCREMENT PRIMARY KEY,
        username VARCHAR(100) UNIQUE,
        email VARCHAR(150) UNIQUE,
        password VARCHAR(255)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions(
        id INT AUTO_INCREMENT PRIMARY KEY,
        username VARCHAR(100),
        sequence TEXT,
        probability FLOAT,
        label VARCHAR(20),
        length INT,
        hydrophobic_ratio FLOAT,
        positive_ratio FLOAT,
        negative_ratio FLOAT,
        aromatic_ratio FLOAT,
        net_charge INT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    cursor.close()
    conn.close()

init_db()

# ==========================================================
# SEND RESET EMAIL
# ==========================================================

def send_reset_email(to_email, reset_link):

    try:

        message = MIMEText(f"""
Hello,

Click the link below to reset your password.

{reset_link}

This link will expire in 10 minutes.

AMP Activity Predictor
""")

        message["Subject"] = "Password Reset - AMP Predictor"
        message["From"] = EMAIL_ADDRESS
        message["To"] = to_email

        server = smtplib.SMTP("smtp.gmail.com",587)
        server.starttls()

        server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)

        server.send_message(message)

        server.quit()

        print("Reset email sent")

    except Exception as e:

        print("Email Error:", e)

# ==========================================================
# DEVICE
# ==========================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================================
# LOAD MODEL FILES
# ==========================================================

DATA_PATH = "./"

xgb_model = XGBClassifier()
xgb_model.load_model(os.path.join(DATA_PATH, "xgb_amp_model.json"))

pca = joblib.load(os.path.join(DATA_PATH, "pca_transform.pkl"))
bio_scaler = joblib.load(os.path.join(DATA_PATH, "bio_scaler.pkl"))
best_threshold = joblib.load(os.path.join(DATA_PATH, "best_threshold.pkl"))

# ==========================================================
# LOAD PROTBERT
# ==========================================================

tokenizer = BertTokenizer.from_pretrained(
    "Rostlab/prot_bert",
    do_lower_case=False
)

bert = BertModel.from_pretrained("Rostlab/prot_bert").to(device)
bert.eval()

# ==========================================================
# FEATURE EXTRACTION
# ==========================================================

def extract_features(seq):

    length = len(seq)

    hydro = "AILMFWYV"
    pos = "KRH"
    neg = "DE"
    arom = "FWY"

    return [
        length,
        sum(seq.count(a) for a in hydro) / length,
        sum(seq.count(a) for a in pos) / length,
        sum(seq.count(a) for a in neg) / length,
        sum(seq.count(a) for a in arom) / length,
        (sum(seq.count(a) for a in pos) -
         sum(seq.count(a) for a in neg))
    ]

# ==========================================================
# BERT EMBEDDING
# ==========================================================

def get_embedding(seq):

    seq = " ".join(list(seq))

    inputs = tokenizer(
        seq,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = bert(**inputs)

    return outputs.last_hidden_state.mean(dim=1).cpu().numpy()

# ==========================================================
# LOGIN
# ==========================================================

@app.route("/", methods=["GET", "POST"])
def login():

    if "user" in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        username = request.form.get("username")
        password = request.form.get("password")

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute(
            "SELECT * FROM user WHERE username=%s",
            (username,)
        )

        user = cursor.fetchone()

        cursor.close()
        conn.close()

        if user and check_password_hash(user["password"], password):

            session["user"] = user["username"]
            return redirect(url_for("home"))

        flash("Invalid username or password","error")

    return render_template("login.html")

# ==========================================================
# SIGNUP
# ==========================================================

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        username = request.form.get("username")
        email = request.form.get("email")
        password = request.form.get("password")

        hashed_pw = generate_password_hash(password)

        try:

            conn = get_db_connection()
            cursor = conn.cursor()

            cursor.execute(
                "INSERT INTO user(username,email,password) VALUES(%s,%s,%s)",
                (username, email, hashed_pw)
            )

            conn.commit()
            cursor.close()
            conn.close()

            flash("Account created successfully","success")
            return redirect(url_for("login"))

        except:

            flash("Username or Email already exists","error")

    return render_template("signup.html")

# ==========================================================
# FORGOT PASSWORD (INLINE LOGIN PAGE FORM)
# ==========================================================

@app.route("/forgot_password", methods=["POST"])
def forgot_password():

    username = request.form.get("username")

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("SELECT email FROM user WHERE username=%s",(username,))
    user = cursor.fetchone()

    cursor.close()
    conn.close()

    if user:

        token = serializer.dumps(
            user["email"],
            salt=app.config["SECURITY_PASSWORD_SALT"]
        )

        reset_link = url_for(
            "reset_password",
            token=token,
            _external=True
        )

        send_reset_email(user["email"],reset_link)

        flash("Reset link sent to your email","success")

    else:

        flash("Username not found","error")

    return redirect(url_for("login"))

# ==========================================================
# RESET PASSWORD
# ==========================================================

@app.route("/reset_password/<token>", methods=["GET","POST"])
def reset_password(token):

    try:

        email = serializer.loads(
            token,
            salt=app.config["SECURITY_PASSWORD_SALT"],
            max_age=600
        )

    except:

        flash("Reset link expired","error")
        return redirect(url_for("login"))

    if request.method == "POST":

        password = request.form.get("password")
        hashed_pw = generate_password_hash(password)

        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute(
            "UPDATE user SET password=%s WHERE email=%s",
            (hashed_pw,email)
        )

        conn.commit()
        cursor.close()
        conn.close()

        flash("Password reset successfully","success")

        return redirect(url_for("login"))

    return render_template("reset_password.html")

# ==========================================================
# HOME
# ==========================================================

@app.route("/home")
def home():

    if "user" not in session:
        return redirect(url_for("login"))

    return render_template("index.html",username=session["user"])

# ==========================================================
# PREDICT PAGE
# ==========================================================

@app.route("/predict")
def predict():

    if "user" not in session:
        return redirect(url_for("login"))

    return render_template("predict.html",username=session["user"])

# ==========================================================
# DASHBOARD
# ==========================================================

@app.route("/dashboard", methods=["GET","POST"])
def dashboard():

    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "GET":
        return redirect(url_for("predict"))

    sequence = request.form.get("sequence","").strip().upper()

    bio_features = np.array(extract_features(sequence)).reshape(1,-1)
    bio_scaled = bio_scaler.transform(bio_features)

    embedding = get_embedding(sequence)
    embedding_reduced = pca.transform(embedding)

    X = np.hstack([embedding_reduced,bio_scaled])

    prob = float(xgb_model.predict_proba(X)[0][1])
    percent = round(prob*100,1)

    label = "ACTIVE" if prob>best_threshold else "INACTIVE"

    feature_dict = {
        "Length": int(bio_features[0][0]),
        "Hydrophobic Ratio": round(bio_features[0][1],3),
        "Positive Ratio": round(bio_features[0][2],3),
        "Negative Ratio": round(bio_features[0][3],3),
        "Aromatic Ratio": round(bio_features[0][4],3),
        "Net Charge": int(bio_features[0][5])
    }

    feature_importance={}

    try:

        importances=xgb_model.feature_importances_
        bio_importances=importances[-6:]
        total=sum(bio_importances)

        for i,key in enumerate(feature_dict):

            feature_importance[key]=round((bio_importances[i]/total)*100,1)

    except:

        for key in feature_dict:
            feature_importance[key]=0

    conn=get_db_connection()
    cursor=conn.cursor()

    cursor.execute("""
        INSERT INTO predictions(
            username,sequence,probability,label,
            length,hydrophobic_ratio,positive_ratio,
            negative_ratio,aromatic_ratio,net_charge
        )
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """,(session["user"],sequence,percent,label,
         feature_dict["Length"],
         feature_dict["Hydrophobic Ratio"],
         feature_dict["Positive Ratio"],
         feature_dict["Negative Ratio"],
         feature_dict["Aromatic Ratio"],
         feature_dict["Net Charge"]))

    conn.commit()
    cursor.close()
    conn.close()

    accuracy=79.3
    precision=82.1
    recall=74.2
    mcc=0.58
    auc=0.86

    tp=283
    tn=341
    fp=52
    fn=110

    val_samples=786
    val_active=393
    val_inactive=393

    return render_template(
        "dashboard.html",
        probability=percent,
        label=label,
        features=feature_dict,
        feature_importance=feature_importance,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        mcc=mcc,
        auc=auc,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        threshold=best_threshold,
        val_samples=val_samples,
        val_active=val_active,
        val_inactive=val_inactive,
        opt_metric="MCC",
        username=session["user"]
    )

# ==========================================================
# HISTORY
# ==========================================================

@app.route("/history")
def history():

    if "user" not in session:
        return redirect(url_for("login"))

    conn=get_db_connection()
    cursor=conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT * FROM predictions
        WHERE username=%s
        ORDER BY created_at DESC
    """,(session["user"],))

    predictions=cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template(
        "history.html",
        predictions=predictions,
        username=session["user"]
    )

# ==========================================================
# DELETE SINGLE PREDICTION
# ==========================================================

@app.route("/delete_prediction/<int:pred_id>",methods=["POST"])
def delete_prediction(pred_id):

    conn=get_db_connection()
    cursor=conn.cursor()

    cursor.execute(
        "DELETE FROM predictions WHERE id=%s AND username=%s",
        (pred_id,session["user"])
    )

    conn.commit()

    cursor.close()
    conn.close()

    return redirect(url_for("history"))

# ==========================================================
# DELETE ALL HISTORY
# ==========================================================

@app.route("/delete_all_history",methods=["POST"])
def delete_all_history():

    conn=get_db_connection()
    cursor=conn.cursor()

    cursor.execute(
        "DELETE FROM predictions WHERE username=%s",
        (session["user"],)
    )

    conn.commit()

    cursor.close()
    conn.close()

    return redirect(url_for("history"))

# ==========================================================
# LOGOUT
# ==========================================================

@app.route("/logout")
def logout():

    session.clear()
    return redirect(url_for("login"))

# ==========================================================
# RUN
# ==========================================================

if __name__=="__main__":
    app.run(debug=True)