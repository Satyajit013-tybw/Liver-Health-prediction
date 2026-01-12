import sqlite3
from datetime import datetime

DB_NAME = "liver_predictions.db"

def get_connection():
    return sqlite3.connect(DB_NAME, check_same_thread=False)

def create_table():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            age INTEGER,
            gender TEXT,
            total_bilirubin REAL,
            sgpt REAL,
            sgot REAL,
            albumin REAL,
            prediction INTEGER,
            probability REAL
        )
    """)

    conn.commit()
    conn.close()

def save_prediction(
    age, gender, total_bilirubin, sgpt, sgot, albumin, prediction, probability
):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO predictions (
            timestamp, age, gender,
            total_bilirubin, sgpt, sgot, albumin,
            prediction, probability
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        age, gender,
        total_bilirubin, sgpt, sgot, albumin,
        prediction, probability
    ))

    conn.commit()
    conn.close()
