import psycopg2
from psycopg2 import sql
from datetime import datetime
import config


def get_connection():
    return psycopg2.connect(**config.DB_CONFIG)


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS violations (
            id SERIAL PRIMARY KEY,
            plate_number TEXT,
            violation_type TEXT NOT NULL,
            description TEXT,
            image_path TEXT,
            created_at TIMESTAMP NOT NULL DEFAULT NOW()
        )
    """)
    conn.commit()
    cur.close()
    conn.close()


def insert_violation(plate_number, description, image_path, violation_type=None):
    violation_type = violation_type or config.VIOLATION_TYPE
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO violations (plate_number, violation_type, description, image_path, created_at)
        VALUES (%s, %s, %s, %s, %s)
        RETURNING id
        """,
        (plate_number, violation_type, description, image_path, datetime.now()),
    )
    new_id = cur.fetchone()[0]
    conn.commit()
    cur.close()
    conn.close()
    return new_id


def fetch_violations(limit=100):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, plate_number, violation_type, description, image_path, created_at
        FROM violations
        ORDER BY created_at DESC
        LIMIT %s
        """,
        (limit,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows
