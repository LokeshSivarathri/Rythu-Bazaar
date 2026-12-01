import mysql.connector
from mysql.connector import Error

# 1. Your local MySQL Workbench credentials
DB_CONFIG = {
    "host": "localhost",
    "user": "root",                  # Default MySQL username is 'root'
    "password": "23811A4249@loki" # <-- Put your MySQL Workbench password here
}

DB_NAME = "rythu_bazaar_db"

def init_db():
    """Automatically creates the database and 'users' table when Python runs."""
    try:
        # Connect to MySQL server first (without specifying a database)
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()

        # Create database and select it
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_NAME}")
        cursor.execute(f"USE {DB_NAME}")

        # Create 'users' table with username, email, and encrypted password
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(50) NOT NULL UNIQUE,
                email VARCHAR(100) NOT NULL UNIQUE,
                password_hash VARCHAR(255) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        cursor.close()
        conn.close()
        print("✅ Database 'rythu_bazaar_db' and 'users' table are ready!")
    except Error as e:
        print(f"❌ MySQL Initialization Error: {e}")

def get_db_connection():
    """Connects directly to 'rythu_bazaar_db' for login/register queries."""
    try:
        return mysql.connector.connect(**DB_CONFIG, database=DB_NAME)
    except Error as e:
        print(f"❌ Database Connection Error: {e}")
        return None