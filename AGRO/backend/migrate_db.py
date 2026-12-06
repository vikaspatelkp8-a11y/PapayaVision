import sqlite3

def migrate():
    conn = sqlite3.connect('agrovision.db')
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(classifications)")
    cols = [r[1] for r in cursor.fetchall()]
    if 'model_name' not in cols:
        print("Adding model_name column...")
        cursor.execute("ALTER TABLE classifications ADD COLUMN model_name TEXT DEFAULT 'Papaya classifier'")
        conn.commit()
        print("Column added successfully!")
    else:
        print("model_name column already exists.")
    conn.close()

if __name__ == '__main__':
    migrate()
