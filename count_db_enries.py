import sqlite3

print("Counting database entries...")

conn = sqlite3.connect('detection_index.db')
c = conn.cursor()
c.execute("SELECT count(*) FROM objects")
print(f"Objects: {c.fetchone()[0]}")

c.execute("SELECT count(*) FROM signatures")
print(f"Signatures: {c.fetchone()[0]}")

conn.close()
