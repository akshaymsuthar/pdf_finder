import sqlite3
import datetime
import os

DB_NAME = "vision_stats.db"
SAVE_STATS = os.environ.get("PDF_FINDER_SAVE_STATS", "0").lower() in ("1", "true", "yes", "on")

def init_db():
    if not SAVE_STATS:
        return

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS search_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            mode TEXT,
            pdfs_searched INTEGER,
            found BOOLEAN,
            pdf_name TEXT,
            page_num INTEGER
        )
    ''')
    conn.commit()
    conn.close()

def log_search(mode, pdfs_searched, found, pdf_name=None, page_num=None):
    if not SAVE_STATS:
        return

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute('''
        INSERT INTO search_history (timestamp, mode, pdfs_searched, found, pdf_name, page_num)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (timestamp, mode, pdfs_searched, found, pdf_name, page_num))
    conn.commit()
    conn.close()

def get_stats():
    if not SAVE_STATS:
        return {
            "total_searches": 0,
            "total_pdfs_scanned": 0,
            "successful_searches": 0,
            "recent_history": []
        }

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    cursor.execute('SELECT COUNT(*) FROM search_history')
    total_searches = cursor.fetchone()[0]
    
    cursor.execute('SELECT SUM(pdfs_searched) FROM search_history')
    total_pdfs = cursor.fetchone()[0]
    if total_pdfs is None: total_pdfs = 0
    
    cursor.execute('SELECT COUNT(*) FROM search_history WHERE found = 1')
    successful_searches = cursor.fetchone()[0]
    
    cursor.execute('SELECT timestamp, mode, pdfs_searched, found, pdf_name, page_num FROM search_history ORDER BY id DESC LIMIT 10')
    recent_searches = cursor.fetchall()
    
    conn.close()
    
    history = []
    for row in recent_searches:
        history.append({
            "timestamp": row[0],
            "mode": row[1],
            "pdfs": row[2],
            "found": bool(row[3]),
            "pdf_name": row[4],
            "page_num": row[5]
        })
        
    return {
        "total_searches": total_searches,
        "total_pdfs_scanned": total_pdfs,
        "successful_searches": successful_searches,
        "recent_history": history
    }
