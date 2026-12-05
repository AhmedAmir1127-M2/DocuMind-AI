import sqlite3, json, hashlib, os
from pathlib import Path
from contextlib import contextmanager
import numpy as np
from .engine import ROOT

class Store:
    def __init__(self, root=None):
        self.root=Path(root or os.getenv('DOCUMIND_DATA_DIR',ROOT/'runtime')); self.root.mkdir(parents=True,exist_ok=True)
        self.uploads=self.root/'uploads'; self.uploads.mkdir(exist_ok=True)
        self.db=self.root/'documind.sqlite3'
        with self.connect() as c:
            c.executescript('CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY,name TEXT,kind TEXT,pages INTEGER,chunks INTEGER,active INTEGER DEFAULT 1); CREATE TABLE IF NOT EXISTS conversations(id INTEGER PRIMARY KEY AUTOINCREMENT,question TEXT,result TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP);')
            if 'thread_id' not in {r['name'] for r in c.execute('PRAGMA table_info(conversations)')}:
                c.execute('ALTER TABLE conversations ADD COLUMN thread_id INTEGER')
            c.execute('UPDATE conversations SET thread_id=id WHERE thread_id IS NULL')
            c.execute('CREATE INDEX IF NOT EXISTS conversation_thread ON conversations(thread_id,id)')
            counts={}
            for line in (ROOT/'data/processed/document_chunks_v3.jsonl').read_text(encoding='utf-8').splitlines():
                r=json.loads(line); counts[r['document_id']]=counts.get(r['document_id'],0)+1
            import pymupdf
            for p in sorted((ROOT/'data/raw').glob('*.pdf')):
                id=hashlib.sha256(p.read_bytes()).hexdigest()
                with pymupdf.open(p) as pdf: pages=len(pdf)
                c.execute('INSERT OR IGNORE INTO documents VALUES(?,?,?,?,?,1)',(id,p.name,'benchmark',pages,counts.get(id,0)))
    @contextmanager
    def connect(self):
        c=sqlite3.connect(self.db,timeout=30); c.row_factory=sqlite3.Row
        try:
            with c: yield c
        finally: c.close()
    def documents(self):
        with self.connect() as c: rows=[dict(r) for r in c.execute('SELECT id,name,kind,pages,chunks FROM documents WHERE active=1 ORDER BY kind,name')]
        for d in rows:
            path=ROOT/'data/raw'/d['name'] if d['kind']=='benchmark' else self.uploads/d['id']/'document.pdf'
            d['size_bytes']=path.stat().st_size if path.exists() else None
        return rows
    def get(self,id):
        return next((d for d in self.documents() if d['id']==id),None)
    def pdf(self,id):
        d=self.get(id)
        if not d: raise KeyError(id)
        return ROOT/'data/raw'/d['name'] if d['kind']=='benchmark' else self.uploads/id/'document.pdf'
    def upload_assets(self,id):
        p=self.uploads/id
        return json.loads((p/'chunks.json').read_text(encoding='utf-8')),np.load(p/'vectors.npy',allow_pickle=False)
    def add(self,id,name,pages,chunks,vectors,staging):
        (staging/'chunks.json').write_text(json.dumps(chunks,ensure_ascii=False),encoding='utf-8'); np.save(staging/'vectors.npy',vectors)
        staging.rename(self.uploads/id)
        with self.connect() as c: c.execute('INSERT OR REPLACE INTO documents VALUES(?,?,?,?,?,1)',(id,name,'upload',pages,len(chunks)))
    def delete(self,id):
        import shutil
        d=self.get(id)
        if not d: raise KeyError(id)
        with self.connect() as c:
            c.execute('UPDATE documents SET active=0 WHERE id=?',(id,))
        if d['kind']=='upload': shutil.rmtree(self.uploads/id,ignore_errors=True)
    def restore(self):
        with self.connect() as c: c.execute("UPDATE documents SET active=1 WHERE kind='benchmark'")
    def save_chat(self,result,thread_id=None):
        with self.connect() as c:
            if thread_id is not None and not c.execute('SELECT 1 FROM conversations WHERE thread_id=?',(thread_id,)).fetchone(): raise KeyError(thread_id)
            row_id=c.execute('INSERT INTO conversations(question,result,thread_id) VALUES(?,?,?)',(result['question'],json.dumps(result,ensure_ascii=False),thread_id)).lastrowid
            if thread_id is None: c.execute('UPDATE conversations SET thread_id=id WHERE id=?',(row_id,))
            return row_id
    def history(self):
        with self.connect() as c: return [dict(r) for r in c.execute('SELECT root.id,root.question,root.created FROM conversations root JOIN (SELECT thread_id,MAX(id) AS latest FROM conversations GROUP BY thread_id) t ON root.id=t.thread_id ORDER BY t.latest DESC LIMIT 100')]
    def thread(self,id):
        with self.connect() as c:
            rows=c.execute('SELECT id,result FROM conversations WHERE thread_id=? ORDER BY id',(id,)).fetchall()
            if not rows: raise KeyError(id)
            return [dict(json.loads(r['result']),conversation_id=r['id'],thread_id=id) for r in rows]
    def conversation(self,id):
        with self.connect() as c:
            r=c.execute('SELECT result,thread_id FROM conversations WHERE id=?',(id,)).fetchone()
            if not r: raise KeyError(id)
            return dict(json.loads(r['result']),conversation_id=id,thread_id=r['thread_id'])
    def clear_history(self):
        with self.connect() as c: c.execute('DELETE FROM conversations')
