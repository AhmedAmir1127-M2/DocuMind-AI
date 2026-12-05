import csv, hashlib, os, shutil, tempfile, json
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .engine import ROOT, CONFIG, Engine
from .store import Store
load_dotenv(ROOT/'.env')

class Ask(BaseModel):
    question: str=Field(min_length=1,max_length=2000)
    mode: Literal['fast','balanced','extended','deep']='balanced'
    document_ids: list[str]|None=Field(default=None,max_length=100)
    thread_id: int|None=Field(default=None,gt=0)

@asynccontextmanager
async def lifespan(app):
    app.state.store=Store(); app.state.engine=Engine(app.state.store); yield

app=FastAPI(title='DocuMind AI',version='1.0.0',lifespan=lifespan)

@app.middleware('http')
async def protect_local_mutations(request, call_next):
    # Reject cross-site browser writes to the single-user local workspace.
    origin=request.headers.get('origin')
    if origin and request.method not in ('GET','HEAD','OPTIONS'):
        from urllib.parse import urlsplit
        parsed=urlsplit(origin)
        local_dev=parsed.hostname in ('localhost','127.0.0.1') and parsed.port==5173 and request.url.hostname in ('localhost','127.0.0.1')
        if parsed.scheme not in ('http','https') or (parsed.netloc!=request.headers.get('host') and not local_dev):
            return JSONResponse({'detail':'Cross-origin write blocked'},status_code=403)
    return await call_next(request)

def store(r): return r.app.state.store

def engine(r): return r.app.state.engine

@app.get('/api/health')
def health(r:Request):
    docs=store(r).documents()
    return {'status':'online','documents':len(docs),'chunks':sum(d['chunks'] for d in docs),'api_key_configured':bool(os.getenv('GROQ_API_KEY')),'model':os.getenv('GROQ_MODEL',CONFIG['llm_model'])}

@app.get('/api/config')
def config(): return {k:CONFIG[k] for k in ['project_name','embedding_model','llm_model','default_mode','retrieval_modes','dataset_version']}

@app.get('/api/documents')
def documents(r:Request): return store(r).documents()

@app.post('/api/documents')
def upload(r:Request,file:UploadFile=File(...)):
    name=Path((file.filename or '').replace('\\','/')).name
    if not name.lower().endswith('.pdf'): raise HTTPException(400,'Only PDF files are accepted')
    data=file.file.read(25*1024*1024+1)
    if len(data)>25*1024*1024 or not data.startswith(b'%PDF-'): raise HTTPException(400,'Invalid PDF or exceeds 25 MB')
    id=hashlib.sha256(data).hexdigest(); s=store(r); e=engine(r)
    with e.lock:
        if s.get(id): raise HTTPException(409,'Document already exists')
        if any(hashlib.sha256(p.read_bytes()).hexdigest()==id for p in (ROOT/'data/raw').glob('*.pdf')):
            raise HTTPException(409,'Restore the benchmark collection to recover this document')
        staging=Path(tempfile.mkdtemp(dir=s.uploads,prefix='stage-'))
        try:
            path=staging/'document.pdf'; path.write_bytes(data)
            pages,chunks,vectors=e.ingest(path,name,id); s.add(id,name,pages,chunks,vectors,staging)
            return s.get(id)
        except ValueError as ex: raise HTTPException(422,str(ex)) from ex
        except Exception as ex: raise HTTPException(500,'PDF processing failed; check server logs and model download access') from ex
        finally: shutil.rmtree(staging,ignore_errors=True)

@app.delete('/api/documents/{id}')
def delete(r:Request,id:str):
    try:
        with engine(r).lock: store(r).delete(id)
    except KeyError: raise HTTPException(404,'Document not found')
    return {'deleted':True}

@app.post('/api/documents/restore')
def restore(r:Request):
    with engine(r).lock: store(r).restore()
    return store(r).documents()

@app.get('/api/documents/{id}/pdf')
def pdf(r:Request,id:str):
    try: return FileResponse(store(r).pdf(id),media_type='application/pdf',headers={'Content-Disposition':'inline','X-Content-Type-Options':'nosniff'})
    except KeyError: raise HTTPException(404,'Document not found')

@app.post('/api/ask')
def ask(r:Request,body:Ask):
    if not body.question.strip(): raise HTTPException(422,'Question cannot be blank')
    try:
        prior=store(r).thread(body.thread_id) if body.thread_id is not None else []
        kwargs={'history':prior} if prior else {}
        result=engine(r).ask(body.question.strip(),body.mode,body.document_ids,**kwargs)
        result['document_ids']=body.document_ids
        result['conversation_id']=store(r).save_chat(result,body.thread_id)
        result['thread_id']=body.thread_id or result['conversation_id']
        return result
    except KeyError as ex: raise HTTPException(404,'Chat not found') from ex
    except ValueError as ex: raise HTTPException(400,str(ex)) from ex
    except RuntimeError as ex:
        if 'GROQ_API_KEY' in str(ex): raise HTTPException(503,str(ex)) from ex
        raise HTTPException(503,'AI engine unavailable; check server logs') from ex
    except Exception as ex:
        import logging; logging.error('Answer generation failed: %s',type(ex).__name__)
        raise HTTPException(503,'Answer generation failed. Check model download, API key, network and Groq quota.') from ex

@app.post('/api/compare')
def compare(r:Request,body:Ask):
    if not body.question.strip(): raise HTTPException(422,'Question cannot be blank')
    try:
        result=engine(r).ask(body.question.strip(),'extended',body.document_ids,comparison=True)
        result['comparison']=True
        result['document_ids']=body.document_ids
        result['conversation_id']=store(r).save_chat(result)
        result['thread_id']=result['conversation_id']
        return result
    except ValueError as ex: raise HTTPException(400,str(ex)) from ex
    except Exception as ex: raise HTTPException(503,'Comparison failed. Check API key, model access and server logs.') from ex

@app.post('/api/search')
def search(r:Request,body:Ask):
    if not body.question.strip(): raise HTTPException(422,'Question cannot be blank')
    try: return engine(r).retrieve(body.question.strip(),body.mode,body.document_ids)
    except ValueError as ex: raise HTTPException(400,str(ex)) from ex
    except Exception as ex: raise HTTPException(503,'Search unavailable. Check dependencies and model download.') from ex

@app.get('/api/history')
def history(r:Request): return store(r).history()
@app.get('/api/threads/{id}')
def thread(r:Request,id:int):
    try: return store(r).thread(id)
    except KeyError: raise HTTPException(404,'Chat not found')

@app.get('/api/history/{id}')
def conversation(r:Request,id:int):
    try: return store(r).conversation(id)
    except KeyError: raise HTTPException(404,'Conversation not found')
@app.delete('/api/history')
def clear_history(r:Request): store(r).clear_history(); return {'cleared':True}

@app.get('/api/evaluation')
def evaluation():
    names=['formal_retrieval_summary','formal_top5_comparison','generation_evaluation_summary','final_citation_summary','preprocessing_v2_vs_v3']
    result={}
    for name in names:
        with (ROOT/'results'/f'{name}.csv').open(encoding='utf-8',newline='') as f: result[name]=list(csv.DictReader(f))
    return result

@app.get('/api/evaluation/plots/{name}')
def plot(name:Literal['formal_retrieval_evaluation','citation_normalization_improvement','preprocessing_v2_vs_v3','advanced_retrieval_latency']): return FileResponse(ROOT/'results'/f'{name}.png',media_type='image/png')

DIST=ROOT/'frontend/dist'
if DIST.exists(): app.mount('/',StaticFiles(directory=DIST,html=True),name='frontend')
else:
    @app.get('/')
    def root(): return {'application':'DocuMind AI','status':'running','frontend':'Run npm install and npm run build in frontend, then restart server','docs':'/docs'}
