import json, hashlib
import numpy as np
from fastapi.testclient import TestClient
from backend.engine import normalize_citations,validate_citations,rrf,ROOT,Engine
from backend.main import app

def test_citations():
    text=normalize_citations('【S1†L1-L4】 [\u200bS2\u200b] ［S3］ [**S4**] [S99]')
    assert text=='[S1] [S2] [S3] [S4] [S99]'
    assert validate_citations(text,[{'source_id':f'S{i}'} for i in range(1,5)])['invalid_ids']==['S99']
    assert not validate_citations('no citations',[])['all_citations_valid']

def test_rrf():
    ranks,scores=rrf([0,1,2],[1,3,0]); assert ranks[0]==1; assert scores[1]>scores[2]

def test_assets():
    e=Engine(None); assert len(e.base_chunks)==684; assert len({x['chunk_id'] for x in e.base_chunks})==684
    assert np.allclose(np.linalg.norm(e.base_vectors,axis=1),1,atol=1e-4)
    assert {hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'data/raw').glob('*.pdf')}=={c['document_id'] for c in e.base_chunks}

def test_api(tmp_path,monkeypatch):
    monkeypatch.setenv('DOCUMIND_DATA_DIR',str(tmp_path))
    with TestClient(app) as c:
        h=c.get('/api/health').json(); assert h['documents']==8 and h['chunks']==684
        docs=c.get('/api/documents').json(); id=docs[0]['id']
        assert c.get(f'/api/documents/{id}/pdf').status_code==200
        assert c.post('/api/ask',json={'question':'   '}).status_code==422
        assert c.post('/api/ask',json={'question':'test','mode':'bad'}).status_code==422
        assert c.post('/api/documents',files={'file':('x.pdf',b'bad','application/pdf')}).status_code==400
        assert c.post('/api/documents',files={'file':('x.pdf',(ROOT/'data/raw'/docs[0]['name']).read_bytes(),'application/pdf')}).status_code==409
        assert c.get('/api/evaluation').status_code==200
        assert c.get('/api/evaluation/plots/formal_retrieval_evaluation').status_code==200
        assert c.delete(f'/api/documents/{id}').status_code==200
        assert len(c.get('/api/documents').json())==7
        assert len(c.post('/api/documents/restore').json())==8
        assert c.get('/api/history').json()==[]
        assert c.delete('/api/history').status_code==200

def test_mock_answer_and_history(tmp_path,monkeypatch):
    monkeypatch.setenv('DOCUMIND_DATA_DIR',str(tmp_path))
    with TestClient(app) as c:
        def fake(question,mode,ids): return {'question':question,'answer':'Example [S1]','sources':[], 'status':'mock','mode':mode}
        monkeypatch.setattr(app.state.engine,'ask',fake)
        r=c.post('/api/ask',json={'question':'test'}); assert r.status_code==200
        id=r.json()['conversation_id']; assert c.get(f'/api/history/{id}').json()['question']=='test'

def test_comparison_coverage(monkeypatch):
    from types import SimpleNamespace
    e=Engine(SimpleNamespace(documents=lambda:[{'id':'a'},{'id':'b'},{'id':'c'}]))
    monkeypatch.setattr(e,'retrieve',lambda q,m,ids:[{'source_id':f'S{i}', 'document_id':ids[0], 'text':'example'} for i in range(10)])
    sources=e.compare_sources('compare',['a','b','c'])
    assert len(sources)==10 and {s['document_id'] for s in sources}=={'a','b','c'}
    assert [s['source_id'] for s in sources]==[f'S{i}' for i in range(1,11)]
    import pytest
    with pytest.raises(ValueError): e.compare_sources('compare',['a','a'])
    with pytest.raises(ValueError): e.compare_sources('compare',['a','unknown'])

def test_comparison_api_and_cross_origin(tmp_path,monkeypatch):
    monkeypatch.setenv('DOCUMIND_DATA_DIR',str(tmp_path))
    with TestClient(app) as c:
        docs=c.get('/api/documents').json(); ids=[d['id'] for d in docs[:2]]
        assert docs[0]['size_bytes']>0
        def fake(question,mode,ids,comparison=False):
            assert comparison and mode=='extended' and len(ids)==2
            return {'question':question,'answer':'Example','sources':[],'status':'mock','mode':mode}
        monkeypatch.setattr(app.state.engine,'ask',fake)
        r=c.post('/api/compare',json={'question':'test','document_ids':ids}); assert r.status_code==200 and r.json()['comparison']
        assert c.delete('/api/history',headers={'Origin':'https://example.invalid'}).status_code==403

def test_thread_followups(tmp_path,monkeypatch):
    monkeypatch.setenv('DOCUMIND_DATA_DIR',str(tmp_path))
    with TestClient(app) as c:
        def fake(question,mode,ids,history=None):
            if question=='follow up': assert history[0]['question']=='first'
            return dict(question=question,answer='answer',sources=[],status='mock',mode=mode)
        monkeypatch.setattr(app.state.engine,'ask',fake)
        a=c.post('/api/ask',json={'question':'first'}).json()
        b=c.post('/api/ask',json={'question':'follow up','thread_id':a['thread_id']}).json()
        assert b['thread_id']==a['thread_id']
        assert [x['question'] for x in c.get('/api/threads/'+str(a['thread_id'])).json()]==['first','follow up']
        assert len(c.get('/api/history').json())==1
        assert c.post('/api/ask',json={'question':'other','thread_id':999}).status_code==404
        c.post('/api/ask',json={'question':'new chat'})
        assert len(c.get('/api/history').json())==2
