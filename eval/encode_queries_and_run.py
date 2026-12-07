#!/usr/bin/env python3
"""CPU-only durable benchmark supervisor, no LLM/cloud calls or new packages."""
import argparse,hashlib,importlib.util,json,os,subprocess,sys,time,traceback
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--root',required=True)
parser.add_argument('--corpus',required=True)
parser.add_argument('--granite',required=True)
parser.add_argument('--harrier',required=True)
parser.add_argument('--gemma',required=True)
parser.add_argument('--encoder-module',required=True,help='Python file providing OpenVINOEncoder (Granite)')
parser.add_argument('--onnx-models',required=True,help='directory with the Harrier and Gemma ONNX exports')
args=parser.parse_args()
root=Path(args.root).resolve()
state=root/'status.json'
def status(phase,**extra):
 temp=root/'status.tmp'; temp.write_text(json.dumps({'phase':phase,'updated_unix':time.time(),**extra},ensure_ascii=False,indent=2)); temp.replace(state)
 print(json.dumps({'phase':phase,**extra},ensure_ascii=False),flush=True)
try:
 import numpy as np
 from tokenizers import Tokenizer
 queries=json.loads((root/'queries.json').read_text())
 qhash=hashlib.sha256((root/'queries.json').read_bytes()).hexdigest()
 prefixes={'granite':'','harrier':'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ','gemma':'task: search result | query: '}
 folders={'granite':'granite-embedding-311m-multilingual-r2','harrier':'harrier-oss-v1-270m','gemma':'embeddinggemma-300m'}
 calibration=[]
 # Known first production row and first vector share exact corpus ID alignment;
 # optional sanity detects pooling/tokenizer/export incompatibility before evaluation.
 with Path(args.corpus).open(encoding='utf-8') as corpus_stream:
  first=json.loads(corpus_stream.readline())
 for model,dim in [('granite',768),('harrier',640),('gemma',768)]:
  status('encoding',model=model,query_count=len(queries))
  if model=='granite':
   spec=importlib.util.spec_from_file_location('rag_encoder',Path(args.encoder_module))
   module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
   encoder=module.OpenVINOEncoder()
   encode=encoder.encode
  else:
   import onnxruntime as ort
   folder=Path(args.onnx_models)/folders[model]
   tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json')); tokenizer.no_padding(); tokenizer.enable_truncation(max_length=512)
   options=ort.SessionOptions(); options.intra_op_num_threads=3; options.inter_op_num_threads=1
   session=ort.InferenceSession(str(folder/'onnx/model_quantized.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
   names={x.name for x in session.get_inputs()}
   if 'sentence_embedding' not in {x.name for x in session.get_outputs()}: raise ValueError('Missing sentence_embedding output')
   def encode(text):
    encoded=tokenizer.encode(text); ids=np.asarray([encoded.ids],dtype=np.int64)
    feeds={'input_ids':ids,'attention_mask':np.ones_like(ids),'token_type_ids':np.zeros_like(ids)}
    result=np.asarray(session.run(['sentence_embedding'],{k:v for k,v in feeds.items() if k in names})[0],dtype=np.float32)[0]
    return result/np.linalg.norm(result)
  vecs=[]; timings=[]
  for number,row in enumerate(queries,1):
   begin=time.monotonic(); v=encode(prefixes[model]+row['query']); elapsed=time.monotonic()-begin
   if v.shape!=(dim,) or not np.isfinite(v).all(): raise ValueError('Invalid query vector')
   vecs.append(v); timings.append(elapsed*1000)
   status('encoding',model=model,completed=number,total=len(queries),query_ms=round(elapsed*1000,2))
  np.save(root/(model+'-queries.npy'),np.asarray(vecs,dtype=np.float32))
  source=Path(getattr(args,model))/'vectors.npy'
  doc=np.load(source,mmap_mode='r',allow_pickle=False)[0].astype(np.float32); doc/=np.linalg.norm(doc)
  text=('title: none | text: ' if model=='gemma' else '')+first['text']
  cosine=float(encode(text)@doc)
  calibration.append({'model':model,'same_first_doc_cpu_vs_saved_cosine':cosine,'query_ms_median':float(np.median(timings)),'runtime':'OpenVINO INT8' if model=='granite' else 'ONNX INT8','query_prefix':prefixes[model],'queries_sha256':qhash})
  (root/'encoder-metadata.json').write_text(json.dumps(calibration,ensure_ascii=False,indent=2))
  if cosine<0.97: raise ValueError('CPU encoder incompatible with saved document vectors; stopping, do not compare scores')
  del encode
  if model=='granite': del encoder
  else: del session,tokenizer
  import gc; gc.collect()
 status('evaluating',models=['granite','harrier','gemma'])
 cmd=[sys.executable,'-I','-B',str(root/'eval.py'),'--queries',str(root/'queries.json'),'--corpus',args.corpus,'--out',str(root/'results'),'--index-cache',str(root/'eval-chunks.sqlite')]
 for model in ['granite','harrier','gemma']:
  cmd.extend(['--query-vectors',model+'='+str(root/(model+'-queries.npy')),'--doc-vectors',model+'='+getattr(args,model)])
 subprocess.run(cmd,check=True)
 status('completed',result_dir=str(root/'results'),encoders=calibration)
except BaseException as error:
 status('failed',error_type=type(error).__name__)
 traceback.print_exc()
 raise
