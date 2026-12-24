import cv2,numpy as np,time,insightface,onnxruntime as o,sys
from insightface.app import FaceAnalysis; from insightface.utils import face_align as fal
S="/tmp/claude-0/s/646435861116/scratchpad/"
def so():
    q=o.SessionOptions(); q.intra_op_num_threads=2; q.log_severity_level=3; return q
fa=FaceAnalysis(name="buffalo_l",providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1,det_size=(640,640),det_thresh=.3); sw=insightface.model_zoo.get_model("/tmp/claude-0/swapmodel/inswapper_128.onnx",providers=["CPUExecutionProvider"])
hy=o.InferenceSession(S+"hyper/hyperswap_1a_256.onnx",so(),providers=["CPUExecutionProvider"]); gp=o.InferenceSession(S+"models/gpen_bfr_256.onnx",so(),providers=["CPUExecutionProvider"]); print([(i.name,i.shape) for i in hy.get_inputs()],[(i.name,i.shape) for i in hy.get_outputs()])
srcs=[max(fa.get(cv2.imread("/home/user/ClaudeCode/verification/fastrestore/src_%s.jpg"%"ab"[i])),key=lambda q:q.det_score) for i in (0,1)]
def grab(p,i): c=cv2.VideoCapture(S+p); c.set(1,i); return c.read()[1]
F=[("front",grab("mv/mouth.mp4",5)),("open mouth",grab("mv/mouth.mp4",30)),("three-quarter",grab("om/side.mp4",5)),("profile 62",grab("om/prof.mp4",10)),("photo",cv2.imread(S+"t1.jpg")),("public clip",grab("mv/smooch.mp4",10))]
rows=[]; T={"ins":[],"hy":[],"gpen":[]}; R=[]
def gpen(c): 
    t=time.perf_counter(); x=(cv2.resize(c,(256,256),interpolation=cv2.INTER_CUBIC)[:,:,::-1].astype(np.float32)/127.5-1).transpose(2,0,1)[None]; y=gp.run(None,{gp.get_inputs()[0].name:x})[0][0]; T["gpen"].append(time.perf_counter()-t); return ((np.clip(y,-1,1)+1)*127.5).transpose(1,2,0)[:,:,::-1].astype(np.uint8)
def back(im,c,M): h,w=im.shape[:2]; IM=cv2.invertAffineTransform(M); m=np.zeros(c.shape[:2],np.float32); n=c.shape[0]; cv2.ellipse(m,(n//2,int(n*.52)),(int(n*.36),int(n*.44)),0,0,360,1,-1); m=cv2.GaussianBlur(m,(0,0),n*.03); W=cv2.warpAffine(m,IM,(w,h))[...,None]; return (im*(1-W)+cv2.warpAffine(c,IM,(w,h),flags=cv2.INTER_CUBIC)*W).clip(0,255).astype(np.uint8)
for nm,im in F:
    f=max(fa.get(im),key=lambda q:(q.bbox[2]-q.bbox[0]))
    for si,s in enumerate(srcs):
        t=time.perf_counter(); a,M=sw.get(im,f,s,paste_back=False); T["ins"].append(time.perf_counter()-t); M2=fal.estimate_norm(f.kps,256) if False else M*2; a2=.74*cv2.resize(a,(256,256),interpolation=cv2.INTER_CUBIC)+.26*gpen(a); a2=a2.astype(np.uint8)
        c=cv2.warpAffine(im,M2,(256,256),borderMode=cv2.BORDER_REPLICATE); x=(c[:,:,::-1].astype(np.float32)/127.5-1).transpose(2,0,1)[None]; t=time.perf_counter(); d={}
        for i in hy.get_inputs(): d[i.name]=x if len(i.shape)==4 else s.normed_embedding.reshape(1,-1).astype(np.float32)
        y=hy.run(None,d); T["hy"].append(time.perf_counter()-t); b=((np.clip(y[0][0],-1,1)+1)*127.5).transpose(1,2,0)[:,:,::-1].astype(np.uint8); r=[nm,si]
        for q in (a2,b):
            g=back(im,q,M2); k=fa.get(g); k=min(k,key=lambda z:np.abs(z.bbox-f.bbox).sum()) if k else None; ed=np.linalg.norm(f.kps[0]-f.kps[4])
            r+= [float(np.dot(k.normed_embedding,s.normed_embedding)),float(np.dot(k.normed_embedding,f.normed_embedding)),float(np.linalg.norm(k.landmark_2d_106[52:72]-f.landmark_2d_106[52:72],axis=1).mean()/ed*100)] if k is not None else [0,0,99]
            r.append(cv2.Laplacian(cv2.cvtColor(q,6)[60:220,60:196],cv2.CV_32F).var())
        R.append(r)
        if si==0: rows.append(np.hstack([c,a2,b]))
        elif nm in("front","open mouth","profile 62"): rows.append(np.hstack([c,a2,b]))
print({k:"%.0f ms"%(np.median(v)*1000) for k,v in T.items()}); print("%-14s %s | today: like photo, like original, lips off %%, detail | hyperswap: same"%("frame","photo"))
for r in R: print("%-14s %d | %.2f %.2f %5.1f %6.0f | %.2f %.2f %5.1f %6.0f"%tuple(r))
m=np.array([r[2:] for r in R]); print("MEAN              | %.2f %.2f %5.1f %6.0f | %.2f %.2f %5.1f %6.0f"%tuple(m.mean(0)))
n=len(rows)//3; cv2.imwrite(S+"hyper/cmp.jpg",np.hstack([np.vstack(rows[i*n:(i+1)*n]) for i in range(3)]))
