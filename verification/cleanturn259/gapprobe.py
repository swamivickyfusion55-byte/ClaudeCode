import sys,types,numpy as np,cv2,warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"/home/user/ClaudeCode/v11.2.259_CleanTurn"); import swap_engine as E
import onnxruntime as ort; from insightface.app import FaceAnalysis
S="/tmp/claude-0/s/646435861116/scratchpad/"; o=ort.SessionOptions(); o.intra_op_num_threads=1
fa=FaceAnalysis("buffalo_l",allowed_modules=["detection","landmark_3d_68"],providers=["CPUExecutionProvider"],sess_options=o); fa.prepare(ctx_id=-1,det_size=(480,480),det_thresh=0.28); E._TURN["m"]=fa.models["landmark_3d_68"]
import time; tt=[]
for spec in sys.argv[1:]:
    n,st=spec.split(":"); flip=n.endswith("~"); n=n.rstrip("~"); c=cv2.VideoCapture(S+n+".mp4"); z=np.load(S+n+"_gt.npz"); out=[]; i=-1; bad=0
    while True:
        ok,f=c.read(); i+=1
        if not ok or i>=len(z["kps"]): break
        if i%int(st): continue
        if flip: f=cv2.flip(f,1).copy()
        for h in range(z["kps"].shape[1]):
            k=z["kps"][i,h].astype(float).copy(); H=np.linalg.norm(k[3:].mean(0)-k[:2].mean(0))
            if flip: k[:,0]=f.shape[1]-1-k[:,0]; k=k[[1,0,2,4,3]]
            F=types.SimpleNamespace(kps=k,bbox=np.r_[k.mean(0)-H*np.array([.75,1.3]),k.mean(0)+H*np.array([.75,1.3])]); p=E.turn_pose(f,F); t=time.time(); g=E.eye_gap(f,F,fa.det_model); tt.append(time.time()-t)
            y=float(np.atleast_1d(z["pose"][i])[0]) if "pose" in z.files and z["pose"].ndim==2 else float("nan")
            A=None if g is None else (g<=-.01)
            out.append("%.0f/%s%s"%(y,"--" if g is None else "%.2f"%g,"*" if A else ""))
    print(n+("~" if flip else ""),"(true turn / gap, *=away):"," ".join(out),flush=True)
print("ms per reading (loaded machine)",round(1000*float(np.median(tt))))
