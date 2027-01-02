import cv2,glob,json,numpy as np
S="/tmp/claude-0/s/646435861116/scratchpad/ex/"; R=[]
for t,n in (("ex0_up","up"),("ex0_lie","lie")):
    v=glob.glob("/tmp/claude-0/bench_work/%s/out/**/*.mp4"%t,recursive=True)
    if not v: continue
    c=cv2.VideoCapture(v[0]); z=np.load(S+n+"_gt.npz"); sc=c.get(4)/(2.0*z["a"].shape[-2]); T=[]
    for i in range(100):
        ok,f=c.read()
        if ok and i in (0,6,8,10,12,15,30,45,49,52,56):
            m=z["kps"][i,0].mean(0)*sc; r=int(185*sc); x,y=[int(np.clip(m[q]-r-(25*sc if (q==0)==(n=="up") else 0),0,f.shape[1-q]-2*r)) for q in (0,1)]
            g=cv2.resize(f[y:y+2*r,x:x+2*r],(230,230),interpolation=cv2.INTER_CUBIC); cv2.putText(g,"%d: %.0f deg"%(i,z["pose"][i][0]),(5,18),0,.5,(255,255,255),1,cv2.LINE_AA); T.append(g)
    R.append(np.hstack(T))
cv2.imwrite(S+"o260.jpg",np.vstack(R)); print(len(R))
