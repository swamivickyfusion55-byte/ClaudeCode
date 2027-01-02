import sys,cv2,numpy as np,glob,json
S="/tmp/claude-0/s/646435861116/scratchpad/"; pre=sys.argv[1]; names=sys.argv[3].split(","); idx=[int(v) for v in sys.argv[4].split(",")]; R=[]
for n in names:
    wd="/tmp/claude-0/bench_work/%s_%s"%(pre,n); v=[p for p in glob.glob(wd+"/out/**/*.mp4",recursive=True)]
    if not v: print(n,"no video"); continue
    c=cv2.VideoCapture(v[0]); z=np.load(S+"ex/"+n+"_gt.npz"); T=[]; J=json.load(open(wd+"/trace.json"))["paint"]; al={p["g"]:p for p in J}
    print(n," ".join("%d:%.0f=%s%.2f"%(g,z["pose"][g][0],"" if al.get(g,{}).get("det") else "h",al.get(g,{}).get("alpha",0)) for g in range(0,100,3)))
    for i in range(100):
        ok,f=c.read()
        if i in idx and ok:
            k=z["kps"][i,0].mean(0); s=170; x,y=int(np.clip(k[0]-s-40*(n!="lie"),0,f.shape[1]-2*s)),int(np.clip(k[1]-s,0,f.shape[0]-2*s)); t=cv2.resize(f[y:y+2*s,x:x+2*s],(240,240)); cv2.putText(t,"%d: %.0f a%.1f"%(i,z["pose"][i][0],al.get(i,{}).get("alpha",0)),(5,18),0,.5,(255,255,255),1,cv2.LINE_AA); T.append(t)
    R.append(np.hstack(T))
cv2.imwrite(S+"ex/"+sys.argv[2],np.vstack(R))
