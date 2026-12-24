from collections import deque, Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
TIPS = [4, 8, 12, 16, 20]
PAIRS = np.triu_indices(21, 1)

def scale(p):
    return max(1e-6, np.mean(np.linalg.norm(p[[5,9,13,17]] - p[0], axis=1)))

def features(p):
    # Keep orientation (G/Q and K/P), remove translation and scale.
    q = (p-p[0])/scale(p)
    q[:,2] *= .58
    distances = np.linalg.norm(q[PAIRS[0]]-q[PAIRS[1]],axis=1)
    fingers = q[TIPS]-q[np.array(TIPS)-3]
    thumb = q[4]-q[[5,6,9,10,13,14,17,18]]
    return np.concatenate([q.flatten()*.65,distances*.48,
                           fingers.flatten(),thumb.flatten()*.85]).astype('f')

class Classifier:
    def __init__(self):
        self.path=ROOT/'personal.npz'
        with np.load(ROOT/'model.npz') as m:
            self.base=m['points'],m['labels']
        self.custom={}
        if self.path.exists():
            with np.load(self.path) as f:
                self.custom={k:f[k] for k in f.files}
        self.build()

    def build(self):
        points,labels=self.base
        rows=list(points)
        names=list(labels)
        weights=[1.]*len(rows)
        for a,batch in self.custom.items():
            rows.extend(batch)
            names.extend([a]*len(batch))
            weights.extend([.36]*len(batch))
        self.X=np.array([features(p) for p in rows])
        self.norm=(self.X*self.X).sum(1)
        self.names=np.array(names)
        self.weights=np.array(weights,dtype='f')

    def learn(self,a,batch):
        self.custom[a]=np.array(batch)
        np.savez_compressed(self.path,**self.custom)
        self.build()

    def classify(self, p):
        # Try small wrist rotations and both mirror orientations.
        q = (p-p[0])/scale(p)
        variants = []
        for angle in (0, .30, -.30):
            c, s = np.cos(angle), np.sin(angle)
            r = q @ np.array([[c,s,0],[-s,c,0],[0,0,1]])
            variants.extend((features(r),features(r*[-1,1,1])))
        v = np.array(variants)
        d = self.norm[:,None] + (v*v).sum(1) - 2*(self.X @ v.T)
        d[:,2:] += .12
        d = np.maximum(0,d.min(1))*self.weights
        top = np.argpartition(d,6)[:7]
        votes = Counter()
        for j in top:
            votes[str(self.names[j])] += 1/(.02+float(d[j]))**2
        label, count = votes.most_common(1)[0]
        nearest = float(d[top].min())
        # Reduce agreement for poses far outside the reference set.
        score = count/sum(votes.values()) * min(1., 3.0/max(.01,nearest))
        if self.custom and self.weights[top].min()<1 and nearest<.48:
            return label,score
        hint, strength = anatomy(q)
        if hint and (hint==label or score<.68):
            if hint==label:
                score=max(score,strength)
            elif strength>.5:
                return hint,strength
        return label,score

    def predict(self,p):
        label,score=self.classify(p)
        return label if score>.5 else '?'


def anatomy(q):
    # Palm-relative measurements for the upright signs on the supplied chart.
    if q[9,1]>-.58:
        return '',0.
    base=q[[5,9,13,17]]
    rise=(base-q[[8,12,16,20]])[:,1]
    i,m,r,l=rise
    thumb=np.linalg.norm(q[4]-q[12])
    if l>.50 and max(i,m,r)<.22 and thumb<.63:
        return 'I',min(.96,l)
    if max(m,r,l)<.36 and thumb<.60:
        bend=np.linalg.norm(q[8]-q[5])/max(.001,np.linalg.norm(np.diff(q[5:9],axis=0),axis=1).sum())
        if i>.66 and bend>.90:
            return 'D',min(.96,i)
        if .12<i<.85 and bend<.87 and q[6,1]<q[5,1]-.25 and q[8,1]>q[7,1]+.02:
            return 'X',min(.9,1.55-bend)
    axis=q[17,:2]-q[5,:2]
    if max(rise)<.18 and np.linalg.norm(axis)>.48:
        # Location of thumb tip between the knuckles, index to little finger.
        along=(q[4,:2]-q[5,:2])@axis/(axis@axis)
        height=q[5,1]+along*axis[1]-q[4,1]
        if -.07<height<.35 and q[4,1]<q[3,1]-.05:
            if .04<along<.30 and q[4,1]<q[8,1]-.08:
                return 'T',.76
            if .71<along<1.09 and q[4,1]<q[16,1]-.04:
                return 'M',.78
    return '',0.


class Motion:
    def __init__(self):
        self.history=deque()
        self.confidence=0.
        self.until=0
        self.result=''
        self.trail=[]

    def update(self,p,label,t):
        if t<self.until:
            return self.result
        h=self.history
        s=scale(p)
        extended=lambda i: np.linalg.norm(p[i]-p[i-3])>.68*s
        kind='J' if label=='I' or (extended(20) and not extended(8)) else (
            'Z' if label in ('D','X') or (extended(8) and not extended(12)) else '')
        h.append((t,p,kind,s))
        while t-h[0][0]>1.7:
            h.popleft()
        self.trail=[]
        for j,(start,first,k,size) in enumerate(h):
            if not k or t-start<.28: continue
            tip=20 if k=='J' else 8
            a=np.array([row[1][tip,:2] for row in list(h)[j:]])
            x,y=((a-a[0])/size).T
            if k=='J':
                bottom=y.argmax()
                ok=(y[bottom]>.63 and abs(x[bottom])<.75 and
                    abs(x[-1]-x[bottom])>.29 and y[bottom]-y[-1]>.15)
            else:
                ok=False
                for sign in (1,-1):
                    u=x*sign
                    for b in np.where((u>.54)&(abs(y)<.34))[0]:
                        c=b+np.argmin(u[b:])
                        if u[b]-u[c]>.46 and y[c]-y[b]>.31 and u[-1]-u[c]>.48 and abs(y[-1]-y[c])<.36:
                            ok=True
                            break
                    if ok: break
            if ok:
                if k=='J':
                    extent=min(y[bottom]/.63,abs(x[-1]-x[bottom])/.29,(y[bottom]-y[-1])/.15)
                else:
                    extent=min(u[b]/.54,(u[b]-u[c])/.46,(y[c]-y[b])/.31,(u[-1]-u[c])/.48)
                self.confidence=min(.99,float(extent)*.5)
                if self.confidence<=.5:
                    continue
                self.until=t+1.15
                self.result=k
                self.trail=a
                h.clear()
                return k
        return ''
