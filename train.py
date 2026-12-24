import cv2 as cv, mediapipe as mp, numpy as np, zipfile,string, time
import sys
from recognizer import ROOT, Classifier
z=zipfile.ZipFile(sys.argv[1])
hands=mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=1,min_detection_confidence=.27)
data=[]
for a in string.ascii_uppercase:
 if a in 'JZ':continue
 for i in list(range(4,3001,23))+list(range(15,3001,23)):
  name=f'asl_alphabet_train/asl_alphabet_train/{a}/{a}{i}.jpg'
  im=cv.imdecode(np.frombuffer(z.read(name),np.uint8),1)
  im=cv.copyMakeBorder(im,26,26,26,26,cv.BORDER_REPLICATE)
  r=hands.process(cv.cvtColor(im,cv.COLOR_BGR2RGB))
  if r.multi_hand_landmarks:
   p=np.array([[v.x,v.y,v.z] for v in r.multi_hand_landmarks[0].landmark])
   data.append((a,i,p))
 print(a,len(data),flush=True)
hands.close()
a=np.array([d[0] for d in data])
i=np.array([d[1] for d in data])
p=np.array([d[2] for d in data])
test=(i//23)%5==2
np.savez_compressed(ROOT/'model.npz',points=p[~test].astype('f'),labels=a[~test])
m=Classifier()
m.custom.clear()
m.build()
out=np.array([m.predict(q) for q in p[test]])
print('Correct / detected test hands:',sum(out==a[test]),len(out))
