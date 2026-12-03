import json,os
from math import exp,log
from bisect import bisect_left as bl
from itertools import accumulate as acm
LB=['insufficient_data','no_change','sustained_rise','step_stable','spike_recovery']
def qq(v,p=.5):
 return sorted(v)[int(p*len(v))]
def lg(x):
 return log(max(x,1e-12))
def wk(tt,yy,lv,ii):
 while ii and yy[ii-1]>lv:ii-=1
 while ii<len(tt)-1 and yy[ii]<=lv:ii+=1
 return (tt[ii-1]+tt[ii])/2 if ii else tt[0]
def pm(mp,nn,kk):
 e0=min(mp.values());g2=max(e0/(nn-6),1e-9)
 wl=[(tu,exp(-(mp[tu]-e0)/(kk*g2))) for tu in sorted(mp)]
 sm=sum(w for _,w in wl);cu=0
 for j,(tu,w) in enumerate(wl):
  cu+=w
  if cu>=sm/2:return tu if j==0 else tu-(tu-wl[j-1][0])*(cu-sm/2)/w
 return wl[-1][0]
def pw(mp,nn,spn):
 if not mp:return 0.0
 e0=min(mp.values());g2=max(e0/(nn-6),1e-9)
 nr=[tu for tu,v in mp.items() if v<e0+4*g2]
 return (max(nr)-min(nr))/spn if nr else 0.0
def rg(tt,yy,bs):
 mm=len(tt);ev=qq(yy[-3:])
 if ev-bs<=.18:return 0
 ht=bs+max(.1,.4*(ev-bs));rs=mm-1
 while rs>0 and yy[rs]>ht:rs-=1
 if rs>=mm-1:return 0
 cn=sum(yy[j]>ht for j in range(rs+1,mm))
 if cn<2 or cn>5 or (mm-1-rs)-cn>2:return 0
 if tt[-1]-(tt[rs]+tt[rs+1])/2>=7:return 0
 return ev-qq(yy[:rs+1],.9)>.1
def gp(tt,yy,t0,tl):
 mm=len(tt);t2=[x*x for x in tt]
 P=[[0,*acm(v)] for v in ([1]*mm,tt,t2,[x*y for x,y in zip(tt,t2)],[x*x for x in t2],yy,[x*y for x,y in zip(tt,yy)],[x*y for x,y in zip(t2,yy)],[y*y for y in yy])]
 sv=P[5][mm];nv=max(P[8][mm]-sv*sv/mm,1e-9)
 def ff(sb,sbb,sby):
  cb=sbb-sb*sb/mm;c2=sby-sb*sv/mm
  return (max(nv-c2*c2/cb,1e-9),c2/cb) if cb>0 and c2>0 else (None,0)
 vs=vk=vp=9e18;w0=w2=None;ap=0
 kp={};sp={};xp={};kv=[9e18]*3;ku=[None]*3;am=[0]*3;kb=[{},{},{}]
 for c in range(0,mm,max(1,mm//480)):
  tu=tt[c]
  if tu-t0<10 or tl-tu<14:continue
  D=tl-tu
  n,St,Stt,St3,St4,Sy,Sty,St2y=[P[k][mm]-P[k][c] for k in range(8)]
  u=tu*tu
  m1=St-tu*n
  m2=Stt-2*tu*St+u*n
  m3=St3-3*tu*Stt+3*u*St-tu*u*n
  m4=St4-4*tu*St3+6*u*Stt-4*tu*u*St+u*u*n
  y1=Sty-tu*Sy;y2=St2y-2*tu*Sty+u*Sy
  sb=sbb=sby=0
  ix=[c,bl(tt,tu+5),bl(tt,tu+12),bl(tt,tu+57.9),mm]
  for (al,be),i2,j2 in zip([(0,.2),(1,0),(11/9,-1/54),(.15,0)],ix,ix[1:]):
   if j2>i2:
    n2,St2,Stt2,Sy2,Sty2=[P[k][j2]-P[k][i2] for k in (0,1,2,5,6)]
    d1=St2-tu*n2;d2=Stt2-2*tu*St2+u*n2
    sb+=al*n2+be*d1
    sbb+=al*al*n2+2*al*be*d1+be*be*d2
    sby+=al*Sy2+be*(Sty2-tu*Sy2)
  cs=[(0,ff(n,n,Sy),0),(1,ff(m1,m2,y1),0),(1,ff(m2,m4,y2),1),(1,ff(2*m1/D-m2/D/D,4*m2/D/D-4*m3/D**3+m4/D**4,2*y1/D-y2/D/D),2),(2,ff(sb,sbb,sby),0)]
  for f,(s1,amp),ax in cs:
   if s1 is None:continue
   if f==0:
    if s1<vs:vs=s1;w0=tu
    sp[tu]=min(s1,sp.get(tu,9e18))
   elif f==1:
    vk=min(vk,s1);kp[tu]=min(s1,kp.get(tu,9e18));kb[ax][tu]=min(s1,kb[ax].get(tu,9e18))
    if s1<kv[ax]:kv[ax]=s1;ku[ax]=tu;am[ax]=amp
   else:
    if s1<vp:vp=s1;w2=tu;ap=amp
    xp[tu]=min(s1,xp.get(tu,9e18))
 return vs,vk,vp,w0,w2,ap,kp,sp,xp,kv,ku,am,mm,nv,kb
def xf(tt,yy):
 mm=len(tt);yy=[qq(yy[max(0,i-1):i+2]) for i in range(mm)];t0=tt[0];tl=tt[-1]
 sg=max(.02,qq([abs(b-c) for b,c in zip(yy,yy[1:])])/.954)
 ht=max(.13,.85*sg)
 bs=qq(yy[:mm//3],.4)
 vs,vk,vp,w0,w2,ap,kp,sp,xp,kv,ku,am,nn,nv,kb=gp(tt,yy,t0,tl)
 vm=min(vs,vk);spn=max(tl-t0,1)
 ku0=ku[0] or (min(kp,key=kp.get) if kp else None)
 sel=(w0,ku0,w2)[[vs,vk,vp].index(min(vs,vk,vp))]
 c0=min(max(bl(tt,sel),1),mm-1) if sel is not None else mm//2
 pv=qq(yy[max(0,c0-9):],.9);d0=pv-bs
 ow=wk(tt,yy,bs+.15*d0,c0);np0=bl(tt,ow)
 if np0>=4:bs=qq(yy[:np0],.4);d0=pv-bs
 pre=yy[:np0];up=qq(pre,.75) if pre else bs;d2=pv-up;ee=qq(yy[-8:])
 d2c=max(d2,.01)
 im=c0+(mm-c0)//2
 md=qq(yy[max(0,im-3):im+3])
 ef=sum(1 for x in yy[c0:c0+15] if x>up+.5*d2)/max(len(yy[c0:c0+15]),1)
 ws=pw(sp,nn,spn)
 xv=[(ow-t0)/spn,d0,((w2-t0)/spn if w2 else 0),(vs-vk)/nv,lg(vp/nv),lg(kv[0]/kv[2]),lg(vk/nv),lg(vp/vm),lg(vs/nv),ap/sg,(ee-up)/d2c,np0/mm,lg(kv[1]/min(kv[0],kv[2])),((w0-t0)/spn if w0 else 0),lg(vp/vk),lg(vk/vs),ef,((ee-qq(pre,.9))/ht if pre else 0),(qq(yy[-10:],.3)-bs)/max(d0,.01),lg(kv[1]/kv[2]),(md-up)/d2c,d2/sg,(ee-md)/d2c,(qq(yy[-6:])-md)/d2c,am[2]/sg]
 return xv,yy,bs,(kp,sp,xp,kb,kv,ku,am,nn,tt,yy,ow,up,d2,c0,ws,w0,t0,tl)
def pkf(stt):
 kp,sp,xp,kb,kv,ku,am,nn,tt,yy,ow,up,d2,c0,ws,w0,t0,tl=stt
 def pmo(d,k):return pm(d,nn,k) if d else ow
 r1=pmo(kp,14);r6=pmo(kp,6);r30=pmo(kp,30)
 rS=pmo(sp,9);rK=pmo(xp,3);rK8=pmo(xp,8)
 u0=ku[0] if ku[0] is not None else r1
 u1=ku[1] if ku[1] is not None else r1
 u2=ku[2] if ku[2] is not None else r1
 kmn=min(kv);g2v=max(kmn/(nn-6),1e-9)
 wts=[exp(-(kv[i]-kmn)/(8*g2v)) for i in range(3)]
 ma=sum(w*x for w,x in zip(wts,(u0,u1,u2)))/sum(wts)
 w2=wk(tt,yy,up+.2*d2,c0);w3=wk(tt,yy,up+.35*d2,c0)
 pm1=pmo(kb[1],10) if kb[1] else r1
 cx=u0+.2*d2/am[0] if am[0]>1e-9 else u0
 cx=min(max(cx,t0),tl)
 wt={}
 for b in range(3):
  for tu2,v in kb[b].items():wt[tu2]=wt.get(tu2,0)+exp(-(v-kmn)/(8*g2v))
 sm=sum(wt.values());cu=0;mix=r1
 for tu2 in sorted(wt):
  cu+=wt[tu2]
  if cu>=sm/2:mix=tu2;break
 pkv=[rK-w2,w3-r1,ma-r1,cx-r1,r1,ow-r1,pm1,mix,r6,r30,rS,rK8,u1,u2,w0 or ow,w2,r6-r1,u2-u0,ws]
 return pkv,(r1+(ow-r1)/4,(rS+w2)/2,(w2+rK)/2)
def prep(T,V):
 y=[log(v) if v>0 else -30.0 for v in V];n=len(y);z=sorted(y)
 k=max(range(3,n-5),key=lambda i:z[i+1]-z[i]) if n>8 else -1
 sp=z[k+1]-z[k]>.9 and (z[k+1]+z[-1]-z[0]-z[k])/2>1.7
 kept=[i for i in range(n) if y[i]>z[k]] if sp else range(n)
 if sp:
  rem=[i for i in range(n) if y[i]<=z[k]]
  tk=min(T[i] for i in kept);pre=[i for i in rem if T[i]<tk]
  if len(pre)>=6 and T[pre[-1]]-T[pre[0]]>=10 and max(T[i] for i in kept)-tk>=14 and len(kept)>=7 and qq([y[i] for i in kept])-qq([y[i] for i in rem])<2.2:kept=range(n)
 return zip(*[(T[i],y[i]) for i in kept])
def cev(nd,z):
 if type(nd)==tuple and len(nd)==2:return cev(nd[0],z)+cev(nd[1],z)
 while type(nd)==tuple:nd=nd[2] if z[nd[0]]<nd[1] else nd[3]
 return nd
TR=(7,-.086,
 (9,6.54,
  (1,.38,1,(2,.2,1,4)),
  (2,.56,
   (4,-.51,
    (1,0,4,(7,-.37,4,(15,2,4,1))),
    (2,.196,1,(1,.228,1,4))),
   (17,3,(1,0,1,(13,.63,4,3)),3))),
 (24,6.855,
  (1,.3386,1,
   (4,-.1326,
    (2,.54,
     (4,-.26925,4,(1,.712,1,4)),
     (6,-.4,(18,.5217,3,2),1)),
    1)),
  (3,.0147,
   (7,.277,
    (2,.5225,
     (14,-.07,4,(6,-.2209,(10,.8133,4,3),1)),
     (5,.045,(6,-.2346,2,1),3)),
    (15,.02,(5,.098,2,3),3)),
   (8,-.3,
    (3,0,2,(22,.07,(0,.83,(5,.2511,2,(13,.58576,2,3)),0),2)),
    (1,.4692,1,(19,-.0222,0,2))))))
K2=((0,.5960359999999999,
  (0,.28773,
   (36,75.87,
    (29,29.4574,(20,.4811,-4.8,-8.37),-2.62),
    (0,.2229,-13.88,-7.7)),
   (27,5.186,
    (0,.48755,
     (28,28.685,(32,21.794,-2.8,-1),(0,.40323,-15,-3.2)),
     (5,-.03415,-.12,-1.25)),
    (37,52.11,(26,35.769,-6.4,-13),.7))),
  (31,38.778,
   (30,21.356,
    (0,.6854,(27,-.11,3.1,(27,6.76,.25,-2.5)),4.2),
    -2.5),
   (0,.6758,
    (21,12.5777,(42,7.135,(38,72.02,5.4,17.5),2),2),
    (29,58.608,
     (28,13.745,(34,53.059,5,9.6),5),
     (33,106.26,(28,17.349,13.8,8.6),13.3))))),
 (26,18.482,
  (8,-2.064,-1.12,
   (31,30.998,.5,(11,.59,(4,-.6694,2.8,4.6),.75))),
  (32,28.438,
   (35,58.06,
    (16,.41,(5,-.016,1.4,-1.8),(25,-.0075,.75,-10.5)),
    -4.4),
   (3,.13728,
    (14,.3375,
     (10,.84381,-1.25,1.5),
     (30,31.802,(1,1.7242,(4,-1.15858,-.75,-2.13),-5.7),-11.75)),
    (12,.23089,(12,-.0239,(0,.7058,(16,.06,6.75,4.38),-.6),-4.5),2.25)))))
K3=((0,.2163,-6,
  (3,-.07119,2.25,
   (39,59.77,
    (41,.0166,4.1,(23,.04376,3.1,4.5)),
    (26,17.177,(3,-.0111,4,6.5),5.5)))),
 (26,32.5634,
  (25,19.2,
   (11,.50421,(3,-.024832,(2,.37494,-1.5,0),1.62),-1),
   -1.37),
  .5))
K4=((0,.2128,
  (40,15.17,(43,.281,(25,15.89,-5.62,-12.5),-14.4),-1),
  (2,.2416,(25,-10.477,-8,.75),(25,-1.876,1,(9,18.27,-.75,.25)))),
 (2,.24328,-1.63,(0,.5414,0,4.4)))
def C(T,V):
 tt,yy=prep(T,V)
 if len(tt)<15 or tt[-1]-tt[0]<14:return 0,None
 xv,ys,bs,stt=xf(tt,yy)
 if rg(tt,ys,bs):return 0,None
 pkv,bases=pkf(stt)
 z=xv+pkv
 nd=TR
 while type(nd)==tuple:nd=nd[2] if xv[nd[0]]<nd[1] else nd[3]
 if nd==2:return nd,bases[0]-cev(K2,z)
 if nd==3:return nd,bases[1]-cev(K3,z)
 if nd==4:return nd,bases[2]-cev(K4,z)
 return nd,None
din=os.environ.get('MAKEFUN_INPUT_DIR','/input')
dout=os.environ.get('MAKEFUN_OUTPUT_DIR','/output')
os.makedirs(dout,exist_ok=True)
for fn in os.listdir(din):
 with open(din+'/'+fn) as fh:dd=json.load(fh)
 kk,oo=C(dd['timestamps'],dd['values'])
 with open(dout+'/'+fn[:-3]+'.out','w') as fh:json.dump({'label':LB[kk],'onset_time':oo},fh)
