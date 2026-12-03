import os,json
from math import log,exp
from bisect import bisect_left as BL
from itertools import accumulate as AC
L=len
S=sorted
R=range
Q=lambda a,p=.5:S(a)[int(p*L(a))]
LB='insufficient_data no_change sustained_rise step_stable spike_recovery'.split()
INS=(0,None)
E9=9e18
lg=lambda x:log(max(x,1e-12))
def W(t,s,lv,i):
 while i and s[i-1]>lv:
  i-=1
 while i<L(t)-1 and s[i]<=lv:
  i+=1
 return(t[i-1]+t[i])/2 if i else t[0]
def PM(pf,q,k):
 e0=min(pf.values())
 g2=max(e0/(q-6),1e-9)
 ws=[(tau,exp(-(pf[tau]-e0)/(k*g2)))for tau in S(pf)]
 tot=sum((w for _,w in ws))
 ac=0
 for j,(tau,w)in enumerate(ws):
  ac+=w
  if ac>=tot/2:
   return tau if j==0 else tau-(tau-ws[j-1][0])*(ac-tot/2)/w
 return ws[-1][0]
def PW(pf,q,span):
 if not pf:
  return .0
 e0=min(pf.values())
 g2=max(e0/(q-6),1e-9)
 near=[tau for tau,v in pf.items()if v<e0+4*g2]
 return(max(near)-min(near))/span if near else .0
def RC(t,s,a,B):
 m=L(t)
 ev=Q(a[-3:])
 if ev-B<=.18:
  return 0
 thr=B+max(.1,.4*(ev-B))
 rs=m-1
 while rs>0 and a[rs]>thr:
  rs-=1
 if rs>=m-1:
  return 0
 cnt=sum((a[j]>thr for j in R(rs+1,m)))
 if cnt<2 or cnt>5 or m-1-rs-cnt>2:
  return 0
 if t[-1]-(t[rs]+t[rs+1])/2>=7:
  return 0
 return ev-Q(s[:rs+1],.9)>.1
def G(t,a,t0,tl):
 m=L(t)
 t2=[x*x for x in t]
 P=[[0,*AC(v)]for v in([1]*m,t,t2,[x*y for x,y in zip(t,t2)],[x*x for x in t2],a,[x*y for x,y in zip(t,a)],[x*y for x,y in zip(t2,a)],[y*y for y in a])]
 Sv=P[5][m]
 cv=max(P[8][m]-Sv*Sv/m,1e-9)
 def F(sb,sbb,sby):
  cb=sbb-sb*sb/m
  cv2=sby-sb*Sv/m
  return(max(cv-cv2*cv2/cb,1e-9),cv2/cb)if cb>0 and cv2>0 else(None,0)
 se=ke=pe=E9
 st=pt=None
 pa=0
 pf={}
 sf={}
 pp={}
 km=[E9]*3
 kt=[None]*3
 ka=[0]*3
 ac_=0
 pfb=[{},{},{}]
 for c in R(0,m,max(1,m//480)):
  tau=t[c]
  if tau-t0<10 or tl-tau<14:
   continue
  D=tl-tau
  n,St,Stt,St3,St4,Sy,Sty,St2y=[P[k][m]-P[k][c]for k in R(8)]
  u=tau*tau
  m1=St-tau*n
  m2=Stt-2*tau*St+u*n
  m3=St3-3*tau*Stt+3*u*St-tau*u*n
  m4=St4-4*tau*St3+6*u*Stt-4*tau*u*St+u*u*n
  y1=Sty-tau*Sy
  y2=St2y-2*tau*Sty+u*Sy
  sb=sbb=sby=0
  ix=[c,BL(t,tau+5),BL(t,tau+12),BL(t,tau+57.9),m]
  for(al,be),i2,j2 in zip([(0,.2),(1,0),(11/9,-1/54),(.15,0)],ix,ix[1:]):
   if j2>i2:
    n2,St2,Stt2,Sy2,Sty2=[P[k][j2]-P[k][i2]for k in(0,1,2,5,6)]
    d1=St2-tau*n2
    d2=Stt2-2*tau*St2+u*n2
    sb+=al*n2+be*d1
    sbb+=al*al*n2+2*al*be*d1+be*be*d2
    sby+=al*Sy2+be*(Sty2-tau*Sy2)
  cs=[(0,F(n,n,Sy),0),(1,F(m1,m2,y1),0),(1,F(m2,m4,y2),1),(1,F(2*m1/D-m2/D/D,4*m2/D/D-4*m3/D**3+m4/D**4,2*y1/D-y2/D/D),2),(2,F(sb,sbb,sby),0)]
  for f,(s1,amp),aux in cs:
   if s1 is None:
    continue
   if f==0:
    if s1<se:
     se=s1
     st=tau
     ac_=amp
    sf[tau]=min(s1,sf.get(tau,E9))
   elif f==1:
    ke=min(ke,s1)
    pf[tau]=min(s1,pf.get(tau,E9))
    pfb[aux][tau]=min(s1,pfb[aux].get(tau,E9))
    if s1<km[aux]:
     km[aux]=s1
     kt[aux]=tau
     ka[aux]=amp
   else:
    if s1<pe:
     pe=s1
     pt=tau
     pa=amp
    pp[tau]=min(s1,pp.get(tau,E9))
 return(se,ke,pe,st,pt,pa,pf,sf,pp,km,kt,ka,ac_,m,cv,pfb)
def FE(t,a):
 m=L(t)
 a=[Q(a[max(0,i-1):i+2])for i in R(m)]
 s=a
 t0=t[0]
 tl=t[-1]
 g=max(.02,Q([abs(b-c)for b,c in zip(a,a[1:])])/.954)
 th=max(.13,.85*g)
 B=Q(s[:m//3],.4)
 F=G(t,a,t0,tl)
 se,ke,pe,st,pt,pa,pf,sf,pp,km,kt,ka,ac_,q,nul,pfb=F
 mn=min(se,ke)
 span=max(tl-t0,1)
 ktau=kt[0]or(min(pf,key=pf.get)if pf else None)
 tau=(st,ktau,pt)[[se,ke,pe].index(min(se,ke,pe))]
 ci=min(max(BL(t,tau),1),m-1)if tau is not None else m//2
 Pv=Q(s[max(0,ci-9):],.9)
 e=Pv-B
 o=W(t,s,B+.15*e,ci)
 np_=BL(t,o)
 if np_>=4:
  B=Q(s[:np_],.4)
  e=Pv-B
 pr=s[:np_]
 U=Q(pr,.75)if pr else B
 e2=Pv-U
 E=Q(s[-8:])
 e2c=max(e2,.01)
 mi=ci+(m-ci)//2
 mid=Q(s[max(0,mi-3):mi+3])
 wpf=PW(pf,q,span)
 wsf=PW(sf,q,span)
 wpp=PW(pp,q,span)
 earlyfrac=sum((1 for x in s[ci:ci+15]if x>U+.5*e2))/max(L(s[ci:ci+15]),1)
 X=[(o-t0)/span,e,(pt-t0)/span if pt else 0,(se-ke)/nul,lg(pe/nul),lg(km[0]/km[2]),lg(ke/nul),lg(pe/mn),lg(se/nul),pa/g,(E-U)/e2c,np_/m,lg(km[1]/min(km[0],km[2])),(st-t0)/span if st else 0,lg(pe/ke),lg(ke/se),earlyfrac,(E-Q(pr,.9))/th if pr else 0,(Q(s[-10:],.3)-B)/max(e,.01),lg(km[1]/km[2]),(mid-U)/e2c,e2/g,(E-mid)/e2c,(Q(s[-6:])-mid)/e2c,ka[2]/g]
 return(X,(F,t,s,B,g,o,np_,U,e2,ci,(wpf,wsf,wpp)))
def PACK(ctx):
 F,t,s,B,g,o,np_,U,e2,ci,wids=ctx
 se,ke,pe,st,pt,pa,pf,sf,pp,km,kt,ka,ac_,q,nul,pfb=F
 t0=t[0]
 tl=t[-1]
 def PMO(d,k):
  return PM(d,q,k)if d else o
 pmr=PMO(pf,14)
 pmr6=PMO(pf,6)
 pmr30=PMO(pf,30)
 pms=PMO(sf,9)
 pmk=PMO(pp,3)
 pmk8=PMO(pp,8)
 tk=kt[0]if kt[0]is not None else pmr
 td=kt[1]if kt[1]is not None else pmr
 ts=kt[2]if kt[2]is not None else pmr
 kmin=min(km)
 g2v=max(kmin/(q-6),1e-9)
 wts=[exp(-(km[i]-kmin)/(8*g2v))for i in R(3)]
 ma=sum((w*x for w,x in zip(wts,(tk,td,ts))))/sum(wts)
 wk=[W(t,s,U+f*e2,ci)for f in(.1,.2,.35,.5)]
 pm1=PMO(pfb[1],10)if pfb[1]else pmr
 cxk=tk+.2*e2/ka[0]if ka[0]>1e-9 else tk
 cxk=min(max(cxk,t0),tl)
 wt={}
 for b in R(3):
  for tau2,v in pfb[b].items():
   wt[tau2]=wt.get(tau2,0)+exp(-(v-kmin)/(8*g2v))
 tot=sum(wt.values())
 ac=0
 pmix=pmr
 for tau2 in S(wt):
  ac+=wt[tau2]
  if ac>=tot/2:
   pmix=tau2
   break
 pk=[pmk-wk[1],wk[2]-pmr,ma-pmr,cxk-pmr,pmr,o-pmr,pm1,pmix,pmr6,pmr30,pms,pmk8,td,ts,st or o,wk[1],pmr6-pmr,ts-tk,wids[1]]
 return(pk,(pmr,pms,pmk,wk[1]))
TR=(7,-.086,(9,6.54,(1,.38,1,(2,.2,1,4)),(2,.56,(4,-.51,(1,0,4,(7,-.37,4,(15,2,4,1))),(2,.196,1,(1,.228,1,4))),(17,3,(1,0,1,(13,.63,4,3)),3))),(24,6.855,(1,.3386,1,(4,-.1326,(2,.54,(4,-.26925,4,(1,.712,1,4)),(6,-.4,(18,.5217,3,2),1)),1)),(3,.0147,(7,.277,(2,.5225,(14,-.07,4,(6,-.2209,(10,.8133,4,3),1)),(5,.045,(6,-.2346,2,1),3)),(15,.02,(5,.098,2,3),3)),(8,-.3,(3,0,2,(22,.07,(0,.83,(5,.2511,2,(13,.58576,2,3)),0),2)),(1,.4692,1,(19,-.0222,0,2))))))
C2=((0,.5960359999999999,(0,.28773,(36,75.87,(29,29.4574,(20,.4811,-4.8,-8.37),-2.62),(0,.2229,-13.88,-7.7)),(27,5.186,(0,.48755,(28,28.685,(32,21.794,-2.8,-1),(0,.40323,-15,-3.2)),(5,-.03415,-.12,-1.25)),(37,52.11,(26,35.769,-6.4,-13),.7))),(31,38.778,(30,21.356,(0,.6854,(27,-.11,3.1,(27,6.76,.25,-2.5)),4.2),-2.5),(0,.6758,(21,12.5777,(42,7.135,(38,72.02,5.4,17.5),2),2),(29,58.608,(28,13.745,(34,53.059,5,9.6),5),(33,106.26,(28,17.349,13.8,8.6),13.3))))),(26,18.482,(8,-2.064,-1.12,(31,30.998,.5,(11,.59,(4,-.6694,2.8,4.6),.75))),(32,28.438,(35,58.06,(16,.41,(5,-.016,1.4,-1.8),(25,-.0075,.75,-10.5)),-4.4),(3,.13728,(14,.3375,(10,.84381,-1.25,1.5),(30,31.802,(1,1.7242,(4,-1.15858,-.75,-2.13),-5.7),-11.75)),(12,.23089,(12,-.0239,(0,.7058,(16,.06,6.75,4.38),-.6),-4.5),2.25)))))
C3=((0,.2163,-6,(3,-.07119,2.25,(39,59.77,(41,.0166,4.1,(23,.04376,3.1,4.5)),(26,17.177,(3,-.0111,4,6.5),5.5)))),(26,32.5634,(25,19.2,(11,.50421,(3,-.024832,(2,.37494,-1.5,0),1.62),-1),-1.37),.5))
C4=((0,.2128,(40,15.17,(43,.281,(25,15.89,-5.62,-12.5),-14.4),-1),(2,.2416,(25,-10.477,-8,.75),(25,-1.876,1,(9,18.27,-.75,.25)))),(2,.24328,-1.63,(0,.5414,0,4.4)))
def CR(nd,x):
 if type(nd)==tuple and len(nd)==2:
  return CR(nd[0],x)+CR(nd[1],x)
 while type(nd)==tuple:
  nd=nd[2]if x[nd[0]]<nd[1]else nd[3]
 return nd
def BA(T,V):
 y=[log(v)if v>0 else-30.0 for v in V]
 n=L(y)
 z=S(y)
 k=max(R(3,n-5),key=lambda i:z[i+1]-z[i])if n>8 else-1
 sp=z[k+1]-z[k]>.9 and(z[k+1]+z[-1]-z[0]-z[k])/2>1.7
 kept=[i for i in R(n)if y[i]>z[k]]if sp else R(n)
 if sp:
  rem=[i for i in R(n)if y[i]<=z[k]]
  tk=min((T[i]for i in kept))
  pre=[i for i in rem if T[i]<tk]
  if L(pre)>=6 and T[pre[-1]]-T[pre[0]]>=10 and(max((T[i]for i in kept))-tk>=14)and(L(kept)>=7)and(Q([y[i]for i in kept])-Q([y[i]for i in rem])<2.2):
   kept=R(n)
 return zip(*[(T[i],y[i])for i in kept])
def C(T,V):
 t,a=BA(T,V)
 if L(t)<15 or t[-1]-t[0]<14:
  return INS
 X,ctx=FE(t,a)
 if RC(ctx[1],ctx[2],ctx[2],ctx[3]):
  return INS
 pk,aux=PACK(ctx)
 Z=X+pk
 nd=TR
 while type(nd)==tuple:
  nd=nd[2]if X[nd[0]]<nd[1]else nd[3]
 pmr,pms,pmk,wk1=aux
 o=ctx[5]
 if nd==2:
  return(nd,pmr+(o-pmr)/4-CR(C2,Z))
 if nd==3:
  return(nd,(pms+wk1)/2-CR(C3,Z))
 if nd==4:
  return(nd,(wk1+pmk)/2-CR(C4,Z))
 return(nd,None)
I=os.getenv('MAKEFUN_INPUT_DIR','/input')
O=os.getenv('MAKEFUN_OUTPUT_DIR','/output')
os.makedirs(O,exist_ok=True)
for f in os.listdir(I):
 d=json.load(open(I+'/'+f))
 k,o=C(d['timestamps'],d['values'])
 json.dump({'label':LB[k],'onset_time':o},open(O+'/'+f[:-3]+'.out','w'))