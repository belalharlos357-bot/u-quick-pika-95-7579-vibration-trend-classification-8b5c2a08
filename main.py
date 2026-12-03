import os,json;from math import log,exp;from bisect import bisect_left as BL;from itertools import accumulate as AC;L=len;S=sorted;R=range;Q=lambda a,p=.5:S(a)[int(p*L(a))];LB='insufficient_data no_change sustained_rise step_stable spike_recovery'.split();INS=(0,None);lg=lambda x:log(max(x,1e-12))
def W(t,s,lv,i):
 while i and s[i-1]>lv:
  i-=1
 while i<L(t)-1 and s[i]<=lv:
  i+=1
 return(t[i-1]+t[i])/2 if i else t[0]
def PM(pf,q,k):
 e0=min(pf.values());g2=max(e0/(q-6),1e-9);ws=[(tau,exp(-(pf[tau]-e0)/(k*g2)))for tau in S(pf)];tot=sum((w for _,w in ws));ac=0
 for j,(tau,w)in enumerate(ws):
  ac+=w
  if ac>=tot/2:
   return tau if j==0 else tau-(tau-ws[j-1][0])*(ac-tot/2)/w
 return ws[-1][0]
def PW(pf,q,span):
 if not pf:
  return .0
 e0=min(pf.values());g2=max(e0/(q-6),1e-9);near=[tau for tau,v in pf.items()if v<e0+4*g2];return(max(near)-min(near))/span if near else .0
def RC(t,s,a,B):
 m=L(t);ev=Q(a[-3:])
 if ev-B<=.18:
  return 0
 thr=B+max(.1,.4*(ev-B));rs=m-1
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
 m=L(t);t2=[x*x for x in t];P=[[0,*AC(v)]for v in([1]*m,t,t2,[x*y for x,y in zip(t,t2)],[x*x for x in t2],a,[x*y for x,y in zip(t,a)],[x*y for x,y in zip(t2,a)],[y*y for y in a])];Sv=P[5][m];cv=max(P[8][m]-Sv*Sv/m,1e-9)
 def F(sb,sbb,sby):
  cb=sbb-sb*sb/m;cv2=sby-sb*Sv/m;return(max(cv-cv2*cv2/cb,1e-9),cv2/cb)if cb>0 and cv2>0 else(None,0)
 se=ke=pe=9e18;st=pt=None;pa=0;pf={};sf={};pp={};km=[9e18]*3;kt=[None]*3;ka=[0]*3;ac_=0;pfb=[{},{},{}]
 for c in R(0,m,max(1,m//480)):
  tau=t[c]
  if tau-t0<10 or tl-tau<14:
   continue
  D=tl-tau;n,St,Stt,St3,St4,Sy,Sty,St2y=[P[k][m]-P[k][c]for k in R(8)];u=tau*tau;m1=St-tau*n;m2=Stt-2*tau*St+u*n;m3=St3-3*tau*Stt+3*u*St-tau*u*n;m4=St4-4*tau*St3+6*u*Stt-4*tau*u*St+u*u*n;y1=Sty-tau*Sy;y2=St2y-2*tau*Sty+u*Sy;sb=sbb=sby=0;ix=[c,BL(t,tau+5),BL(t,tau+12),BL(t,tau+57.9),m]
  for(al,be),i2,j2 in zip([(0,.2),(1,0),(11/9,-1/54),(.15,0)],ix,ix[1:]):
   if j2>i2:
    n2,St2,Stt2,Sy2,Sty2=[P[k][j2]-P[k][i2]for k in(0,1,2,5,6)];d1=St2-tau*n2;d2=Stt2-2*tau*St2+u*n2;sb+=al*n2+be*d1;sbb+=al*al*n2+2*al*be*d1+be*be*d2;sby+=al*Sy2+be*(Sty2-tau*Sy2)
  cs=[(0,F(n,n,Sy),0),(1,F(m1,m2,y1),0),(1,F(m2,m4,y2),1),(1,F(2*m1/D-m2/D/D,4*m2/D/D-4*m3/D**3+m4/D**4,2*y1/D-y2/D/D),2),(2,F(sb,sbb,sby),0)]
  for f,(s1,amp),aux in cs:
   if s1 is None:
    continue
   if f==0:
    if s1<se:
     se=s1;st=tau;ac_=amp
    sf[tau]=min(s1,sf.get(tau,9e18))
   elif f==1:
    ke=min(ke,s1);pf[tau]=min(s1,pf.get(tau,9e18));pfb[aux][tau]=min(s1,pfb[aux].get(tau,9e18))
    if s1<km[aux]:
     km[aux]=s1;kt[aux]=tau;ka[aux]=amp
   else:
    if s1<pe:
     pe=s1;pt=tau;pa=amp
    pp[tau]=min(s1,pp.get(tau,9e18))
 return(se,ke,pe,st,pt,pa,pf,sf,pp,km,kt,ka,ac_,m,cv,pfb)
def FE(t,a):
 m=L(t);a=[Q(a[max(0,i-1):i+2])for i in R(m)];s=a;t0=t[0];tl=t[-1];g=max(.02,Q([abs(b-c)for b,c in zip(a,a[1:])])/.954);th=max(.13,.85*g);B=Q(s[:m//3],.4);F=G(t,a,t0,tl);se,ke,pe,st,pt,pa,pf,sf,pp,km,kt,ka,ac_,q,nul,pfb=F;mn=min(se,ke);span=max(tl-t0,1);ktau=kt[0]or(min(pf,key=pf.get)if pf else None);tau=(st,ktau,pt)[[se,ke,pe].index(min(se,ke,pe))];ci=min(max(BL(t,tau),1),m-1)if tau is not None else m//2;Pv=Q(s[max(0,ci-9):],.9);e=Pv-B;o=W(t,s,B+.15*e,ci);np_=BL(t,o)
 if np_>=4:
  B=Q(s[:np_],.4);e=Pv-B
 pr=s[:np_];U=Q(pr,.75)if pr else B;e2=Pv-U;E=Q(s[-8:]);e2c=max(e2,.01);mi=ci+(m-ci)//2;mid=Q(s[max(0,mi-3):mi+3]);wpf=PW(pf,q,span);wsf=PW(sf,q,span);wpp=PW(pp,q,span);Dpost=max(tl-t[ci],1);th3=max((m-ci)//3,2)
 def slope(ts,ys):
  n=L(ts)
  if n<3:
   return .0
  mt=sum(ts)/n;my=sum(ys)/n;den=sum(((x-mt)**2 for x in ts));return sum(((x-mt)*(y-my)for x,y in zip(ts,ys)))/den if den>0 else .0
 eslope=slope(t[ci:ci+th3],s[ci:ci+th3])*Dpost/e2c;earlyfrac=sum((1 for x in s[ci:ci+15]if x>U+.5*e2))/max(L(s[ci:ci+15]),1);X=[lg(se/nul),lg(ke/nul),lg(pe/nul),lg(pe/mn),pa/g,(E-Q(pr,.9))/th if pr else 0,np_/m,e,(o-t0)/span,lg(km[1]/min(km[0],km[2])),(pt-t0)/span if pt else 0,(st-t0)/span if st else 0,lg(pe/ke),(se-ke)/nul,lg(km[0]/km[2]),lg(ke/se),e2/g,(E-mid)/e2c,eslope,earlyfrac,ka[2]/g];return(X,(F,t,s,B,g,o,np_,U,e2,ci,(wpf,wsf,wpp)))
def PACK(ctx):
 F,t,s,B,g,o,np_,U,e2,ci,wids=ctx;se,ke,pe,st,pt,pa,pf,sf,pp,km,kt,ka,ac_,q,nul,pfb=F;t0=t[0];tl=t[-1]
 def PMO(d,k):
  return PM(d,q,k)if d else o
 pmr=PMO(pf,14);pmr6=PMO(pf,6);pmr30=PMO(pf,30);pms=PMO(sf,9);pmk=PMO(pp,3);pmk8=PMO(pp,8);tk=kt[0]if kt[0]is not None else pmr;td=kt[1]if kt[1]is not None else pmr;ts=kt[2]if kt[2]is not None else pmr;kmin=min(km);g2v=max(kmin/(q-6),1e-9);wts=[exp(-(km[i]-kmin)/(8*g2v))for i in R(3)];ma=sum((w*x for w,x in zip(wts,(tk,td,ts))))/sum(wts);wk=[W(t,s,U+f*e2,ci)for f in(.1,.2,.35,.5)];pm1=PMO(pfb[1],10)if pfb[1]else pmr;cxk=tk+.2*e2/ka[0]if ka[0]>1e-9 else tk;cxk=min(max(cxk,t0),tl);wt={}
 for b in R(3):
  for tau2,v in pfb[b].items():
   wt[tau2]=wt.get(tau2,0)+exp(-(v-kmin)/(8*g2v))
 tot=sum(wt.values());ac=0;pmix=pmr
 for tau2 in S(wt):
  ac+=wt[tau2]
  if ac>=tot/2:
   pmix=tau2;break
 pk=[pmr,pmr6,pmr30,pms,pmk8,td,ts,st or o,wk[1],o-pmr,pm1,pmix,ma-pmr,wk[2]-pmr,pmk-wk[1],ts-tk,cxk-pmr,wids[1]];return(pk,(pmr,pms,pmk,wk))
TR=(3,-.086,(4,6.51,(7,.38,1,(10,.2,1,4)),(10,.56,(2,-.43,(7,0,4,(3,-.37,4,(15,2,4,1))),(10,.196,1,(7,.228,1,4))),(5,3,(7,0,1,(11,.63,4,3)),3))),(20,6.825,(7,.332,1,(2,-.1326,(10,.54,(2,-.315,4,(7,.712,1,4)),(1,-.4,2,1)),1)),(13,.014700000000000001,(3,.26,(10,.55,(12,-.07,4,(1,-.23,3,1)),(14,.045,(1,-.23,2,1),3)),(15,.1,(14,.098,2,3),3)),(0,-.3,(13,0,2,(17,.1,(8,.83,2,0),2)),(7,.43,1,0)))));C2=((8,.6082,(8,.2936,(25,75.87,(21,29.4574,-7.75,-2.75),(8,.2229,-13.5,-7.25)),(33,5.084,(8,.4975,(37,26.018,(32,21.794,-2.75,-1),(8,.41145557,-10.25,-4.25)),0),(26,52.11,(34,35.85,-6.25,(18,.5402,-6.5,-13.5)),.25))),(31,38.778,(30,21.356,(8,.6994,(33,-.11,3.5,(33,6.76,.25,-2.75)),4.75),-2.5),(8,.6758,(16,12.5777,(36,7.28,(27,72.02,6.25,16.5),.5),2),(21,58.608,(37,13.745,(23,52.018,5.75,9.75),5),(22,111.86,(37,17.349,13.75,7.75),16.5))))),1.0,(34,18.0408,(0,-2.0235,(28,36.84,1.75,-1),(31,30.998,.5,(6,.5783,(2,-.6694106796363515,2.75,4.75),0))),(32,28.438,(24,56.923,(19,.41,(14,-.096,1.25,-2),(35,-.0075,.75,-10.5)),-4.5),(13,.13727731,(12,.3675,0,(30,29.694,(7,1.724227,-.75,-5.25),(4,24.538,-3,-13.75))),(9,.2199,(9,-.0239,(8,.705756,4.25,-.75),-4.5),2.5)))));C3=((8,.2463,-3.75,(13,-.0678,2.5,(28,59.77,4.25,(34,17.177,(13,-.0111,3.5,6),(24,75.576,5.25,4.75))))),1.0,(34,31.925,(35,19.2,(6,.504206,(13,-.024832,(17,.6725,0,-2.5),1.5),-.5),-1),.25));C4=((8,.1828,(29,15.17,(38,.281,(35,15.13,-8.75,-12.5),-11.25),-1.5),(10,.1926,(35,-10.507,-8.5,-2.75),(35,-1.915,1,0))),1.0,(10,.2317,-1.75,(8,.5414,0,3.25)))
def CR(nd,x):
 if isinstance(nd,tuple)and len(nd)==3 and isinstance(nd[1],float):
  return CR(nd[0],x)+nd[1]*CR(nd[2],x)
 while isinstance(nd,tuple):
  nd=nd[2]if x[nd[0]]<nd[1]else nd[3]
 return nd
def ON(lab,ctx,X):
 o=ctx[5];pk,(pmr,pms,pmk,wk)=PACK(ctx);Z=X+pk
 if lab==2:
  return pmr+.25*(o-pmr)-CR(C2,Z)
 if lab==3:
  return(pms+wk[1])/2-CR(C3,Z)
 if lab==4:
  return .5*wk[1]+.5*pmk-CR(C4,Z)
 return None
def BA(T,V):
 y=[log(v)if v>0 else-30.0 for v in V];n=L(y);z=S(y);k=max(R(3,n-5),key=lambda i:z[i+1]-z[i])if n>8 else-1;sp=z[k+1]-z[k]>.9 and(z[k+1]+z[-1]-z[0]-z[k])/2>1.7;kept=[i for i in R(n)if y[i]>z[k]]if sp else R(n)
 if sp:
  rem=[i for i in R(n)if y[i]<=z[k]];tk=min((T[i]for i in kept));pre=[i for i in rem if T[i]<tk]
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
 nd=TR
 while isinstance(nd,tuple):
  nd=nd[2]if X[nd[0]]<nd[1]else nd[3]
 return(nd,ON(nd,ctx,X))
I=os.getenv('MAKEFUN_INPUT_DIR','/input');O=os.getenv('MAKEFUN_OUTPUT_DIR','/output');os.makedirs(O,exist_ok=True)
for f in os.listdir(I):
 d=json.load(open(I+'/'+f));k,o=C(d['timestamps'],d['values']);json.dump({'label':LB[k],'onset_time':o},open(O+'/'+f[:-3]+'.out','w'))
