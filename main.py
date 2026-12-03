import os,json
from math import log,exp,sqrt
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
def PG(pf,q,span):
 if not pf:
  return 1.0
 bt=min(pf,key=pf.get)
 e0=pf[bt]
 far=[v for tau,v in pf.items()if abs(tau-bt)>10]
 return lg(min(far)/e0)if far else 1.0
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
 i25=BL(t,pt+25)if pt is not None else 0
 i35=BL(t,pt+35)if pt is not None else 0
 dec=((Q(s[i25:i35])-B)/pa if i35>i25 else(E-B)/pa)if pt is not None and pa>0 else .0
 wpf=PW(pf,q,span)
 wsf=PW(sf,q,span)
 wpp=PW(pp,q,span)
 gsf=PG(sf,q,span)
 kts=[x for x in kt if x is not None]
 tspread=(max(kts)-min(kts))/span if len(kts)>1 else .0
 post=s[ci:]
 nb=max(L(post)//4,1)
 blks=[Q(post[i*nb:(i+1)*nb])for i in R(4)if post[i*nb:(i+1)*nb]]
 blkstab=(max(blks)-min(blks))/e2c if blks else .0
 Dpost=max(tl-t[ci],1)
 th3=max((m-ci)//3,2)
 def slope(ts,ys):
  n=L(ts)
  if n<3:
   return .0
  mt=sum(ts)/n
  my=sum(ys)/n
  den=sum(((x-mt)**2 for x in ts))
  return sum(((x-mt)*(y-my)for x,y in zip(ts,ys)))/den if den>0 else .0
 eslope=slope(t[ci:ci+th3],s[ci:ci+th3])*Dpost/e2c
 lslope2=slope(t[m-th3:],s[m-th3:])*Dpost/e2c
 earlyfrac=sum((1 for x in s[ci:ci+15]if x>U+.5*e2))/max(L(s[ci:ci+15]),1)
 tpost=t[ci:]
 half=max(L(post)//2,2)
 sl1=slope(tpost[:half],post[:half])*Dpost/e2c
 t90=Dpost
 for xv,vv in zip(tpost,post):
  if vv>U+.9*e2:
   t90=xv-t[ci]
   break
 t90f=t90/Dpost
 n15=max(m//7,2)
 dec2=(Q(s[-n15:])-B)/e2c
 pkfrac=(max(R(L(post)),key=lambda i:post[i])if post else 0)/max(L(post),1)
 sharp=.0
 for i in R(max(m-5,0)):
  dsh=(Q(s[i+3:i+6])-Q(s[max(0,i-2):i+1]))/e2c
  if dsh>sharp:
   sharp=dsh
 pre=s[:np_]if np_>=4 else s[:max(m//3,1)]
 mono=sum((1 for a2,b2 in zip(post,post[1:])if b2>=a2-.02))/(L(post)-1)if L(post)>2 else .0
 X=[(o-t0)/span,e,(pt-t0)/span if pt else 0,(se-ke)/nul,lg(pe/nul),lg(km[0]/km[2]),lg(ke/nul),lg(pe/mn),(E-U)/e2c,lg(ke/se),earlyfrac,lg(se/nul),pa/g,np_/m,(Q(s[-10:],.3)-B)/max(e,.01),lg(km[1]/min(km[0],km[2])),(st-t0)/span if st else 0,lg(pe/ke),(mid-U)/e2c,(E-mid)/e2c,lslope2,t90f,(E-Q(pr,.9))/th if pr else 0,lg(km[1]/km[2]),ac_/g,e2/g,dec,eslope,blkstab,tspread,gsf,wsf,(Q(s[-6:])-mid)/e2c,ka[2]/g,sl1,dec2,pkfrac,sharp,mono]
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
 pm0=PMO(pfb[0],10)if pfb[0]else pmr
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
 wk15=W(t,s,U+.15*e2,ci)
 cxd=min(max(td+sqrt(.2*e2/ka[1]),t0),tl)if ka[1]>1e-9 and e2>0 else td
 if ka[2]>.2*e2>0:
  Dd=max(tl-ts,1)
  cxs=min(max(ts+Dd*(1-sqrt(1-.2*e2/ka[2])),t0),tl)
 else:
  cxs=ts
 si=min(BL(t,st),L(t)-1)if st is not None else np_
 wkst2=W(t,s,U+.2*e2,si)
 wkst35=W(t,s,U+.35*e2,si)
 wk2=(wkst2+wkst35)/2
 sto=wk2+.3*((st if st is not None else wk2)-wk2)
 est3alt=(sto+pms)/2 if sf else sto
 lw=Q(s[max(0,np_-2):np_+2])
 lpo=Q(s[np_+4:np_+10]or[0])
 def pmix_k(kk):
  wt2={}
  for b in R(3):
   for tau2,v in pfb[b].items():
    wt2[tau2]=wt2 .get(tau2,0)+exp(-(v-kmin)/(kk*g2v))
  tot2=sum(wt2 .values())
  ac2=0
  for tau2 in S(wt2):
   ac2+=wt2[tau2]
   if ac2>=tot2/2:
    return tau2
  return pmr
 pmix4=pmix_k(4)
 pk=[wk[2]-pmr,pmk-wk[1],cxk-pmr,pm1,ma-pmr,pmr,td,st or o,o-pmr,pmix,cxs,pmr6,pmr30,pms,pmk8,ts,wk[0],wk[1],o,cxk,pmr6-pmr,pm1-pm0,td-tk,ts-tk,wids[1],(lpo-lw)/g,pmix4,wk15-pmr,cxd-pmr]
 return(pk,(pmr,pms,pmk,wk[1],est3alt,cxk,cxd,cxs))
TR=(7,-.086,(12,6.409,(1,.38,1,(2,.2,1,(35,.0293,1,4))),(2,.56,(4,-.5202,(1,0,4,(7,-.37,4,(9,2,4,1))),(2,.196,1,(1,.228,1,4))),(22,3,(1,0,1,(16,.63,4,3)),3))),(33,6.855,(1,.3386,1,(4,-.1326,(2,.54,(4,-.26925,4,(1,.72624,(34,-.0372,1,4),(36,.644,4,1))),(6,-.4,(14,.5217,3,2),(3,.00941,1,0))),1)),(3,.0147,(7,.2763,(2,.5225,(17,-.095,4,(6,-.2209,(8,.8133,4,3),(4,-.1574,4,1))),(5,.045,(6,-.2299,(37,1.78999,2,(26,1.26133,3,2)),1),3)),(9,.02,(5,.0931,2,3),3)),(11,-.3,(3,0,2,(19,.07,(0,.83,(5,.25613,(21,.56101,(18,.94583,3,2),2),(16,.58576,2,3)),0),2)),(1,.4692,(10,.32,1,1),(23,.0578,(28,2.3497,(29,.0637,0,2),1),2))))))
C2=((0,.60796,(0,.2819754,(53,74.352,(44,29.4574,(18,.39308,-5.2,-8.31),(14,.8132,1.1,-5.7)),(0,.2229,-13.88,-7.8)),(43,5.186,(0,.48755,(41,28.685,(48,21.794,(65,16.297,-6.5,-2.5),-.9375),(0,.40323,-16,-2.3)),(5,-.06415,(9,-1.288,-.12,(42,23.4777,-.5,-2.75)),-1.2)),(45,52.11,(39,37.557,(39,28.02,-6.07,-8.68),-13.25),.75))),(42,38.778,(47,21.356,(0,.6854,(43,-.11,1.9,(43,6.76,.2,-2.93)),4.1),-2.438),(0,.6758,(25,12.5777,(62,7.135,(54,72.02,5.25,17),2),1.94),(44,58.608,(41,14.02,(51,53.059,5,9.2),5.4),(50,106.26,(41,17.349,13.7,8.56),13.3))))),(39,18.482,(11,-2.064,-.87,(42,30.998,.5,(13,.5782,(4,-.6694,2.44,(46,59.228,7,4.4)),.81))),(48,28.438,(52,58.06,(10,.5,(5,-.016,(45,14.2834,(41,14.32,.38,-2.9),(49,45.262,.87,5.4)),(8,.96749,-4.44,-1.8)),(40,-.0075,.7,-9.2)),-4.44),(3,.13728,(17,.35438,(8,.84381,-1.5,1.5),(47,31.802,(1,1.7242,(4,-1.15858,-.75,-2.18),-6),-11.5)),(15,.21935,(15,-.0239,(0,.7058,(10,.06,(66,34.7763,5.75,7.87),4.31),-.75),-3.82),(60,-36.49,3.5,2.2))))))
C3=((0,.2163,-6,(3,-.07119,2.375,(46,59.77,(59,.0466,(38,.8148,(31,.039,4.1,1.6),5.4),(32,.01376,(27,.3524,(64,5.533,-.8,2),3.1),4.43)),(39,17.177,(3,-.0111,4,(30,.8266252235786842,7,5)),(55,76.3,5.69,4.06))))),(39,32.5634,(40,19.2,(13,.5143,(3,-.024832,(2,.37494,(20,.05984,.5,-1.5),(5,.25124,-1,.063)),(67,9.076,-.1,1.75)),(57,73.684,-1,.13)),(20,.2003,-.2,-1.38)),.38))
C4=((0,.19205,(56,15.17,(63,.281,(40,15.89,-5.1,-11),-13.8),-1.5),(2,.2416,(40,-10.477,-6.5,.56),(40,-1.876,.938,(12,18.27,-.75,.12)))),(2,.24328,(19,-.055264,(49,28.966,-2.5,-.8),-.56),(0,.5414,(61,0,(6,-.3285,1.13,.2),(21,.15673,0,(58,29.4162,.19,(24,16.0547,-.56,-1.44)))),(7,-.1346,2,6))))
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
 pmr,pms,pmk,wk1,est3alt,cxk,cxd,cxs=aux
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
