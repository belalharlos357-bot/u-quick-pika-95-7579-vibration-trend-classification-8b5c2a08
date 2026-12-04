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
def PQ(pf,q,k,p):
 if not pf:
  return .0
 e0=min(pf.values())
 g2=max(e0/max(q-6,1),1e-9)
 ws=[(tau,exp(-(pf[tau]-e0)/(k*g2)))for tau in S(pf)]
 tot=sum((w for _,w in ws))
 ac=.0
 for j,(tau,w)in enumerate(ws):
  ac+=w
  if ac>=p*tot:
   return tau if j==0 else tau-(tau-ws[j-1][0])*(ac-p*tot)/w
 return ws[-1][0]
def PG(pf,q,span):
 if not pf:
  return(.0,.0)
 bt=min(pf,key=pf.get)
 e0=pf[bt]
 g2=max(e0/(q-6),1e-9)
 far=[v for tau,v in pf.items()if abs(tau-bt)>10]
 gap=lg(min(far)/e0)if far else 1.0
 near=[tau for tau,v in pf.items()if v<e0+4*g2]
 wid=(max(near)-min(near))/span if near else .0
 return(gap,wid)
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
def slope(ts,ys):
 n=L(ts)
 if n<3:
  return .0
 mt=sum(ts)/n
 my=sum(ys)/n
 den=sum(((x-mt)**2 for x in ts))
 return sum(((x-mt)*(y-my)for x,y in zip(ts,ys)))/den if den>0 else .0
def solve3(M,v):
 a,b,c=M[0]
 d,e,f=M[1]
 g,h,i=M[2]
 det=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)
 if abs(det)<1e-12:
  return None
 x0=(v[0]*(e*i-f*h)-b*(v[1]*i-f*v[2])+c*(v[1]*h-e*v[2]))/det
 x1=(a*(v[1]*i-f*v[2])-v[0]*(d*i-f*g)+c*(d*v[2]-v[1]*g))/det
 x2=(a*(e*v[2]-v[1]*h)-b*(d*v[2]-v[1]*g)+v[0]*(d*h-e*g))/det
 return(x0,x1,x2)
def prof20(t,s):
 m=L(t)
 t0=t[0]
 tl=t[-1]
 cols=[[1.0]*m,list(t),[x*x for x in t],[x**3 for x in t],[x**4 for x in t],list(s),[x*y for x,y in zip(t,s)],[x*x*y for x,y in zip(t,s)],[y*y for y in s]]
 P=[]
 for v in cols:
  acc=[.0]
  for x in v:
   acc.append(acc[-1]+x)
  P.append(acc)
 n,St,Stt=(P[0][m],P[1][m],P[2][m])
 Sy,Sty,Syy=(P[5][m],P[6][m],P[8][m])
 sol=solve3([[n,St,.0],[St,Stt,.0],[.0,.0,1.0]],[Sy,Sty,.0])
 a0,d0=(sol[0],sol[1])if sol else(Sy/n,.0)
 sn=max(Syy-a0*Sy-d0*Sty,1e-9)
 cand=[i for i in R(m)if t[i]-t0>=8 and tl-t[i]>=12]
 if L(cand)>160:
  step=L(cand)/160.0
  cand=[cand[int(j*step)]for j in R(160)]
 def reg(i,j):
  return(P[0][j]-P[0][i],P[1][j]-P[1][i],P[2][j]-P[2][i],P[5][j]-P[5][i],P[6][j]-P[6][i])
 def fit(Sb,Sbb,Sby,Stb):
  sol=solve3([[n,St,Sb],[St,Stt,Stb],[Sb,Stb,Sbb]],[Sy,Sty,Sby])
  if sol is None:
   return None
  a,d,amp=sol
  return(max(Syy-a*Sy-d*Sty-amp*Sby,1e-9),amp)
 kpf={}
 kb=(E9,None,.0)
 spf={}
 sb_=(E9,None,.0)
 rpf={}
 rb=(E9,None,.0,.0)
 xpf={}
 xb=(E9,None,.0)
 for i in cand:
  tau=t[i]
  n2,St2,Stt2,Sy2,Sty2=reg(i,m)
  r=fit(St2-tau*n2,Stt2-2*tau*St2+tau*tau*n2,Sty2-tau*Sy2,Stt2-tau*St2)
  if r is not None:
   sse,amp=r
   if amp<=0:
    sse=sn
   kpf[tau]=sse
   if amp>0 and sse<kb[0]:
    kb=(sse,tau,amp)
  r=fit(n2,n2,Sy2,St2)
  if r is not None:
   sse,amp=r
   if amp<=0:
    sse=sn
   spf[tau]=sse
   if amp>0 and sse<sb_[0]:
    sb_=(sse,tau,amp)
  for Rv in(2.0,5.0,10.0,16.0,24.0,36.0):
   j=BL(t,tau+Rv)
   n1,St1,Stt1,Sy1,Sty1=reg(i,j)
   m2,Sm2,Sttm2,Sym2,Stym2=reg(j,m)
   Sb=(St1-tau*n1)/Rv+m2
   Sbb=(Stt1-2*tau*St1+tau*tau*n1)/(Rv*Rv)+m2
   Sby=(Sty1-tau*Sy1)/Rv+Sym2
   Stb=(Stt1-tau*St1)/Rv+Sm2
   r=fit(Sb,Sbb,Sby,Stb)
   if r is None:
    continue
   sse,amp=r
   if amp<=0:
    sse=sn
   if tau not in rpf or sse<rpf[tau]:
    rpf[tau]=sse
   if amp>0 and sse<rb[0]:
    rb=(sse,tau,amp,Rv)
  for dec in(8.0,16.0,28.0):
   Sb=Sbb=Sby=Stb=.0
   for j in R(i,m):
    dd=t[j]-tau
    if dd<6.0:
     b=dd/6.0
    elif dd<14.0:
     b=1.0
    else:
     b=.15+.85*exp(-(dd-14.0)/dec)
    Sb+=b
    Sbb+=b*b
    Sby+=b*s[j]
    Stb+=b*t[j]
   r=fit(Sb,Sbb,Sby,Stb)
   if r is None:
    continue
   sse,amp=r
   if amp<=0:
    sse=sn
   if tau not in xpf or sse<xpf[tau]:
    xpf[tau]=sse
   if amp>0 and sse<xb[0]:
    xb=(sse,tau,amp)
 return(sn,d0,kpf,kb,spf,sb_,rpf,rb,xpf,xb)
def gap20(pf):
 if not pf:
  return 1.0
 bt=min(pf,key=pf.get)
 e0=pf[bt]
 far=[v for tau,v in pf.items()if abs(tau-bt)>10]
 return log(max(min(far),1e-9)/max(e0,1e-9))if far else 1.0
def FE(t,a):
 m=L(t)
 a=[Q(a[max(0,i-1):i+2])for i in R(m)]
 s=a
 t0=t[0]
 tl=t[-1]
 g=max(.02,Q([abs(b-c)for b,c in zip(a,a[1:])])/.954)
 th=max(.13,.85*g)
 B=B0=Q(s[:m//3],.4)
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
 Dk=tl-ktau if ktau is not None else span
 sus=sum((1 for x in s[ci:]if x>U+.5*e2))/max(m-ci,1)
 if pt is not None and pa>0:
  i25=BL(t,pt+25)
  i35=BL(t,pt+35)
  dec=(Q(s[i25:i35])-B)/pa if i35>i25 else(E-B)/pa
 else:
  dec=.0
 gpf,wpf=PG(pf,q,span)
 gsf,wsf=PG(sf,q,span)
 gpp,wpp=PG(pp,q,span)
 preslope=(Q(s[max(0,ci-6):ci]or[B])-Q(s[:6]))/g
 kts=[x for x in kt if x is not None]
 tspread=(max(kts)-min(kts))/span if L(kts)>1 else .0
 post=s[ci:]
 nb=max(L(post)//4,1)
 blks=[Q(post[i*nb:(i+1)*nb])for i in R(4)if post[i*nb:(i+1)*nb]]
 blkstab=(max(blks)-min(blks))/e2c if blks else .0
 flrfrac=sum((1 for x in s if x<B-.5))/m
 Dpost=max(tl-t[ci],1)
 th3=max((m-ci)//3,2)
 lslope2=slope(t[m-th3:],s[m-th3:])*Dpost/e2c
 earlyfrac=sum((1 for x in s[ci:ci+15]if x>U+.5*e2))/max(L(s[ci:ci+15]),1)
 latefrac=sum((1 for x in s[m-15:]if x>U+.5*e2))/max(L(s[m-15:]),1)
 tpost=t[ci:]
 half=max(L(post)//2,2)
 sl1=slope(tpost[:half],post[:half])*Dpost/e2c
 sl2=slope(tpost[half:],post[half:])*Dpost/e2c
 curv=sl2-sl1
 band=sum((1 for x in post if abs(x-E)<.12*e2c+.05))/max(L(post),1)
 thr90=U+.9*e2
 t90=Dpost
 for x,v in zip(tpost,post):
  if v>thr90:
   t90=x-t[ci]
   break
 t90f=t90/Dpost
 n15=max(m//7,2)
 dec2=(Q(s[-n15:])-B)/e2c
 pk_i=max(R(L(post)),key=lambda i:post[i])if post else 0
 pkfrac=pk_i/max(L(post),1)
 sharp=.0
 for i in R(max(m-5,0)):
  d=(Q(s[i+3:i+6])-Q(s[max(0,i-2):i+1]))/e2c
  if d>sharp:
   sharp=d
 pre=s[:np_]if np_>=4 else s[:max(m//3,1)]
 premax=(max(pre)-B)/e2c if pre else .0
 sn,d0,kpf,kb,spf,sb_,rpf,rb,xpf,xb=prof20(t,s)
 k_sse,k_tau,k_amp=kb
 s_sse,s_tau,s_amp=sb_
 r_sse,r_tau,r_amp,r_R=rb
 x_sse,x_tau,x_amp=xb
 k_sse=min(k_sse,sn)
 s_sse=min(s_sse,sn)
 r_sse=min(r_sse,sn)
 x_sse=min(x_sse,sn)
 k_tau=k_tau if k_tau is not None else o
 s_tau=s_tau if s_tau is not None else o
 r_tau=r_tau if r_tau is not None else o
 x_tau=x_tau if x_tau is not None else o
 pi_=BL(t,r_tau+r_R)
 plat=slope(t[pi_:],s[pi_:])*max(tl-(r_tau+r_R),1.0)/e2c if m-pi_>=3 else .0
 mid_i=BL(t,k_tau+.5*max(tl-k_tau,1.0))
 endrise=(Q(s[-6:])-Q(s[max(0,mid_i-2):mid_i+3]or[B]))/e2c
 peakprom=(max(post)-Q(s[-8:]))/e2c if post else .0
 pkj=ci+pk_i
 decslope=slope(t[pkj:],s[pkj:])*max(tl-t[pkj],1.0)/e2c if m-pkj>=3 else .0
 sd=[sv-d0*(tv-t0)for tv,sv in zip(t,s)]
 par=[1.0 if int(tv/6.0)%2==1 else .0 for tv in t]
 mp=sum(par)/m
 msd=sum(sd)/m
 cov=sum(((p-mp)*(v-msd)for p,v in zip(par,sd)))
 varp=sum(((p-mp)**2 for p in par))
 sse_sd=sum(((v-msd)**2 for v in sd))
 sse_par=sse_sd-(cov*cov/varp if varp>0 else .0)
 pargain=lg(max(sse_sd,1e-9)/max(sse_par,1e-9))
 deepfloor=sum((1 for x in s if x<B-1.2))/m
 cl=lambda v:max(-40.0,min(40.0,v))
 lgsk=cl(lg(s_sse/max(k_sse,1e-9)))
 lgrk=cl(lg(r_sse/max(k_sse,1e-9)))
 rampR=cl(r_R/36.0)
 lgxs=cl(lg(x_sse/max(s_sse,1e-9)))
 lgxk=cl(lg(x_sse/max(k_sse,1e-9)))
 plat=cl(plat)
 endrise=cl(endrise)
 peakprom=cl(peakprom)
 kwid=cl((PQ(kpf,q,8,.75)-PQ(kpf,q,8,.25))/span)
 swid=cl((PQ(spf,q,8,.75)-PQ(spf,q,8,.25))/span)
 kampD=cl(k_amp*max(tl-k_tau,1.0)/g)
 drift=cl(d0*span/g)
 pargain=cl(pargain)
 deepfloor=cl(deepfloor)
 decslope=cl(decslope)
 xamp=cl(x_amp/g)
 lgrs=cl(lg(r_sse/max(s_sse,1e-9)))
 X=[(pt-t0)/span if pt else 0,e,(st-t0)/span if st else 0,(o-t0)/span,lg(km[0]/km[2]),sharp,lg(km[1]/min(km[0],km[2])),(se-ke)/nul,t90f,lg(pe/nul),pkfrac,plat,lg(ke/nul),lg(pe/mn),dec,premax,swid,(Q(s[-10:],.3)-B)/max(e,.01),(mn-pe)/nul,(E-mid)/e2c,gpp,wpp,preslope,(Q(s[-6:])-mid)/e2c,sl1,sl2,curv,band,pargain,lg(se/nul),pa/g,(E-U)/e2c,(E-Q(pr,.9))/th if pr else 0,np_/m,lg(pe/ke),(mid-U)/e2c,lg(ke/se),sus,lslope2,earlyfrac,blkstab,tspread,gpf,wpf,gsf,ka[1]*Dk*Dk/g,lgsk,lgrk,rampR,endrise,drift,deepfloor,decslope,xamp,g,lg(km[1]/km[2]),latefrac,wsf,flrfrac,ka[2]/g,dec2,lgxs,lgxk,peakprom,kwid,kampD,lgrs]
 ctx=(F,t,s,B,B0,g,o,np_,U,e2,ci,(wpf,wsf,wpp),(sn,d0,kpf,kb,spf,sb_,rpf,rb,xpf,xb,sd))
 return(X,ctx)
def PACK(ctx):
 F,t,s,B,B0,g,o,np_,U,e2,ci,wids,p20=ctx
 se,ke,pe,st,pt,pa,pf,sf,pp,km,kt,ka,ac_,q,nul,pfb=F
 sn,d0,kpf,kb,spf,sb_,rpf,rb,xpf,xb,sd=p20
 t0=t[0]
 tl=t[-1]
 m=L(t)
 def PMO(d,k):
  return PM(d,q,k)if d else o
 pmr=PMO(pf,14)
 pmr6=PMO(pf,6)
 pms=PMO(sf,9)
 pms4=PMO(sf,4)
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
 wk05=W(t,s,U+.05*e2,ci)
 ipm=BL(t,pmr)
 pm0=PMO(pfb[0],10)if pfb[0]else pmr
 pm1=PMO(pfb[1],10)if pfb[1]else pmr
 pm2=PMO(pfb[2],10)if pfb[2]else pmr
 cxk=tk+.2*e2/ka[0]if ka[0]>1e-9 else tk
 cxk=min(max(cxk,t0),tl)
 if pf:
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
 else:
  pmix=pmr
 wk15=W(t,s,U+.15*e2,ci)
 wk80=W(t,s,U+.8*e2,ci)
 cxd=min(max(td+sqrt(.2*e2/ka[1]),t0),tl)if ka[1]>1e-9 and e2>0 else td
 if ka[2]>.2*e2>0:
  D=max(tl-ts,1)
  cxs=min(max(ts+D*(1-sqrt(1-.2*e2/ka[2])),t0),tl)
 else:
  cxs=ts
 pmr2=PMO(pf,2)
 pmr50=PMO(pf,50)
 pms2=PMO(sf,2)
 pms20=PMO(sf,20)
 pmk1=PMO(pp,1)
 pmk20=PMO(pp,20)
 pm14=PMO(pfb[1],4)if pfb[1]else pmr
 pm24=PMO(pfb[2],4)if pfb[2]else pmr
 si=min(BL(t,st),m-1)if st is not None else np_
 wkst2=W(t,s,U+.2*e2,si)
 wkst35=W(t,s,U+.35*e2,si)
 wk2=(wkst2+wkst35)/2
 sto=wk2+.3*((st if st is not None else wk2)-wk2)
 est3alt=(sto+pms)/2 if sf else sto
 lp=Q(s[max(0,ipm-2):ipm+3])
 lw=Q(s[max(0,np_-2):np_+2])
 lpo=Q(s[np_+4:np_+10]or[0])
 lslopew=(Q(s[ipm+5:ipm+12]or[0])-Q(s[max(0,ipm-10):max(ipm-3,0)]or[0]))/g
 lvlpre=Q(s[max(0,ipm-8):ipm]or[B])
 lvlpost=Q(s[ipm+2:ipm+10]or[B])
 k_sse,k_tau,k_amp=kb
 s_sse,s_tau,s_amp=sb_
 r_sse,r_tau,r_amp,r_R=rb
 x_sse,x_tau,x_amp=xb
 ktau2=k_tau if k_tau is not None else o
 stau2=s_tau if s_tau is not None else o
 rtau=r_tau if r_tau is not None else o
 xtau=x_tau if x_tau is not None else o
 rmid=rtau+r_R/2.0
 kpm=PQ(kpf,q,8,.5)
 kq25=PQ(kpf,q,8,.25)
 kq75=PQ(kpf,q,8,.75)
 spm=PQ(spf,q,8,.5)
 xpm=PQ(xpf,q,8,.5)
 rpm=PQ(rpf,q,8,.5)
 kpm3=PQ(kpf,q,3,.5)
 cxk2=min(max(ktau2+.15*e2/k_amp,t0),tl)if k_amp>1e-9 else ktau2
 kgap=gap20(kpf)
 pmr0=pmr
 pms0=pms
 pk=[kpm,pmk-wk[1],pms-wk[1],kpm3,ma-pmr,(lw-lp)/g,wk15-pmr,cxk-pmr,pms20,pm14,rtau,xpm,stau2-pms0,ma,ts-tk,pmr2,pmk20,(lpo-lw)/g,lslopew,(lvlpost-lvlpre)/g,ktau2,pms4,pt or o,wk[3],o-pmr,wk05,pmr6-pmr,wk[2]-pmr,pm1-pm0,td-tk,cxd,wkst35,kq25,kq75,spm,xtau,ktau2-pmr0,rtau-pmr0,kgap,pmr,pms,pmk8,tk,ts,st or o,wk[1],wk[2],o,pm0,pm2,pmix-pmr,wk15,wk80,pmr50,pms2,pmk1,pm24,wkst2,est3alt,cxd-pmr,cxs-pmr,stau2,rmid,cxk2,rpm]
 return(pk,(pmr,pms,pmk,wk,kpm,spm,xpm))
TR=(13,-.086,(30,5.7699,(1,.38,1,(0,.2,1,(60,.0293,1,4))),(0,.56,(9,-.6002,(1,0,4,(13,-.37,4,(36,2,4,1))),(0,.196,1,(1,.228,1,4))),(32,3,(1,0,1,(2,.63,4,3)),3))),(59,6.855,(1,.34477,1,(9,-.1326,(0,.54,(9,-.35463500000000003,4,(1,.7778,(24,-.08724,1,4),(10,.644,4,3))),(12,-.4,(17,.43287,3,2),(7,.039407,(52,-.03491,1,0),0))),1)),(7,.0147,(13,.2625,(0,.522291,(34,-.095,4,(12,-.2209,(31,.8133,4,3),(9,-.18740478153804804,3,1))),(4,.045,(12,-.2299,(5,1.78999,2,(14,1.26133,3,2)),(50,9.8532,1,1)),3)),(36,.02,(4,.0631,2,(50,21.057,2,3)),3)),(29,-.41,(7,.029388,(14,1.01434,(56,.9,2,(11,.23286557926073978,3,2)),2),(19,.07,(3,.83,(4,.28612,(8,.57223,(35,.9458364376452693,3,2),2),(2,.61505,2,3)),0),2)),(1,.4692,(39,.32,1,1),(55,.0578,(40,2.3497,(41,.0637,0,2),1),2))))))
C2=((76,34.616,(67,35.527,(75,56.748,(67,25.5164,(67,19.348,(77,32.38,(81,2.7986,-7.75,(97,35.941,-3.9,-7.5)),-8.18),(75,51.0387,(4,-.1355,-1.93,-3.7),(39,.03,-2.4,-11))),(75,49.4667,(67,29.6297,(87,24.602,(99,16.3788,2.5,-.5),-2.63),(82,31.832,(53,9.27727,1.7,(31,.9465337855522288,-2,0)),-2.81)),(4,-.1799,(125,54.718,.12,-2.4),(67,32.57,(49,.46127,-5.25,-4.25),(85,6.40268,-4.8,-3))))),(4,-.5619,-1.25,(94,29.45,(67,22.374,(109,27.7217,-10.3,-13.7),(68,43.39,(69,7.8474,-9.5,-7.5),-7.75)),(4,-.1174,(81,16.522,-4.7,-12.75),(19,.2197,-13,-15.44))))),(82,44.626,(70,45.4154,(111,55.8424,(67,38.1866,(83,39.1203,10.4,.56),(89,54.7519,3.25,(84,2.5225,1.75,3.75))),(112,73.072,(67,55.284,-1.75,5.5),-18.5)),(7,.1393,(93,-9.71,(82,15.1747,.2,8.3),(46,-.113,9.06,2.43)),(67,85.105,(73,36.601,(17,.87464,7,9.75),-2.7),(11,.0557,21.5,12.1)))),(103,-3.663,(80,61.055,(67,69.266,(17,.7989,-1,(79,.58882,-7.9,-5.62)),9),(103,-11.794,(67,57.2748,-14.44,-11.6),(105,.0692,-10.25,-5.9))),(71,.0474,(45,8.2186,(85,1.2655,-2.2,19.6),(7,.0867,-4.06,1.6)),(105,.0715,(0,.7694,(72,8.1195,-3.75,-5.8),-1.7),-.875))))),(2,.76,(6,-.0451,(67,100.071,(116,98.76,7.56,-21.4),(43,.0962,22.9,11.6)),(3,.6604,(96,-32.95,(70,101.27,(4,-.2348,-.12,-6.56),(83,138.51,18,-4.6)),(22,-.2447,(65,33.742,-1.4,-3.5),(43,.0593,-.5,3.5))),(22,-.7433,(23,.5425,(74,17.2106,3.94,1.75),7.9),(53,10.4867,23,(86,1.2721,.5,10.8))))),(67,55.7632,(75,71.94,(119,71.462,(77,45.5659,3.3,(13,.9953,9.1,4.8)),(67,52.129,-1,4.25)),-6.2),(67,113.42,(3,.6436,(6,.0044,(49,.6177,12.2,6.1),(2,.7807,-4.75,-.9)),(100,65.2198,5.75,(42,.0056,.7,(10,.888,15.5,(91,11.44497,13.5,10.5))))),(90,140.09,10.8,(87,132.7,(26,.7422,19,14.7),20.38)))))),((3,.2764,(127,19.2026,(99,36.8238,(86,-3.1234,3.4,(33,.0957,-1.8,(5,1.6531,(126,9.962,2.7,-1.44),-12))),(97,83.785,(6,.0798,10.31,1.31),-7.9)),(73,32.663,(38,1.8638,(35,.2528,-11.1,(100,118.921,(68,53.65,-8,-12.4),-4.25)),(23,.6649,-3,12.3)),5)),(71,-.6935,(47,.0698,(71,-7.2052,(91,19.3046,(8,.7594,(16,.3863,5.94,-1.25),(70,68.3576,8.5,15.5)),(8,.4666,6,-2.8)),(37,.4068,(87,74.204,-1.75,.6),2)),(58,.02,(104,54.106,(25,.9895,(28,.0058,-2.6,-4.562),(28,.0001,4.06,.75)),-1.3),-9.37)),(81,18.377,(1,1.4461,(29,-2.0114,(83,36.557,1.9,(19,.4403,-1.57,-.62)),(71,6.3835,1,(76,52.499,-1.062,1.25))),(93,2.1449,-.37,(76,56.28,(28,.0118,-5.9,-2.2),1.1))),(85,-.0779,(48,.6,(15,.6558,10,-3.8),(123,109.332,(120,52.3992,-13,-20.9),-5.3)),(14,.9586,(41,.3809,-9,-2.8),(27,.1943,(110,71.306,-1.3,6.4),(16,.0187,1.9,-1.75))))))),(18,-.0319,(73,23.721,(51,.0122,(74,38.254,(72,-8.97,-5.6,(67,42.288,(114,59.483,-.25,-3),(130,50.345,(25,1.3021,1.5,-.44),.25))),-9.6),(80,25.18,.3,(18,-.1052,7.1,3))),(6,-.23,(102,69.913,-4.62,(102,97.377,7.25,(22,.3481,.2,(92,104.708,3.5,-3.2)))),(80,31.0343,(96,-16.603,(70,89.896,(26,.4006,-3.5,-8),2),(104,27.566,-3.38,1.5)),(95,-22.236,(78,69.805,6.2,(69,23.106,.25,.5)),(74,29.155,(64,.4216,-1.12,2.8),-3))))),1.25)))
C3=((7,-.0675,(2,.2623,-4.8,(69,.8256,1.438,(5,2.0592,(5,.6994,4.8,(3,.2753,.7,2.82)),6))),(92,8.8184,0,(5,.739,(118,26.331,(2,.3659,-2.7,3),(48,.6,(63,.3917,5.69,2.2),(6,.746,(68,9.347,13.3,6),(98,40.5455,6.4,8.4)))),(101,35.542,2.68,(69,1.6057,(44,1.4059,(15,1.4714,(88,72.84,3.5,4.37),-.3),(18,-.2208,1.9,2.81)),(46,-.1218,(3,.3139,-3.62,5.5),(73,17.2336,5.62,13))))))),((2,.7561,(33,.52,(101,34.722,(6,.1774,-7.9,(2,.2567,-6,(15,.11559774966024036,-2.25,.75))),(77,23.3759,(129,37.358,5.9,2),(11,.2424,(71,-19.74,2.88,(69,-3.0476,3.3,(52,-.049444,(10,.666,.25,-1.75),.75))),(98,71.688,(20,.0812,2.4,-1.13),-3.4)))),(69,-6.3452,-6,(21,.1566,(90,130,(72,-1.093,(16,.0537,-2,-4),-.25),1.9),-3.4))),(77,65.635,(78,38.952,-3.3,(73,19.2565,.25,6)),3.3)),(27,.4237,(20,.239,(37,.392,-5.19,(70,27.671,-6.5,-.75)),(94,6.055,1.9,(113,57.204,(10,.4133,-2.75,-1.25),1.25))),(12,-.3764,(42,.0113,(106,29.3936,.3,-.44),(9,-.2793,(57,.1566,(72,9.9522,(117,-3.0158,-2,(24,.04037,-.88,.5)),(68,-13.761,3.2,(34,.28378,.688,(76,13.061,-1.25,-.25)))),-3.4),.8)),(115,39.228,7,1.3)))))
C4=((0,.1884,(128,32.3364,(3,.1612,(78,15.83,-9.6,-3.8),-3.32),(27,.3627,-12.7,(15,.2311,(67,56.2327,-5.75,-12.3),-7.3))),(68,-9.4495,(62,-.6174,(0,.3362,(68,-12.9634,(1,1.0549,(131,12.407,-1.5,-9.88),-15.6),(107,27.793,-4.06,-8.5)),(2,.6149,-4.8,-1.25)),(88,25.553,-.06,(20,.2061,3.8,-1))),(3,.2182,(8,.2184,(68,16.202,(3,.2052,-2,-.4),-7.3),(0,.2358,-14.3,(54,.0564,(38,-.5088,-1.2,-4.5),-12.3))),(0,.5003,(79,5.2765,(51,.0251,(84,9.249,-.187,.313),(66,-.0375,.1,4.5)),(8,.2649,(0,.31855,-.75,-.375),(0,.4226,(14,.81156,-2.6,-7.3),-.4))),(47,-.1975,(0,.51929,.75,2.94),4.4))))),((78,23.463,(8,.097168,-1.5,-.5),(79,-3.3225,(21,.213,(10,.3067,(84,.5634,(121,29.615,2.1,5.2),(74,-2.663,2.1,(25,-.6706,(45,2.938,3,0),-1.43))),(95,2.611,1.9,-3.88)),(108,34.8657,1.94,10.7)),(72,15.8203,(68,2.9407,(5,.9596,(5,.7606,1.5,(89,26.9859,-.4,.56)),(122,18.32,6.3,(30,15.425,.938,.25))),(44,.4479,(86,2.2603,-.2,-3),.2)),(67,94.028,(2,.5566,(32,-4.16,-3.1,(40,1.2395,-.38,.6)),(21,.0009,-1.7,1.9)),-1.1)))),(124,7.031,5.3,(11,-5.257,2,(24,9.829,(1,1.6449,(61,.1039,(79,21.954,(16,.0073,-1.3,0),(26,-1.4367,-2.75,(11,-1.47056,.4,-1.19))),(23,-.983,-4.6,(70,52.797,0,-3.4))),1.3),-3)))))
def CR(nd,x):
 if type(nd)==tuple and L(nd)==2:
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
 nd=TR
 while isinstance(nd,tuple):
  nd=nd[2]if X[nd[0]]<nd[1]else nd[3]
 if nd not in(2,3,4):
  return(nd,None)
 pk,(pmr,pms,pmk,wk,kpm,spm,xpm)=PACK(ctx)
 Z=X+pk
 wk1=wk[1]
 o=ctx[6]
 if nd==2:
  return(nd,(pmr+(o-pmr)/4+kpm)/2-CR(C2,Z))
 if nd==3:
  return(nd,((pms+wk1)/2+spm)/2-CR(C3,Z))
 return(nd,((wk1+pmk)/2+xpm)/2-CR(C4,Z))
I=os.getenv('MAKEFUN_INPUT_DIR','/input')
O=os.getenv('MAKEFUN_OUTPUT_DIR','/output')
os.makedirs(O,exist_ok=True)
for f in os.listdir(I):
 d=json.load(open(I+'/'+f))
 k,o=C(d['timestamps'],d['values'])
 json.dump({'label':LB[k],'onset_time':o},open(O+'/'+f[:-3]+'.out','w'))
