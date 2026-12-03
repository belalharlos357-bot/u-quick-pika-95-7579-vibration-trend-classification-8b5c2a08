import os,json;from math import log,exp;from bisect import bisect_left as BL;from itertools import accumulate as AC;L=len;S=sorted;R=range;Q=lambda a,p=.5:S(a)[int(p*L(a))];LB='insufficient_data no_change sustained_rise step_stable spike_recovery'.split();INS=(0,None);lg=lambda x:log(max(x,1e-12))
def W(t,s,lv,i):
 while i and s[i-1]>lv:i-=1
 while i<L(t)-1 and s[i]<=lv:i+=1
 return(t[i-1]+t[i])/2 if i else t[0]
def PM(pf,q,k):
 e0=min(pf.values());g2=max(e0/(q-6),1e-9);ws=[(tau,exp(-(pf[tau]-e0)/(k*g2)))for tau in S(pf)];tot=sum(w for _,w in ws);ac=0
 for j,(tau,w)in enumerate(ws):
  ac+=w
  if ac>=tot/2:
   return tau if j==0 else tau-(tau-ws[j-1][0])*(ac-tot/2)/w
 return ws[-1][0]
def RC(t,s,a,B):
 m=L(t);ev=Q(a[-3:])
 if ev-B<=.18:return 0
 thr=B+max(.1,.4*(ev-B));rs=m-1
 while rs>0 and a[rs]>thr:rs-=1
 if rs>=m-1:return 0
 cnt=sum(a[j]>thr for j in R(rs+1,m))
 if cnt<2 or cnt>5 or(m-1-rs)-cnt>2:return 0
 if t[-1]-(t[rs]+t[rs+1])/2>=7:return 0
 return ev-Q(s[:rs+1],.9)>.1
def G(t,a,t0,tl):
 m=L(t);t2=[x*x for x in t];P=[[0,*AC(v)]for v in([1]*m,t,t2,[x*y for x,y in zip(t,t2)],[x*x for x in t2],a,[x*y for x,y in zip(t,a)],[x*y for x,y in zip(t2,a)],[y*y for y in a])];Sv=P[5][m];cv=max(P[8][m]-Sv*Sv/m,1e-9)
 def F(sb,sbb,sby):
  cb=sbb-sb*sb/m;cv2=sby-sb*Sv/m;return(max(cv-cv2*cv2/cb,1e-9),cv2/cb)if cb>0 and cv2>0 else(None,0)
 se=ke=pe=9e18;st=pt=None;pa=0;pf={};sf={};pp={};km=[9e18]*3;kt=[None]*3;ka=[0]*3;ac_=0
 for c in R(0,m,max(1,m//240)):
  tau=t[c]
  if tau-t0<10 or tl-tau<14:continue
  D=tl-tau;n,St,Stt,St3,St4,Sy,Sty,St2y=[P[k][m]-P[k][c]for k in R(8)];u=tau*tau;m1=St-tau*n;m2=Stt-2*tau*St+u*n;m3=St3-3*tau*Stt+3*u*St-tau*u*n;m4=St4-4*tau*St3+6*u*Stt-4*tau*u*St+u*u*n;y1=Sty-tau*Sy;y2=St2y-2*tau*Sty+u*Sy;sb=sbb=sby=0;ix=[c,BL(t,tau+5),BL(t,tau+12),BL(t,tau+57.9),m]
  for(al,be),i2,j2 in zip([(0,.2),(1,0),(11/9,-1/54),(.15,0)],ix,ix[1:]):
   if j2>i2:
    n2,St2,Stt2,Sy2,Sty2=[P[k][j2]-P[k][i2]for k in(0,1,2,5,6)];d1=St2-tau*n2;d2=Stt2-2*tau*St2+u*n2;sb+=al*n2+be*d1;sbb+=al*al*n2+2*al*be*d1+be*be*d2;sby+=al*Sy2+be*(Sty2-tau*Sy2)
  cs=[(0,F(n,n,Sy),0),(1,F(m1,m2,y1),0),(1,F(m2,m4,y2),1),(1,F(2*m1/D-m2/D/D,4*m2/D/D-4*m3/D**3+m4/D**4,2*y1/D-y2/D/D),2),(2,F(sb,sbb,sby),0)]
  for f,(s1,amp),aux in cs:
   if s1 is None:continue
   if f==0:
    if s1<se:se=s1;st=tau;ac_=amp
    sf[tau]=min(s1,sf.get(tau,9e18))
   elif f==1:
    ke=min(ke,s1);pf[tau]=min(s1,pf.get(tau,9e18))
    if s1<km[aux]:km[aux]=s1;kt[aux]=tau;ka[aux]=amp
   else:
    if s1<pe:pe=s1;pt=tau;pa=amp
    pp[tau]=min(s1,pp.get(tau,9e18))
 return se,ke,pe,st,pt,pa,pf,sf,pp,km,kt,ka,ac_,m,cv
def FE(t,a):
 m=L(t);a=[Q(a[max(0,i-1):i+2])for i in R(m)];s=a;t0=t[0];tl=t[-1];g=max(.02,Q([abs(b-c)for b,c in zip(a,a[1:])])/.954);B=B0=Q(s[:m//3],.4);F=G(t,a,t0,tl);se,ke,pe,st,pt,pa,pf,sf,pp,km,kt,ka,ac_,q,nul=F;mn=min(se,ke);span=max(tl-t0,1);ktau=kt[0]or(min(pf,key=pf.get)if pf else None);tau=(st,ktau,pt)[[se,ke,pe].index(min(se,ke,pe))];ci=min(max(BL(t,tau),1),m-1)if tau is not None else m//2;Pv=Q(s[max(0,ci-9):],.9);e=Pv-B;o=W(t,s,B+.15*e,ci);np_=BL(t,o)
 if np_>=4:B=Q(s[:np_],.4);e=Pv-B
 pr=s[:np_];U=Q(pr,.75)if pr else B;e2=Pv-U;E=Q(s[-8:]);e2c=max(e2,.01);mi=ci+(m-ci)//2;Dk=tl-ktau if ktau is not None else span;X=[lg(se/nul),lg(ke/nul),lg(pe/nul),lg(pe/mn),pa/g,(E-U)/e2c,(E-Q(pr,.9))/max(.13,.85*g)if pr else 0,np_/m,g,e,(Q(s[-10:],.3)-B)/max(e,.01),(o-t0)/span,lg(km[1]/min(km[0],km[2])),((pt-t0)/span if pt else 0),((st-t0)/span if st else 0),lg(pe/ke),(se-ke)/nul,(mn-pe)/nul,lg(km[0]/km[2]),lg(km[1]/km[2]),(Q(s[max(0,mi-3):mi+3])-U)/e2c,ka[0]*Dk/g,ac_/g];return X,(F,t,s,B,B0,g,o,np_,U,e2,ci)
def PACK(ctx):
 F,t,s,B,B0,g,o,np_,U,e2,ci=ctx;pf,sf,pp,q,st,pt=F[6],F[7],F[8],F[13],F[3],F[4]
 def PMO(pf,k):
  return PM(pf,q,k)if pf else o
 pmr=PMO(pf,14);pmr6=PMO(pf,6);pms=PMO(sf,9);pms4=PMO(sf,4);pmk=PMO(pp,3);wk1=W(t,s,U+.2*e2,ci);wk2=W(t,s,U+.35*e2,ci);pk=[pmr,pmr6,pms,pms4,pmk,st or o,pt or o,wk1,o-pmr,pmr6-pmr,wk2-pmr,pms-wk1,pmk-wk1];return pk,(pmr,pms,pmk,wk1)
TR=(3,-0.082,(4,7.41,(9,0.299,1,(0,-0.076,4,1)),(13,0.595,4,3)),(21,7.185,(9,0.306,1,(0,-0.247,(13,0.51,(4,5.59,1,4),(9,0.474,1,2)),(9,0.977,1,4))),(16,0.017,(0,-1.116,(3,0.535,(13,0.51,(3,0.122,4,3),(19,0.18,2,3)),3),(13,0.525,(15,-0.045,4,(1,-0.178,3,1)),(1,-0.209,(18,0.044,2,3),1))),(0,-0.365,(16,0.068,(18,0.071,2,(17,-0.058,2,3)),2),(6,1.417,(1,-0.32,0,1),2)))));C2=((11,0.59,(11,0.296,(31,-27.1,5,(11,0.22,-13,-7)),(33,22.1,(11,0.396,-2.5,-1.5),(23,33.69,-6,-1.5))),(11,0.676,(23,34.02,(31,17.75,2,-8.5),(12,0.028,2.5,0.5)),(24,48.86,3.5,(24,109.1,5,17.5)))),1.0,(33,38.373,(20,0.725,(34,60.1,(32,1.498,1,-1),-5.5),(1,-1.034,(31,16.2,-0.5,-4.5),(33,7.2,6,2))),(1,-3.69,(5,1.021,3.5,7),(26,128.97,(33,45.27,-5,-12.5),(29,141.95,-9,5)))));C3=((16,-0.068,(14,0.264,-2.5,(26,32.7,1.5,3.0)),(30,24.4,-2.0,(33,19.92,3,4.0))),1.0,(11,0.241,-3.0,(16,-0.028,0.5,(11,0.753,0.5,-3))));C4=((11,0.184,(14,0.16,-10.0,(30,15.96,(8,0.042,-5,-9.5),(14,0.22,-2.5,0.5))),(13,0.188,-3.5,(13,0.474,(13,0.231,-2,0.5),(6,-1.815,4.5,1.5)))),1.0,(11,0.565,(35,-8.547,(2,-0.65,(13,0.36,-5.5,0),(2,-0.338,-2.5,2.5)),(35,0.67,0,(22,8.76,-2,0))),2.5))
def CR(nd,x):
 if not isinstance(nd,tuple):return nd
 if len(nd)==3:return CR(nd[0],x)+nd[1]*CR(nd[2],x)
 return CR(nd[2],x)if x[nd[0]]<nd[1]else CR(nd[3],x)
def ON(lab,ctx,X):
 o=ctx[6];pk,(pmr,pms,pmk,wk1)=PACK(ctx);Z=X+pk
 if lab==2:return pmr+.25*(o-pmr)-CR(C2,Z)
 if lab==3:return(pms+wk1)/2-CR(C3,Z)
 if lab==4:return.5*wk1+.5*pmk-CR(C4,Z)
 return None
def BA(T,V):
 y=[log(v)if v>0 else-30.0 for v in V];n=L(y);z=S(y);k=max(R(3,n-5),key=lambda i:z[i+1]-z[i])if n>8 else-1;sp=z[k+1]-z[k]>.9 and(z[k+1]+z[-1]-z[0]-z[k])/2>1.7;kept=[i for i in R(n)if y[i]>z[k]]if sp else R(n)
 if sp:
  rem=[i for i in R(n)if y[i]<=z[k]];tk=min(T[i]for i in kept);pre=[i for i in rem if T[i]<tk]
  if(L(pre)>=6 and T[pre[-1]]-T[pre[0]]>=10 and max(T[i]for i in kept)-tk>=14 and L(kept)>=7 and Q([y[i]for i in kept])-Q([y[i]for i in rem])<2.2):
   kept=R(n)
 return zip(*[(T[i],y[i])for i in kept])
def C(T,V):
 t,a=BA(T,V)
 if L(t)<15 or t[-1]-t[0]<14:return INS
 X,ctx=FE(t,a)
 if RC(ctx[1],ctx[2],ctx[2],ctx[4]):return INS
 nd=TR
 while isinstance(nd,tuple):
  nd=nd[2]if X[nd[0]]<nd[1]else nd[3]
 return nd,ON(nd,ctx,X)
I=os.getenv('MAKEFUN_INPUT_DIR','/input');O=os.getenv('MAKEFUN_OUTPUT_DIR','/output');os.makedirs(O,exist_ok=True)
for f in os.listdir(I):
 d=json.load(open(I+'/'+f));k,o=C(d['timestamps'],d['values']);json.dump({'label':LB[k],'onset_time':o},open(O+'/'+f[:-3]+'.out','w'))
