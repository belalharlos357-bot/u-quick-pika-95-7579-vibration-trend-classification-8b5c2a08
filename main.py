import os,json;from math import log,exp;from bisect import bisect_left as BL;from itertools import accumulate as AC;L=len;S=sorted;R=range;Q=lambda a,p=.5:S(a)[int(p*L(a))];M=lambda y,r:[Q(y[max(0,i-r):i+r+1])for i in R(L(y))];Z=lambda v:[0,*AC(v)];LB='insufficient_data no_change sustained_rise step_stable spike_recovery'.split();INS=(0,None)
def W(t,s,lv,i):
 while i and s[i-1]>lv:i-=1
 while i<L(t)-1 and s[i]<=lv:i+=1
 return(t[i-1]+t[i])/2 if i else t[0]
def PM(pf,q,k):
 e0=min(pf.values());g2=max(e0/(q-6),1e-9);ws=[(tau,exp(-(pf[tau]-e0)/(k*g2)))for tau in S(pf)];tot=sum(w for _,w in ws);ac=0;pm=ws[-1][0]
 for j,(tau,w)in enumerate(ws):
  ac+=w
  if ac>=tot/2:pm=tau if j==0 else tau-(tau-ws[j-1][0])*(ac-tot/2)/w;break
 return pm
def RC(t,s,a,B):
 m=L(t);ev=Q(a[-3:])
 if ev-B<=.18:return 0
 thr=B+max(.1,.4*(ev-B));rs=m-1
 while rs>0 and a[rs]>thr:rs-=1
 if rs>=m-1:return 0
 cnt=sum(1 for j in R(rs+1,m)if a[j]>thr)
 if cnt<2 or cnt>5 or(m-1-rs)-cnt>2:return 0
 if t[-1]-(t[rs]+t[rs+1])/2>=7:return 0
 return ev-Q(s[:rs+1],.9)>.1
def G(t,a,t0,tl):
 m=L(t);t2=[x*x for x in t];P=[Z(v)for v in([1]*m,t,t2,[x*y for x,y in zip(t,t2)],[x*x for x in t2],a,[x*y for x,y in zip(t,a)],[x*y for x,y in zip(t2,a)],[y*y for y in a])];Sv=P[5][m];cv=P[8][m]-Sv*Sv/m
 def F(sb,sbb,sby):
  cb=sbb-sb*sb/m;cv2=sby-sb*Sv/m;return(max(cv-cv2*cv2/cb,1e-9),cv2/cb)if cb>0 and cv2>0 else(None,0)
 se=ke=pe=9e18;st=pt=None;pa=0;pf={};sf={};pp={};km=[9e18]*3
 for c in R(0,m,max(1,m//240)):
  tau=t[c]
  if tau-t0<10 or tl-tau<14:continue
  D=tl-tau;n,St,Stt,St3,St4,Sy,Sty,St2y=[P[k][m]-P[k][c]for k in R(8)];m1=St-tau*n;m2=Stt-2*tau*St+tau*tau*n;m3=St3-3*tau*Stt+3*tau*tau*St-tau**3*n;m4=St4-4*tau*St3+6*tau*tau*Stt-4*tau**3*St+tau**4*n;y1=Sty-tau*Sy;y2=St2y-2*tau*Sty+tau*tau*Sy;sb=sbb=sby=0;ix=[c,BL(t,tau+5),BL(t,tau+12),BL(t,tau+57.9),m]
  for si,(al,be)in enumerate([(0,.2),(1,0),(11/9,-1/54),(.15,0)]):
   i2,j2=ix[si],ix[si+1]
   if j2>i2:
    n2=P[0][j2]-P[0][i2];St2=P[1][j2]-P[1][i2];Stt2=P[2][j2]-P[2][i2];Sy2=P[5][j2]-P[5][i2];Sty2=P[6][j2]-P[6][i2];d1=St2-tau*n2;d2=Stt2-2*tau*St2+tau*tau*n2;sb+=al*n2+be*d1;sbb+=al*al*n2+2*al*be*d1+be*be*d2;sby+=al*Sy2+be*(Sty2-tau*Sy2)
  cs=[(0,F(n,n,Sy),0),(1,F(m1,m2,y1),0),(1,F(m2,m4,y2),1),(1,F(2*m1/D-m2/D/D,4*m2/D/D-4*m3/D**3+m4/D**4,2*y1/D-y2/D/D),2),(2,F(sb,sbb,sby),0)]
  for f,(s1,amp),aux in cs:
   if s1 is None:continue
   if f==0:
    if s1<se:se=s1;st=tau
    sf[tau]=min(s1,sf.get(tau,9e18))
   elif f==1:ke=min(ke,s1);pf[tau]=min(s1,pf.get(tau,9e18));km[aux]=min(km[aux],s1)
   else:
    if s1<pe:pe=s1;pt=tau;pa=amp
    pp[tau]=min(s1,pp.get(tau,9e18))
 return se,ke,pe,st,pt,pa,pf,sf,pp,km,m,cv
def FE(t,a):
 m=L(t);a=M(a,1);s=a;t0=t[0];tl=t[-1];g=max(.02,Q([abs(b-c)for b,c in zip(a,a[1:])])/.954);th=max(.13,.85*g);B0=Q(s[:m//3],.4);B=B0;bi=-1;F=G(t,a,t0,tl);se,ke,pe,st,pt,pa,pf,sf,pp,km,q,nul=F;mn=min(se,ke);lg=lambda x:log(max(x,1e-12));ci=bi
 if ci<0:
  kt=min(pf,key=pf.get)if pf else None;tau=min([(se,st),(ke,kt),(pe,pt)],key=lambda z:z[0])[1];ci=min(max(BL(t,tau),1),m-1)if tau is not None else m//2
 Pv=Q(s[max(0,ci-9):],.9);e=Pv-B;o=W(t,s,B+.15*e,ci);np_=BL(t,o)
 if np_>=4:B=Q(s[:np_],.4);e=Pv-B
 cand=bi>=0 and e>th and np_>=4 and t[np_-1]-t0>=7 and m-np_>=5 and tl-t[np_]>=11;pr=s[:np_];U=Q(pr,.75)if pr else B;e2=Pv-U;E=Q(s[-8:]);wk=o;dur=0;span=max(tl-t0,1);X=[lg(se/nul),lg(ke/nul),lg(pe/nul),lg(ke/se),lg(pe/mn),pa/g,e2/g,(E-U)/max(e2,.01),(E-Q(pr,.9))/th if pr else 0,np_/m,g,e,(Q(s[-10:],.3)-B)/max(e,.01),(o-t0)/span,lg(km[1]/min(km[0],km[2])),((pt-t0)/span if pt is not None else 0),((st-t0)/span if st is not None else 0),lg(pe/ke),(se-ke)/nul,(mn-pe)/nul,lg(km[0]/km[2]),lg(km[1]/km[2])];return X,(F,t,s,a,B,B0,g,cand,o,wk,np_,U,e2)
TR=(17,0.033,(6,5.168,(10,0.055,(10,0.033,(11,0.182,(11,0.102,1,(8,-0.769,1,1)),(9,0.513,1,1)),(5,5.463,(2,-0.125,1,(18,-0.004,1,1)),1)),(2,-0.115,(4,-0.012,4,2),(16,0.585,(19,0.014,1,1),1))),(19,0.052,(1,-0.424,(15,0.543,(4,0.116,(18,-0.124,4,4),(11,0.857,3,3)),(14,0.07,2,(9,0.656,3,3))),(5,10.166,(5,6.48,(7,0.657,1,1),(15,0.515,4,1)),(17,-0.172,(5,30.806,4,4),(16,0.495,4,2)))),(5,8.622,(11,0.479,1,4),(4,-0.374,(10,0.061,4,4),(11,0.488,4,(5,16.42,4,4)))))),(3,0.091,(5,7.158,(11,0.412,(17,0.122,1,1),(8,0.914,0,2)),(18,0.055,(20,0.042,(16,0.598,2,(13,0.63,2,2)),(18,0.02,(14,0.29,2,3),(19,-0.185,2,3))),(9,0.698,(2,-1.825,(21,0.784,2,2),(3,-0.514,2,2)),(13,0.771,2,0)))),(0,-0.874,(4,0.771,(12,0.765,3,3),(3,0.648,(15,0.443,3,(0,-2.398,3,3)),3)),2)));C2=(13,0.594,(13,0.246,(14,0.063,-6.5,-10.0),(23,27.808,-2.0,-1.5)),(23,50.09,(6,28.131,1.0,-3.0),(8,5.771,10.0,-1.0)));C3=(18,-0.068,(10,0.051,(18,-0.094,1.0,0.0),3.0),(20,0.114,(10,0.022,0.0,2.5),(18,-0.033,3.5,6.5)));C4=(13,0.235,(18,-0.285,(13,0.217,-2.5,-2.5),(13,0.19,-10.0,-3.0)),(13,0.482,(18,-0.221,-0.5,-1.0),(16,0.545,1.0,4.0)))
def CR(nd,x):
 while isinstance(nd,tuple):nd=nd[2]if x[nd[0]]<nd[1]else nd[3]
 return nd
def ON(lab,ctx,X):
 F,t,s,a,B,B0,g,cand,o,wk,np_,U,e2=ctx;se,ke,pe,st,pt,pa,pf,sf,pp,km,q,nul=F;m=L(t)
 if lab==2:
  pm=PM(pf,q,14)if pf else o;ipm=BL(t,pm);gap=o-pm;lp=Q(s[max(0,ipm-2):ipm+3]);lw=Q(s[max(0,np_-2):np_+2]);lpo=Q(s[np_+4:np_+10]or[0]);est=pm+(.05*gap if km[1]<min(km[0],km[2])*.99 else(.8*gap if gap>10 and lw-lp<.25*(lpo-lw)+.05 else.25*gap));return est-CR(C2,X+[gap,pm,o,ipm/m,np_/m])
 if lab==3:
  si=min(BL(t,st),m-1)if st is not None else np_;wk2=(W(t,s,U+.2*e2,si)+W(t,s,U+.35*e2,si))/2;sto=wk2+.3*((st if st is not None else wk2)-wk2);pms=PM(sf,q,9)if sf else sto;est=(sto+pms)/2 if sf else sto;return est-CR(C3,X+[wk2,pms,st if st is not None else wk2])
 if lab==4:
  pmk=PM(pp,q,3)if pp else wk;return.5*wk+.5*pmk-CR(C4,X+[wk,pmk])
 return None
def CO(t,a):
 X,ctx=FE(t,a)
 if RC(ctx[1],ctx[2],ctx[3],ctx[4]if ctx[7]else ctx[5]):return INS
 nd=TR
 while isinstance(nd,tuple):nd=nd[2]if X[nd[0]]<nd[1]else nd[3]
 return nd,ON(nd,ctx,X)
def BA(T,V):
 y=[*map(log,V)];n=L(y);z=S(y);k=max(R(3,n-5),key=lambda i:z[i+1]-z[i])if n>8 else-1;sp=z[k+1]-z[k]>.9 and(z[k+1]+z[-1]-z[0]-z[k])/2>1.7
 if sp:
  rem=[i for i in R(n)if y[i]<=z[k]];kept=[i for i in R(n)if y[i]>z[k]];tk=min(T[i]for i in kept);pre=[i for i in rem if T[i]<tk]
  if L(pre)>=6 and T[pre[-1]]-T[pre[0]]>=10 and max(T[i]for i in kept)-tk>=14 and L(kept)>=7 and Q([y[i]for i in kept])-Q([y[i]for i in rem])<2.2:sp=False
 P=[(T[i],y[i])for i in R(n)if y[i]>z[k]]if sp else zip(T,y);return zip(*P)
def FLT(t,a):
 return(t,a)if L(t)>=15 and t[-1]-t[0]>=14 else None
def C(T,V):
 r=FLT(*BA(T,V));return INS if r is None else CO(*r)
I=os.getenv('MAKEFUN_INPUT_DIR','/input');O=os.getenv('MAKEFUN_OUTPUT_DIR','/output');os.makedirs(O,exist_ok=1)
for f in os.listdir(I):
 d=json.load(open(I+'/'+f));k,o=C(d['timestamps'],d['values']);json.dump({'label':LB[k],'onset_time':o},open(O+'/'+f[:-3]+'.out','w'))
