import os,json
from math import log
L=len;S=sorted;R=range
Q=lambda a,p=.5:S(a)[int(p*L(a))]
def W(t,s,l,i):
 while i and s[i-1]>l:i-=1
 while i<L(t)-1 and s[i]<=l:i+=1
 return(t[i-1]+t[i])/2 if i else t[0]
def C(T,V):
 y=[*map(log,V)];n=L(y);z=S(y)
 k=max(R(3,n-5),key=lambda i:z[i+1]-z[i])if n>8 else-1
 P=[(T[i],y[i])for i in R(n)if y[i]>z[k]]if z[k+1]-z[k]>.9 and (z[k+1]+z[-1]-z[0]-z[k])/2>1.7 else zip(T,y)
 t,a=zip(*P);m=L(t)
 if m<15 or t[-1]-t[0]<14:return'insufficient_data',None
 s=[Q(a[max(0,i-2):i+3])for i in R(m)];t0=t[0]
 g=max(.02,Q([abs(a[i+1]-a[i])for i in R(m-1)])/1.4);th=max(.13,.89*g)
 B=Q(s[:m//3],.4);bi=max(R(6,m-6),key=lambda i:Q(s[i:i+8],.4)if t[i-1]-t0>=10 and t[-1]-t[i]>=14 else-9)
 if Q(s[bi:bi+8],.4)-B<=max(.07,.4*g):bi=-1
 if bi<0 and Q(s[-6:],.4)-B>th:bi=m-6
 if bi>=0:
  Pv=Q(s[bi:],.9);e=Pv-B;o=W(t,s,B+.15*e,bi);np=sum(x<o for x in t)
  if e>th and np>=6 and t[np-1]-t0>=10 and m-np>=7 and t[-1]-t[np]>=14:
   pr=s[:np];po=s[np:];U=Q(pr,.75);e2=Pv-U;ew=s[-8:];E=Q(ew);Q9=Q(pr,.9);pk=np+po.index(max(po));u2=U+.2*e2;u3=U+.35*e2
   if Pv-E>=.3*e2 and E-U<=.62*e2 and Q(ew,.75)-U<=.9*e2 and Pv-Q9>max(.1,.3*e):return'spike_recovery',(W(t,s,u2,pk)+W(t,s,u3,pk))/2
   h=L(po)//3;L3=Q(po[2*h:],.4)
   if sum(x>B+.4*e for x in po)>=5 and L3-B>=.45*e and not(Q9>B+.55*e and E<Q9+.5*th):
    sl=(s[np-4]-B)/max(1.,t[np-4]-t[m//6])if np>=12 else 0
    ix=R(0,m,m//40 or 1);u,v=zip(*[(t[i],s[i]-sl*(t[i]-t0))for i in ix]);q=L(u)
    Sv=sum(v);Syy=sum(x*x for x in v)-Sv*Sv/q;se=ke=9e9;prof={}
    for c in R(3,q-4):
     tau=u[c]
     if tau-t0<10 or t[-1]-tau<14:continue
     Z=[0]*4;ZZ=[0]*4;ZY=[0]*4
     for b,cv in zip(u[c:],v[c:]):
      d=b-tau;bs=(1,d,d*d,d**.5)
      for j in R(4):Z[j]+=bs[j];ZZ[j]+=bs[j]*bs[j];ZY[j]+=bs[j]*cv
     for j in R(4):
      zj=Z[j];zz=ZZ[j]-zj*zj/q;zy=ZY[j]-zj*Sv/q
      if zz>0 and zy>0:
       sc=Syy-zy*zy/zz
       if j<1:se=min(se,sc)
       else:ke=min(ke,sc);prof[tau]=min(sc,prof.get(tau,9e9))
    if ke<se*.95:
     e0=min(prof.values());ws=S((tau,(e0/prof[tau])**4)for tau in prof);tot=sum(w for _,w in ws)/2
     for tau,w in ws:
      tot-=w
      if tot<=0:return'sustained_rise',tau
    return'step_stable',(W(t,s,u2,np)+W(t,s,u3,np))/2
 f=B+max(.1,1.3*g);z2=m-1
 while z2>m-10 and a[z2]>f:z2-=1
 el=[i for i in R(z2+1,m)if a[i]>f]
 q0=el[0]if el else 0
 if 2<=L(el)<=5 and t[-1]-(t[z2]+t[q0])/2<8 and sum(x>Q([a[i]for i in el])-.1 for x in s[:q0])<5:return'insufficient_data',None
 return'no_change',None
I=os.getenv('MAKEFUN_INPUT_DIR','/input');O=os.getenv('MAKEFUN_OUTPUT_DIR','/output');os.makedirs(O,exist_ok=1)
for f in os.listdir(I):
 d=json.load(open(I+'/'+f));l,o=C(d['timestamps'],d['values']);json.dump({'label':l,'onset_time':o},open(O+'/'+f[:-3]+'.out','w'))
