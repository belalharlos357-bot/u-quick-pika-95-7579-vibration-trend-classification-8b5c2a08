# Vibration trend classifier v11: log-space floor split, double median smoothing,
# sustained-window scan, rule-C detector, 9-basis grid fit, posterior-median rise onset.
import os,json
from math import log,exp
L=len;S=sorted;R=range
Q=lambda a,p=.5:S(a)[int(p*L(a))]
M=lambda y,r:[Q(y[max(0,i-r):i+r+1])for i in R(L(y))]
J='insufficient_data',None
def W(t,s,l,i):
 while i and s[i-1]>l:i-=1
 while i<L(t)-1 and s[i]<=l:i+=1
 return(t[i-1]+t[i])/2 if i else t[0]
def RC(t,s,a,B,g):  # rule-C: short elevated tail (2-7 pts, <9 d) means insufficient data
 f=B+max(.1,1.3*g);m=L(t);i=m-1;rs=m;dp=0
 while i>=0:
  if a[i]>f:rs=i;i-=1
  elif dp<1 and i>0 and a[i-1]>f:dp+=1;i-=1
  else:break
 if rs<=5 or rs>=m:return 0
 el=[j for j in R(rs,m)if a[j]>f]
 if not 2<=L(el)<=7:return 0
 if t[-1]-(t[rs-1]+t[rs])/2>=9:return 0
 ev=Q([a[j]for j in el])
 return ev-B>.25 and ev-Q(s[:rs],.9)>.1 and sum(x>ev-.1 for x in s[:rs])<8
def C(T,V):
 y=[*map(log,V)];n=L(y);z=S(y)
 k=max(R(3,n-5),key=lambda i:z[i+1]-z[i])if n>8 else-1
 P=[(T[i],y[i])for i in R(n)if y[i]>z[k]]if z[k+1]-z[k]>.9 and (z[k+1]+z[-1]-z[0]-z[k])/2>1.7 else zip(T,y)
 t,a=zip(*P);m=L(t)
 if m<15 or t[-1]-t[0]<14:return J
 a=M(a,1);s=M(a,2);t0=t[0];tl=t[-1]
 g=max(.02,Q([abs(b-c)for b,c in zip(a,a[1:])])/.954);th=max(.13,.85*g)
 B=Q(s[:m//3],.4)
 bi=max(R(6,m-6),key=lambda i:Q(s[i:i+8],.35)if t[i-1]-t0>=10 and tl-t[i]>=14 else-9)
 if Q(s[bi:bi+8],.35)-B<=max(.07,.38*g):bi=-1
 if bi<0 and Q(s[-6:],.4)-B>th:bi=m-6
 if bi>=0:
  Pv=Q(s[max(0,bi-9):],.9);e=Pv-B;o=W(t,s,B+.15*e,bi);np=sum(x<o for x in t)
  if np>=6:B=Q(s[:np],.4);e=Pv-B
  if e>th and np>=6 and t[np-1]-t0>=10 and m-np>=7 and tl-t[np]>=14:
   if RC(t,s,a,B,g):return J
   pr=s[:np];U=Q(pr,.75);e2=Pv-U;ew=s[-8:];E=Q(ew);pk=max(R(np,m),key=lambda i:s[i])
   el=[i for i in R(np,m)if s[i]>B+.4*e]
   wk=(W(t,s,U+.12*e2,pk)+W(t,s,U+.25*e2,pk))/2
   gspk=Pv-E>=.3*e2 and E-U<=.68*e2 and Q(ew,.75)-U<=.9*e2 and e2>max(.1,1.7*g) and el and sum(x>U+.5*e2 for x in s[:el[0]])<=2
   po=s[np:];h=L(po)//3;L2=Q(po[h:2*h],.4);L3=Q(po[2*h:],.4)
   if L(el)>=5 and L3-B>=.45*e and not(Q(pr,.85)>B+.5*e and E<Q(pr,.9)+.5*th):
    ri=L3-L2>max(.06,.13*(L3-B),.3*g)
    ix=R(0,m,max(1,m//80))
    u,v=zip(*[(t[i],a[i])for i in ix]);q=L(u)
    Sv=sum(v);cvv=sum(x*x for x in v)-Sv*Sv/q
    se=ke=pe=9e18;stau=ptau=None;pamp=0;prof={}
    for c in R(q):
     tau=u[c]
     if tau-t0<10 or tl-tau<14:continue
     D=tl-tau;Z=[0.]*9;ZZ=[0.]*9;ZY=[0.]*9
     for ii in R(c+1,q):
      d=u[ii]-tau
      r5=min(d/5,1.);w=min(d/D,1.)
      bs=[1.,min(d/16,1.),d,d*d,d**.5,1-(1-w)**2]+[r5*exp(-max(0.,d-hh)/cc)+.15*r5 for hh,cc in((4,8),(10,18),(16,25))]
      cv=v[ii]
      for j in R(9):bj=bs[j];Z[j]+=bj;ZZ[j]+=bj*bj;ZY[j]+=bj*cv
     for j in R(9):
      cbb=ZZ[j]-Z[j]*Z[j]/q;cbv=ZY[j]-Z[j]*Sv/q
      if cbb<=0 or cbv<=0:continue
      sse=cvv-cbv*cbv/cbb
      if j<2:
       if sse<se:se=sse;stau=tau
      elif j<6:ke=min(ke,sse);prof[tau]=min(sse,prof.get(tau,9e18))
      elif sse<pe:pe=sse;ptau=tau;pamp=cbv/cbb
    mn=min(se,ke)
    if pe<mn*1.15 and (gspk or (pe<mn*.94 and E-U<=.7*e2 and pamp>max(.1,.6*g))):return'spike_recovery',(wk+ptau)/2 if ptau else wk
    if ke<se*.97 or(ri and ke<se*1.05):
     if not prof:return'sustained_rise',o
     e0=min(prof.values());g2=max(e0/(q-6),1e-9)
     ws=[(tau,exp(-(prof[tau]-e0)/(11*g2)))for tau in S(prof)]
     tot=sum(w for _,w in ws);acc=0;pm=ws[-1][0]
     for j,(tau,w)in enumerate(ws):
      acc+=w
      if acc>=tot/2:pm=tau if j==0 else tau-(tau-ws[j-1][0])*(acc-tot/2)/w;break
     ipm=sum(x<pm for x in t)
     gap=o-pm;lp=Q(s[max(0,ipm-2):ipm+3]);lw=Q(s[max(0,np-2):np+2]);lpo=Q(s[np+4:np+10]or[0])
     pm+= .8*gap if gap>10 and lw-lp<.25*(lpo-lw)+.05 else .2*gap
     return'sustained_rise',pm
    si=min(sum(x<stau for x in t),m-1)if stau is not None else np
    wk2=(W(t,s,U+.2*e2,si)+W(t,s,U+.35*e2,si))/2
    return'step_stable',wk2+.3*((stau if stau is not None else wk2)-wk2)
   elif gspk:return'spike_recovery',wk
 if RC(t,s,a,B,g):return J
 return'no_change',None
I=os.getenv('MAKEFUN_INPUT_DIR','/input');O=os.getenv('MAKEFUN_OUTPUT_DIR','/output');os.makedirs(O,exist_ok=1)
for f in os.listdir(I):
 d=json.load(open(I+'/'+f));l,o=C(d['timestamps'],d['values']);json.dump({'label':l,'onset_time':o},open(O+'/'+f[:-3]+'.out','w'))
