import json,os,glob
from math import log,exp
from bisect import bisect_left as BL
L=len;R=range;N=('no_change',None);I='insufficient_data'
def Q(a,p=.5):
 a=sorted(a);return a[min(L(a)-1,int(p*L(a)))]if a else 0
M=lambda y,r:[Q(y[max(0,i-r):i+r+1])for i in R(L(y))]
def W(t,s,B,e,i,f=.2):
 l=B+f*e;k=i
 while k and s[k-1]>l:k-=1
 while k<L(t)-1 and s[k]<=l:k+=1
 return(t[k-1]+t[k])/2 if k else t[0]
def RC(t,a,s,B,g):
 f=B+max(.1,1.3*g);m=L(t)
 z=next((i for i in R(m-1,max(-1,m-10),-1)if a[i]<=f),-1)
 if z<0:return N
 el=[i for i in R(z+1,m)if a[i]>f]
 if not 2<=L(el)<=5:return N
 q=el[0];T=Q(a[i]for i in el)
 if t[-1]-(t[z]+t[q])/2>=9 or sum(x>T-.1 for x in s[:q])>=5:return N
 return I,None
def GR(t,s):
 t0=t[0];sp=t[-1]-t0;m=L(t);r=sp/16
 ix=R(0,m,max(1,m//64));u=[(t[i]-t0)/sp for i in ix];v=[s[i]for i in ix];q=L(u)
 Sy=sum(v);Syy=sum(x*x for x in v);Sx=sum(u);Sxx=sum(x*x for x in u);Sxy=sum(x*y for x,y in zip(u,v));Rl=[]
 a9=9/sp;a14=1-14/sp
 for c in R(3,q-4):
  uc=u[c]
  if not a9<=uc<=a14:continue
  Z=[0.]*5;ZZ=[0.]*5;ZY=[0.]*5;XZ=[0.]*5;Fx=Fxx=Fxy=0.
  for b,cv in zip(u,v):
   x=min(b,uc);Fx+=x;Fxx+=x*x;Fxy+=x*cv
   d=b-uc
   if d<=0:continue
   bs=(1.,min(1.,d*r),d,d*d,d**.5)
   for j in R(5):
    Z[j]+=bs[j];ZZ[j]+=bs[j]*bs[j];ZY[j]+=bs[j]*cv;XZ[j]+=(x if j<2 else b)*bs[j]
  for j in R(5):
   sx,sxx,sxy=(Fx,Fxx,Fxy)if j<2 else(Sx,Sxx,Sxy)
   xx=sxx-sx*sx/q;zz=ZZ[j]-Z[j]*Z[j]/q;xz=XZ[j]-sx*Z[j]/q;xy=sxy-sx*Sy/q;zy=ZY[j]-Z[j]*Sy/q
   A=xx*zz-xz*xz
   if A<=0:continue
   cf=(zy*xx-xy*xz)/A
   if cf<=0:continue
   Rl.append((Syy-Sy*Sy/q-((xy*zz-zy*xz)/A*xy+cf*zy),t[ix[c]],j))
 return Rl,q
def PM(Rl,q):
 e0=min(r[0]for r in Rl);g2=max(e0/(q-5),1e-9)
 ws=sorted((r[1],exp(-(r[0]-e0)/(12*g2)))for r in Rl);tot=sum(w for _,w in ws);acc=0
 for j,(tau,w)in enumerate(ws):
  acc+=w
  if acc>=tot/2:return tau if j==0 else tau-(tau-ws[j-1][0])*(acc-tot/2)/w
 return ws[-1][0]
def C(T,V):
 y=[*map(log,V)];n=L(y);z=sorted(y);A=R(n)
 k=max(R(3,n-5),key=lambda i:z[i+1]-z[i])if n>8 else-1
 if z[k+1]-z[k]>.9 and Q(z[k+1:])-Q(z[:k+1])>=1.7:A=[i for i in R(n)if y[i]>z[k]]
 t=[T[i]for i in A];a=[y[i]for i in A];m=L(t)
 if m<15 or t[-1]-t[0]<14:return I,None
 a=M(a,1);s=M(a,2);t0=t[0];sp=t[-1]-t0
 g=max(.02,Q(abs(a[i+1]-a[i])for i in R(m-1))/.954)
 B=Q(s[:m//3],.4)
 bi=-1;bs=max(.07,.38*g)
 for i in R(6,m-6):
  if t[i-1]-t0<10 or t[-1]-t[i]<14:continue
  sc=Q(s[i:i+8],.4)-B
  if sc>bs:bs=sc;bi=i
 if bi<0 and Q(s[-6:],.4)-B>max(.11,.7*g):bi=m-6
 if bi<0:return RC(t,a,s,B,g)
 Pv=Q(s[max(0,bi-9):],.9);e=Pv-B;o=W(t,s,B,e,bi,.15);np=BL(t,o)
 if np>=6:B=Q(s[:np],.4);e=Pv-B
 th=max(.11,.7*g)
 if e<th or np<6 or t[np-1]-t0<10 or m-np<7 or t[-1]-t[np]<14:return RC(t,a,s,B,g)
 pr=s[:np];ew=s[-max(6,m//8):]
 E=Q(ew);E7=Q(ew,.75);U=Q(pr,.75);e2=Pv-U
 pk=max(R(np,m),key=lambda i:s[i])
 el=[i for i in R(np,m)if s[i]>B+.4*e]
 st=[i for i in R(np,m)if s[i]>B+.7*e]
 pgap=Pv-Q(pr,.9);pre=sum(x>Pv-.25*e for x in s[:el[0]])if el else 9
 ss=t[st[-1]]-t[st[0]]if st else 0
 if Pv-E>=.3*e2 and E-U<=.62*e2 and E7-U<=.9*e2 and pgap>max(.1,.3*e) and pre<=2 and((L(st)>=3 and ss>=4)or(L(st)>=5 and ss>=2)):return'spike_recovery',W(t,s,U,e2,pk,.35)
 po=s[np:];h=L(po)//3
 L2=Q(po[h:2*h],.4);L3=Q(po[2*h:],.4)
 if L(el)<5 or L3-B<.45*e:return RC(t,a,s,B,g)
 if Q(pr,.85)>B+.5*e and E<Q(pr,.9)+.5*th:return RC(t,a,s,B,g)
 i32=L3-L2;et=max(.1,L3-B)
 ri=i32>max(.06,.13*et,.3*g)
 Rl,q=GR(t,s)
 SR=[x for x in Rl if x[2]<2];KR=[x for x in Rl if x[2]>=2]
 se=min(x[0]for x in SR)if SR else 9e9;ke=min(x[0]for x in KR)if KR else 9e9
 if ke<se*1.05 or(ri and ke<se*1.3):
  prof={}
  for x in KR:prof[x[1]]=min(x[0],prof.get(x[1],9e9))
  return'sustained_rise',PM([(v,k)for k,v in prof.items()],q)if prof else o
 stau=min(SR)[1]if SR else o
 si=min(BL(t,stau),m-1)
 return'step_stable',(W(t,s,U,e2,si,.2)+W(t,s,U,e2,si,.35))/2
I2=os.getenv('MAKEFUN_INPUT_DIR','/input');O=os.getenv('MAKEFUN_OUTPUT_DIR','/output');os.makedirs(O,exist_ok=1)
for f in glob.glob(I2+'/*.in'):
 d=json.load(open(f));l,o=C(d['timestamps'],d['values']);json.dump({'label':l,'onset_time':o},open(O+'/'+f.split('/')[-1][:-3]+'.out','w'))
