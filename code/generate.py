import numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]
K=['traffic_gb','active_users','call_setup_success','call_drop_rate','handover_success','signal_quality','retransmission_rate','latency_ms','cpu_load','unit_temperature','supply_voltage','uplink_interference']
def main(seed=42):
 rng=np.random.default_rng(seed); ts=pd.date_range('2026-01-01',periods=2016,freq='15min'); rows=[]; labs=[]; fs=['F1','F2','F3','F4','F5','F6']
 for s in range(10):
  urban=.5+.06*(s%5); h=ts.hour+ts.minute/60; demand=(30+80*urban)*(.15+.85*np.exp(-((h-19)/5)**2))*np.where(ts.dayofweek<5,1,.8); a=[]
  for i,t in enumerate(ts):
   tr=max(.1,demand[i]+rng.normal(0,2+.06*demand[i])); u=max(1,tr*7+rng.normal(0,5)); it=-108+rng.normal(0,1.5); sig=-93+.03*tr+.2*(it+108)+rng.normal(0,1); dr=max(.02,.2+.01*tr+.12*(it+108)+rng.normal(0,.1)); re=max(.05,.8+.02*tr+.25*(it+108)+rng.normal(0,.2)); ho=99.4-.01*tr+rng.normal(0,.1); cs=99.5-.008*tr+rng.normal(0,.1); lat=15+.22*tr+re+rng.normal(0,2); cpu=18+.42*tr+rng.normal(0,3); temp=28+.15*cpu+rng.normal(0,1); volt=48+rng.normal(0,.1); a.append([f'site_{s:02d}',t,tr,u,cs,dr,ho,sig,re,lat,cpu,temp,volt,it])
  for j,start in enumerate([(10+s%3)*96+10,(14+s%4)*96+30,(18+s%2)*96+45]):
   f=fs[(s+j)%6]; dur={'F1':64,'F2':96,'F3':24,'F4':16,'F5':8,'F6':20}[f]; aff=[]
   for q in range(dur):
    r=a[start+q]; p=(q+1)/dur
    if f=='F1': r[7]-=5*p;r[5]+=1*p;r[8]+=3*p;aff=['signal_quality','call_drop_rate','retransmission_rate']
    elif f=='F2': r[6]-=2.3*p;aff=['handover_success']
    elif f=='F3': w=np.sin(q*1.7);r[12]+=w;r[10]+=8*w;r[11]+=4*w;aff=['supply_voltage','cpu_load','unit_temperature']
    elif f=='F4': r[2]*=.05;r[3]*=.05;aff=['traffic_gb','active_users']
    elif f=='F5': r[13]+=12;r[7]-=4;r[5]+=1.5;r[6]-=1.5;aff=['uplink_interference','signal_quality','call_drop_rate','handover_success']
    else: r[2]*=1.6;r[3]*=1.5;r[9]+=15;r[10]+=15;aff=['traffic_gb','active_users','latency_ms','cpu_load']
   labs.append([f'site_{s:02d}',f,ts[start],ts[start+dur-1],';'.join(aff)])
  rows+=a
 d=pd.DataFrame(rows,columns=['site_id','timestamp']+K)
 for c in K:d.loc[rng.random(len(d))<.01,c]=np.nan
 d.to_csv(R/'data/telemetry.csv',index=False);pd.DataFrame(labs,columns=['site_id','fault_type','start_ts','end_ts','affected_kpis']).to_csv(R/'ground_truth/fault_labels.csv',index=False)
if __name__=='__main__':main()
