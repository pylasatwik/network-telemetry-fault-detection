import pandas as pd,numpy as np
from pathlib import Path
from sklearn.ensemble import IsolationForest
R=Path(__file__).resolve().parents[1];K=['traffic_gb','active_users','call_setup_success','call_drop_rate','handover_success','signal_quality','retransmission_rate','latency_ms','cpu_load','unit_temperature','supply_voltage','uplink_interference']
def main():
 d=pd.read_csv(R/'data/telemetry.csv',parse_dates=['timestamp']);out=[]
 for _,g in d.groupby('site_id'):
  g=g.sort_values('timestamp').copy();tr=g.iloc[:960];med=tr[K].median();x=g[K].ffill().fillna(med);mad=(tr[K]-med).abs().median().replace(0,1);z=((x-med)/mad).abs();m=IsolationForest(n_estimators=200,random_state=42,contamination=.02).fit(x.iloc[:960]);score=-m.score_samples(x);th=np.quantile(score[:960],.985);g['anomaly_score']=score;g['alert']=score>th;g['top3_kpis']=z.apply(lambda r:';'.join(r.nlargest(3).index),axis=1);g['predicted_fault']=g.top3_kpis.map(lambda x:'F3' if 'supply_voltage'in x else 'F5' if 'uplink_interference'in x else 'F4_or_F6' if 'traffic_gb'in x and 'active_users'in x else 'F2' if 'handover_success'in x else 'F1');out.append(g)
 pd.concat(out).to_csv(R/'data/scored_telemetry.csv',index=False)
if __name__=='__main__':main()
