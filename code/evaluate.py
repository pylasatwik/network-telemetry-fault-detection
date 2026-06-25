import pandas as pd,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def main():
 d=pd.read_csv(R/'data/scored_telemetry.csv',parse_dates=['timestamp']);y=pd.read_csv(R/'ground_truth/fault_labels.csv',parse_dates=['start_ts','end_ts']);d=d[d.timestamp>=d.timestamp.min()+pd.Timedelta(days=10)];truth=pd.Series(False,index=d.index);hits=0
 for _,e in y.iterrows():
  truth|=(d.site_id.eq(e.site_id)&d.timestamp.between(e.start_ts,e.end_ts));hits+=bool((d.site_id.eq(e.site_id)&d.timestamp.between(e.start_ts,e.end_ts)&d.alert).any())
 tp=(d.alert&truth).sum();fp=(d.alert&~truth).sum();fn=(~d.alert&truth).sum();p=tp/(tp+fp) if tp+fp else 0;r=tp/(tp+fn) if tp+fn else 0;res={'point_precision':p,'point_recall':r,'point_f1':2*p*r/(p+r) if p+r else 0,'event_recall':hits/len(y),'false_alert_points_per_site_day':fp/110};(R/'outputs/metrics.json').write_text(json.dumps(res,indent=2));print(res)
if __name__=='__main__':main()
