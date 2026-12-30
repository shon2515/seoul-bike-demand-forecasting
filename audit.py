from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
root=Path('v2_full')
d=pd.read_csv('data/SeoulBikeData.csv',encoding='latin1')
d.index=pd.to_datetime(d.Date,format='%d/%m/%Y')+pd.to_timedelta(d.Hour,unit='h')
b=pd.read_csv(root/'benchmark.csv',index_col=['Lead','Model'])
assert len(b)==36
rows=[]
for h in [1,6,24]:
    p=pd.read_csv(root/f'predictions_{h}.csv',index_col=0,parse_dates=True)
    y=p.pop('actual')
    assert y.index.equals(d.index[-1344:]) and y.equals(d['Rented Bike Count'].iloc[-1344:])
    active=d.loc[y.index,'Functioning Day']=='Yes'
    v=pd.read_csv(root/f'validation_{h}.csv',index_col=0).mean()
    e=p.sub(y,axis=0)
    t=b.loc[h].loc[p.columns]
    assert t.index[t.Selected].tolist()==[v.idxmin()]
    for k,z in zip(['ValidationMAE','MAE','RMSE','WAPE_pct','ActiveMAE','Bias'],[v,e.abs().mean(),np.sqrt((e**2).mean()),100*e.abs().sum()/y.sum(),e[active].abs().mean(),e.mean()]):
        np.testing.assert_allclose(t[k],z[t.index],atol=.0001)
    for name in p:
        a=e[name].abs()
        rows.append([h,name,a[active].mean(),a[~active].mean(),100*a[~active].sum()/a.sum()])
    print(h,v.idxmin(),t.ActiveMAE.idxmin(), (~active).sum(),rows[-1])
r=pd.DataFrame(rows,columns=['hours','model','active_MAE','closed_MAE','closed_error_pct'])
print(r[r.model=='Random Forest'])
r.to_csv('service_audit.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(14,7))
fig.subplots_adjust(left=.17,right=.98,wspace=.13,top=.77,bottom=.14)
fig.text(.04,.91,'Seoul bike rentals   /   Forecast accuracy',fontsize=24,weight='bold',color='#142f44')
fig.text(.04,.84,'Mean absolute error in rentals per hour   •   Lower is better   •   6 Oct – 30 Nov 2018',fontsize=14)
order=b.loc[1].sort_values('MAE').index
for ax,h in zip(axes,[1,6,24]):
    t=b.loc[h].loc[order]
    bars=ax.barh(order,t.MAE,color=np.where(t.Selected,'#087f73','#b7cbdc'),height=.65)
    ax.bar_label(bars,fmt='%.1f',padding=4,fontsize=11)
    ax.set_xlim(0,700 if h==6 else 410)
    ax.invert_yaxis()
    ax.set_title(f'{h} hour'+('s' if h>1 else '')+' ahead',weight='bold')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelleft=h==1,labelsize=11)
    ax.set_xticks([])
fig.text(.04,.048,'Teal marks the validation choice. Each panel has its own scale. At 24 hours both baselines coincide.',fontsize=12,color='#087f73')
plt.savefig('comparison.png',dpi=150)
