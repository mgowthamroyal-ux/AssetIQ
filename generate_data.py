"""Generates synthetic EAM datasets into /data (seeded, reproducible)."""
import numpy as np, pandas as pd, os
rng=np.random.default_rng(42); os.makedirs('data',exist_ok=True)
END=pd.Timestamp('2026-12-15'); S=END-pd.Timedelta(days=180); N=500
amb=lambda d: 22+6*np.sin((d.dayofyear-80)/365*2*np.pi)
T=['Pump','Motor','Compressor','Generator','HVAC','Server','Vehicle']
typ=rng.choice(T,N,p=[.2,.25,.1,.08,.12,.15,.1]); crit=rng.choice(['Low','Medium','High','Critical'],N,p=[.3,.35,.25,.1])
BASE=dict(Pump=30000,Motor=12000,Compressor=90000,Generator=120000,HVAC=45000,Server=25000,Vehicle=35000)
LIFE=dict(Pump=15,Motor=12,Compressor=20,Generator=25,HVAC=15,Server=5,Vehicle=10)
ids=[f'A{i:04d}' for i in range(N)]; life=np.array([LIFE[t] for t in typ]); age=rng.uniform(.1,1,N)*life*1.1
cost=np.array([BASE[t] for t in typ])*rng.uniform(.7,1.4,N)
A=pd.DataFrame(dict(asset_id=ids,name=[f'{t}-{i:03d}' for i,t in enumerate(typ)],type=typ,
 location=rng.choice(['Plant A','Plant B','Plant C','Warehouse','Data Center'],N),criticality=crit,
 install_date=(END-pd.to_timedelta(age*365,unit='D')).normalize(),cost=cost.round(0),expected_life_years=life,
 status=rng.choice(['Active','Maintenance','Retired'],N,p=[.88,.08,.04]),
 manufacturer=rng.choice(['Siemens','ABB','Grundfos','Atlas','Carrier','Dell','Tata'],N),
 operator=rng.choice([f'O{i}' for i in range(1,6)],N),engineer=rng.choice([f'E{i}' for i in range(1,9)],N)))
A['current_book_value']=(A.cost*np.clip(1-age/life,.1,1)).round(0); A.to_csv('data/assets.csv',index=False)
ix=lambda t:[i for i in range(N) if typ[i]==t]
lines=[i for i in range(N) if typ[i] in('Compressor','Generator','HVAC')]; pumps=ix('Pump')
H=[(ids[rng.choice(lines)],ids[i]) for i in pumps]+[(ids[rng.choice(pumps)],ids[i]) for i in ix('Motor')]
pd.DataFrame(H,columns=['parent_id','child_id']).to_csv('data/asset_hierarchy.csv',index=False)
bad=rng.random(N)<.08
has=np.array([(typ[i] in T[:5]) and A.status[i]!='Retired' and rng.random()>.05 for i in range(N)]); sa=np.where(has)[0]
w=np.where(bad[sa],6.,1.); w/=w.sum(); NF=230; fa=rng.choice(sa,NF,p=w); fdt=S+pd.to_timedelta(rng.integers(50,180,NF),unit='D')
modes=['Bearing','Seal','Electrical','Corrosion','Wear','Overheat']
RC=dict(Bearing='Lubrication degradation',Seal='Seal aging and pressure cycling',Electrical='Insulation breakdown',Corrosion='Moisture ingress',Wear='Misalignment',Overheat='Blocked cooling')
fm=rng.choice(modes,NF); fdh=rng.gamma(4,8,NF).round(1)+2; fco=(np.array([BASE[typ[i]] for i in fa])*rng.uniform(.15,.4,NF)).round(0)
mag=rng.uniform(.35,1,NF); lead=rng.integers(20,46,NF); sud=rng.random(NF)<.2
F=pd.DataFrame(dict(failure_id=[f'F{i:04d}' for i in range(NF)],asset_id=[ids[i] for i in fa],failure_date=fdt,failure_mode=fm,root_cause=[RC[m] for m in fm],downtime_hours=fdh,cost=fco)); F.to_csv('data/failure_events.csv',index=False)
days=pd.date_range(S,END); n=len(days); rows=[]
for i in sa:
    b=dict(t=rng.uniform(55,75),v=rng.uniform(1.5,3),p=rng.uniform(4,8),c=rng.uniform(10,40),r=rng.uniform(1400,3000),o=rng.uniform(80,95))
    dr=np.zeros(n)
    for q in np.where(F.asset_id==ids[i])[0]:
        if sud[q]: continue
        k=(F.failure_date[q]-S).days; L_=lead[q]; j=np.arange(max(0,k-L_),min(k,n-1)+1); dr[j]=np.maximum(dr[j],mag[q]*np.clip((j-(k-L_))/L_,0,1)**1.5)
    a_=amb(days).values
    rows.append(pd.DataFrame(dict(timestamp=days,asset_id=ids[i],temperature_c=b['t']+rng.normal(0,2.5,n)+.3*(a_-22)+18*dr,
     vibration_mm_s=b['v']+rng.normal(0,.6,n)+4*dr,pressure_bar=b['p']+rng.normal(0,.2,n)-1.2*dr,current_a=b['c']+rng.normal(0,1,n)+6*dr,
     rpm=b['r']+rng.normal(0,20,n),oil_quality_index=b['o']+rng.normal(0,1.2,n)-25*dr)))
pd.concat(rows).round(3).to_csv('data/sensor_data.csv',index=False)
wa=np.where(bad,3.,1.); wa/=wa.sum(); m=4770; a=rng.choice(N,m,p=wa); op=END-pd.to_timedelta(rng.integers(0,1095,m),unit='D')
ty=rng.choice(['Preventive','Corrective','Emergency'],m,p=[.65,.3,.05])
dh=np.where(ty=='Preventive',rng.gamma(2,1,m),np.where(ty=='Corrective',rng.gamma(3,3,m),rng.gamma(4,8,m)))
cs=np.array([BASE[typ[i]] for i in a])*np.where(ty=='Preventive',.01,np.where(ty=='Corrective',.06,.25))*rng.uniform(.5,1.5,m)
parts=[f'SP{i:03d}' for i in range(1,61)]; tech=[f'T{i:02d}' for i in range(1,16)]
MH=pd.DataFrame(dict(asset_id=[ids[i] for i in a],type=ty,opened_date=op.normalize(),cost=cs.round(0),downtime_hours=dh.round(1)))
E=pd.DataFrame(dict(asset_id=F.asset_id,type='Emergency',opened_date=F.failure_date,cost=F.cost,downtime_hours=F.downtime_hours))
MH=pd.concat([MH,E],ignore_index=True); k=len(MH)
MH['closed_date']=MH.opened_date+pd.to_timedelta(np.maximum(1,(MH.downtime_hours/24).round()+rng.integers(0,3,k)),unit='D')
MH['technician']=rng.choice(tech,k); MH['parts_used']=rng.choice(parts,k); MH['resolution_notes']=MH.type.map(dict(Preventive='Routine service completed',Corrective='Fault repaired and tested',Emergency='Emergency repair after breakdown'))
MH.insert(0,'wo_id',[f'WO{i:05d}' for i in range(k)]); MH.to_csv('data/maintenance_history.csv',index=False)
rec=MH[MH.opened_date>=END-pd.Timedelta(days=90)].copy(); rec['status']=np.where(rec.closed_date>END,'In Progress','Closed')
op_=pd.DataFrame(dict(asset_id=rng.choice(ids,120),type=rng.choice(['Preventive','Corrective'],120),opened_date=END-pd.to_timedelta(rng.integers(0,20,120),unit='D'),technician=rng.choice(tech,120),status='Open'))
op_.insert(0,'wo_id',[f'WO9{i:04d}' for i in range(120)]); WO=pd.concat([rec[['wo_id','asset_id','type','opened_date','technician','status']],op_],ignore_index=True)
WO['priority']=rng.choice(['Low','Medium','High','Urgent'],len(WO),p=[.3,.4,.2,.1]); WO.to_csv('data/work_orders.csv',index=False)
sup=pd.DataFrame(dict(supplier_id=[f'S{i:02d}' for i in range(1,13)],name=[f'Supplier {i}' for i in range(1,13)],lead_time_days=rng.integers(3,45,12),reliability=rng.uniform(.8,.99,12).round(2))); sup.to_csv('data/suppliers.csv',index=False)
at=rng.choice(T,60); uc=rng.uniform(50,3000,60).round(0); au=rng.uniform(.02,.6,60); lt=rng.integers(5,45,60)
SP=pd.DataFrame(dict(part_id=parts,name=[f'{t} part {i}' for i,t in enumerate(at)],asset_type=at,unit_cost=uc,avg_daily_use=au.round(3),sigma_use=(au*.5).round(3),
 lead_time_days=lt,sigma_lt=(lt*.2).round(1),supplier_id=rng.choice(sup.supplier_id,60)))
SP['min_stock']=1; SP['current_stock']=np.maximum(0,(au*lt*rng.uniform(.3,3,60)).round()).astype(int); SP.to_csv('data/spare_parts.csv',index=False)
pd.DataFrame(dict(asset_id=ids,cost=A.cost,annual_depreciation=(A.cost*.9/life).round(0),book_value=A.current_book_value,years_remaining=np.maximum(life-age,0).round(1))).to_csv('data/depreciation.csv',index=False)
print('data ok',len(A),len(MH),len(F),len(sa),'sensor assets')
