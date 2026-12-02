from pathlib import Path
from io import StringIO
import streamlit as st
import plotly.express as px
import numpy as np
import pandas as pd

CASES = ['acute_watery_diarrhea_cases','acute_bloody_diarrhea_cases','cholera_cases','typhoid_cases']
COUNTS = ['population','total_households','households_safe_water','households_improved_water','water_samples_tested','water_samples_passing']+CASES
NUM = COUNTS+['latitude','longitude']

def prepare(d):
    d=d.copy()
    if not {'psgc','barangay','year'}.issubset(d): raise ValueError('Missing required identifiers.')
    d['psgc']=d.psgc.astype(str).str.strip()
    d['year']=pd.to_numeric(d.year,errors='raise')
    if d[['psgc','barangay','year']].isna().any().any() or d.duplicated(['psgc','year']).any(): raise ValueError('Missing identifiers or duplicate barangay-year rows.')
    for c in NUM:
        if c not in d: d[c]=np.nan
        d[c]=pd.to_numeric(d[c],errors='raise')
    for c in COUNTS:
        if ((d[c]<0)|((d[c]%1!=0)&d[c].notna())).any(): raise ValueError(f'Invalid count: {c}')
    for a,b in [('households_safe_water','total_households'),('households_improved_water','total_households'),('water_samples_passing','water_samples_tested')]:
        if (d[a]>d[b]).any(): raise ValueError(f'{a} exceeds {b}')
    if ((d.latitude.abs()>90)|(d.longitude.abs()>180)).any(): raise ValueError('Invalid coordinates.')
    d['safe_water_pct']=100*d.households_safe_water/d.total_households.replace(0,np.nan)
    d['improved_water_pct']=100*d.households_improved_water/d.total_households.replace(0,np.nan)
    d['pass_pct']=100*d.water_samples_passing/d.water_samples_tested.replace(0,np.nan)
    for c in CASES: d[c+'_rate']=1000*d[c]/d.population.replace(0,np.nan)
    return d

def correlation(d,x,y,method):
    a=d[[x,y]].dropna()
    if len(a)<5 or min(a.nunique())<2: return None
    if method=='Spearman': a=a.rank()
    u,v=a[x].to_numpy(),a[y].to_numpy()
    r=float(np.corrcoef(u,v)[0,1]); rng=np.random.default_rng(42)
    sims=[abs(np.corrcoef(u,rng.permutation(v))[0,1]) for _ in range(499)]
    return len(a),r,(1+sum(t>=abs(r)-1e-12 for t in sims))/500

def clusters(d,x,y,k):
    a=d.dropna(subset=[x,y,'latitude','longitude']).copy()
    z=a[[x,y,'latitude','longitude']].to_numpy(float)
    if len(z)<=k or len(np.unique(z,axis=0))<k: return None
    sd=z.std(axis=0); z=(z-z.mean(axis=0))/np.where(sd==0,1,sd)
    rng=np.random.default_rng(42); best=None
    for _ in range(20):
        centers=z[rng.choice(len(z),k,replace=False)].copy()
        for _ in range(100):
            labels=((z[:,None]-centers[None,:])**2).sum(axis=2).argmin(axis=1)
            if len(np.unique(labels))<k: break
            new=np.array([z[labels==j].mean(axis=0) for j in range(k)])
            if np.allclose(new,centers): break
            centers=new
        if len(np.unique(labels))!=k: continue
        loss=((z-centers[labels])**2).sum()
        if best is None or loss<best[0]: best=(loss,labels.copy())
    if best is None: return None
    labels=best[1]; dist=np.linalg.norm(z[:,None]-z[None,:],axis=2); scores=[]
    for i,j in enumerate(labels):
        own=labels==j; own[i]=False
        if not own.any(): scores.append(0); continue
        av=dist[i,own].mean(); bv=min(dist[i,labels==t].mean() for t in range(k) if t!=j)
        scores.append((bv-av)/max(av,bv) if max(av,bv)>0 else 0)
    a['cluster']=(labels+1).astype(str); return a,float(np.mean(scores))

def moran(d,metric):
    a=d.dropna(subset=[metric,'latitude','longitude']).copy(); n=len(a)
    if n<5 or a[metric].nunique()<2: return None
    xy=a[['latitude','longitude']].to_numpy(dtype=float,copy=True); xy[:,1]*=np.cos(np.deg2rad(xy[:,0].mean()))
    dist=np.linalg.norm(xy[:,None]-xy[None,:],axis=2); np.fill_diagonal(dist,np.inf)
    if (dist==0).any(): return None
    w=1/dist; w/=w.sum(axis=1,keepdims=True); z=a[metric].to_numpy()-a[metric].mean()
    def stat(v): return float(n/w.sum()*(v@w@v)/(v@v))
    obs=stat(z); expected=-1/(n-1); rng=np.random.default_rng(42); sims=np.array([stat(rng.permutation(z)) for _ in range(999)])
    p=(1+sum(abs(sims-expected)>=abs(obs-expected)))/1000
    return n,obs,p


st.set_page_config(page_title='AquaWatch Rosario',page_icon='💧',layout='wide')
ROOT=Path(__file__).resolve().parent

def data_path(filename):
    for candidate in (ROOT / filename, ROOT / "data" / filename):
        if candidate.is_file():
            return candidate
    st.error(f"Missing dataset: {filename}. Upload it to the repository root or data folder.")
    st.stop()

st.markdown('''<style>.block-container{padding-top:2rem;max-width:1450px} [data-testid="stMetric"]{background:#fff;border:1px solid #dce8ec;border-radius:14px;padding:16px} h1,h2,h3{letter-spacing:-.03em}</style>''',unsafe_allow_html=True)
st.sidebar.title('💧 AQUAWATCH ROSARIO')
st.sidebar.caption('ROSARIO • AGUSAN DEL SUR | CAPSTONE 1')
page=st.sidebar.radio('Navigation',['Overview','Data exploration','Data mining','Spatial visualization','Insights & decision support','Reporting','Data sources'])
base=pd.read_csv(StringIO('psgc,barangay,year,urban_rural,population,total_households,households_safe_water,households_improved_water,acute_watery_diarrhea_cases,acute_bloody_diarrhea_cases,cholera_cases,typhoid_cases,water_samples_tested,water_samples_passing,latitude,longitude,population_source,wash_health_status\n1600307001,Bayugan 3,2024,Urban,14754,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307002,Cabantao,2024,Rural,1971,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307003,Cabawan,2024,Rural,1733,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307004,Marfil,2024,Rural,1875,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307005,Novele,2024,Rural,2649,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307006,Poblacion,2024,Urban,5519,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307007,Santa Cruz,2024,Urban,10359,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307008,Tagbayagan,2024,Rural,2610,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307009,Wasi-an,2024,Rural,4729,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307010,Libuac,2024,Rural,3296,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307011,Maligaya,2024,Rural,1712,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n'),dtype={"psgc":str})
water=pd.read_csv(StringIO('municipality,year,total_households,own_faucet_community_system,shared_faucet_community_system,own_piped_deep_well,source\nRosario,2020,11671,1740,1813,634,PSA Caraga Table 1.19 https://rssocaraga.psa.gov.ph/system/files/publication/RSSO-Pub-WPR2026938.pdf#page=130\n'))
upload=st.sidebar.file_uploader('Upload authorized barangay-year CSV',type='csv')
try:
    raw=pd.read_csv(upload,dtype={'psgc':str}) if upload is not None else base
    if raw.empty: raise ValueError('Dataset has no records.')
    if not set(raw.psgc).issubset(set(base.psgc)): raise ValueError('Only Rosario PSGC codes are accepted.')
    if not raw.psgc.map(base.set_index('psgc').barangay).eq(raw.barangay).all(): raise ValueError('Barangay names must match official PSGC codes.')
    d=prepare(raw)
except Exception as e:
    st.error(f'Dataset rejected: {e}'); st.stop()
st.sidebar.caption('Upload aggregate, authorized data only. Do not upload patient names or addresses.')
year=st.sidebar.selectbox('Observation year',sorted(d.year.unique(),reverse=True))
names=sorted(d[d.year==year].barangay.unique()); chosen=st.sidebar.multiselect('Barangays',names,default=names)
f=d[(d.year==year)&d.barangay.isin(chosen)].copy()
disease=st.sidebar.selectbox('Disease indicator',CASES,format_func=lambda s:s.replace('_cases','').replace('_',' ').title())
y=disease+'_rate'; x='safe_water_pct'
st.title('AquaWatch Rosario')
st.caption('Potable Water Access and Waterborne Disease Correlation Analysis Using Spatial Data Mining with an Interactive WASH Dashboard')
st.info('Uploaded data — provenance must be reviewed before use.' if upload else 'Supplied PSA population extract. Verify against the original source before research use. WASH and disease records are pending.')
if f.empty: st.warning('Select at least one barangay.'); st.stop()

def metric_total(c):
    return f'{f[c].sum():,.0f}' if f[c].notna().all() else 'Not available'
def pooled(a,b):
    return f'{100*f[a].sum()/f[b].sum():.1f}%' if f[[a,b]].notna().all().all() and f[b].sum()>0 else 'Not available'
def chart(fig): st.plotly_chart(fig,use_container_width=True)
def download(data,name): st.download_button('Download '+name,data.to_csv(index=False).encode(),name+'.csv','text/csv')
if page=='Overview':
    st.subheader(f'Community overview | {year}')
    a,b,c,e=st.columns(4); a.metric('Selected barangays',len(f)); b.metric('Population',metric_total('population')); c.metric('Safe water access',pooled('households_safe_water','total_households')); e.metric('Selected disease cases',metric_total(disease))
    left,right=st.columns([3,2])
    with left: chart(px.bar(f.sort_values('population'),x='population',y='barangay',orientation='h',title='Population by barangay',color_discrete_sequence=['#087E8B']))
    with right:
        w=water.iloc[0]; st.subheader('Municipal water sources · 2020'); st.caption('Separate census year and geographic level; not joined to 2024 barangay data.')
        chart(px.bar(x=['Own faucet','Shared faucet','Own piped deep well'],y=[w.own_faucet_community_system,w.shared_faucet_community_system,w.own_piped_deep_well],labels={'x':'Selected source categories','y':'Households'},color_discrete_sequence=['#4195B4']))
    st.caption('A water source type alone does not establish potability.')
elif page=='Data exploration':
    st.subheader('Dataset completeness & distributions'); st.dataframe(f,use_container_width=True,hide_index=True)
    missing=f[NUM].isna().sum().rename('missing').reset_index(); chart(px.bar(missing,x='missing',y='index',orientation='h',title='Missing values by field'))
    col=st.selectbox('Distribution variable',NUM); chart(px.histogram(f,x=col,title='Distribution of available values')) if f[col].notna().any() else st.info('No reported values for this variable.'); st.dataframe(f[NUM].describe().T)
    download(f,'filtered_records')
elif page=='Data mining':
    st.subheader('Association analysis'); method=st.selectbox('Correlation method',['Spearman','Pearson']); result=correlation(f,x,y,method)
    if result:
        n,r,p=result; a,b,c=st.columns(3); a.metric('Complete pairs',n); b.metric('Correlation',f'{r:.3f}'); c.metric('Permutation p-value',f'{p:.4f}'); chart(px.scatter(f,x=x,y=y,hover_name='barangay',labels={x:'Safe water access (%)',y:'Cases per 1,000 residents'})); st.write(f'Direction: {"negative" if r<0 else "positive" if r>0 else "none"}. Correlation is not causation. Spatial dependence may invalidate unrestricted permutation p-values.')
    else: st.warning('Correlation unavailable: at least five complete, varying barangay observations are required.')
    st.subheader('Spatial pattern mining'); mi=moran(f,y)
    if mi: st.write(f'Global Moran’s I: {mi[1]:.3f} | permutation p: {mi[2]:.3f} | n={mi[0]}'); st.caption('Inverse-distance weights; row standardized; 999 permutations. Exploratory only.')
    else: st.warning('Moran’s I requires at least five distinct locations with varying disease rates.')
    k=st.slider('Spatial K-means clusters',2,4,2); res=clusters(f,x,y,k)
    if res:
        a,s=res; st.metric('Silhouette score',f'{s:.3f}'); chart(px.scatter(a,x='longitude',y='latitude',color='cluster',hover_name='barangay',title='Spatial feature clusters')); st.dataframe(a[['barangay',x,y,'cluster']]); st.caption('Standardized access, disease rate and coordinates; cluster labels do not imply risk ranking.')
    else: st.warning('Spatial clustering awaits complete water access, disease and coordinate records.')
elif page=='Spatial visualization':
    st.subheader('Geographic patterns'); col=st.selectbox('Map indicator',['population',x,y,'pass_pct']); a=f.dropna(subset=['latitude','longitude',col]);
    if len(a): chart(px.scatter_map(a,lat='latitude',lon='longitude',color=col,hover_name='barangay',map_style='open-street-map',zoom=9,height=600)); st.caption('Point map, not barangay boundaries.')
    else: st.warning('No valid geographic records for this indicator. Obtain official barangay centroids from MPDO; coordinates are not fabricated.')
    st.dataframe(f[['barangay','latitude','longitude',col]],hide_index=True)
elif page=='Insights & decision support':
    st.subheader('Evidence-based screening'); st.caption('User-selected planning thresholds, not official risk standards or clinical conclusions.')
    access=st.slider('Safe water access screening threshold (%)',0,100,90); incidence=st.number_input('Disease rate screening threshold (per 1,000)',min_value=0.0,value=5.0)
    def action(r):
        if pd.isna(r[x]) or pd.isna(r[y]): return 'Collect and validate missing WASH / disease records'
        if r[x]<access and r[y]>=incidence: return 'Review jointly: water testing and disease investigation'
        if r[x]<access: return 'Review water access and infrastructure'
        if r[y]>=incidence: return 'Review disease surveillance and possible exposures'
        return 'Continue monitoring'
    a=f[['barangay',x,y]].copy(); a['suggested_action']=f.apply(action,axis=1); st.dataframe(a,hide_index=True); download(a,'decision_support'); st.caption('LGU review is required before any intervention or allocation decision.')
elif page=='Reporting':
    st.subheader('Export analytical records'); download(f,'wash_report'); st.dataframe(f[['barangay','population',x,y,'pass_pct']],hide_index=True)
    summary=pd.DataFrame({'indicator':['Year','Barangays','Population','Safe water coverage','Disease cases','Correlation complete pairs'],'value':[year,len(f),metric_total('population'),pooled('households_safe_water','total_households'),metric_total(disease),len(f[[x,y]].dropna())]}); download(summary,'summary_report'); st.dataframe(summary)
else:
    st.subheader('Provenance & data acquisition'); st.markdown('**Population:** [PSA 2024 POPCEN / PSGC](https://psa.gov.ph/classification/psgc/barangays/1600307000)\n\n**Municipal water source records:** [PSA Caraga, Table 1.19](https://rssocaraga.psa.gov.ph/system/files/publication/RSSO-Pub-WPR2026938.pdf#page=130) (supplied preliminary extract).\n\n**Pending:** CBMS household water access; RHU/MHO annual aggregate disease counts; sanitary inspector test results; MPDO official coordinates.'); download(base,'barangay_upload_template'); st.dataframe(water,hide_index=True)
    st.warning('Do not publish confidential health records on public GitHub or Streamlit. Use only approved aggregated data and follow disclosure controls.')
