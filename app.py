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


from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import haversine_distances

def density(d,metric,eps,min_samples):
    a=d.dropna(subset=[metric,'latitude','longitude']).copy()
    if len(a)<min_samples: return None
    # Geographic clustering of above-threshold observations; distances in km.
    coords=np.radians(a[['latitude','longitude']].to_numpy())
    labels=DBSCAN(eps=eps/6371.0088,min_samples=min_samples,metric='haversine').fit_predict(coords)
    a['density_cluster']=[str(v+1) if v>=0 else 'Noise' for v in labels]
    keep=labels>=0; unique=np.unique(labels[keep]); score=None
    if 2<=len(unique)<keep.sum(): score=float(silhouette_score(haversine_distances(coords[keep]),labels[keep],metric='precomputed'))
    return a,score

BASE='psgc,barangay,year,urban_rural,population,total_households,households_safe_water,households_improved_water,acute_watery_diarrhea_cases,acute_bloody_diarrhea_cases,cholera_cases,typhoid_cases,water_samples_tested,water_samples_passing,latitude,longitude,population_source,wash_health_status\n1600307001,Bayugan 3,2024,Urban,14754,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307002,Cabantao,2024,Rural,1971,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307003,Cabawan,2024,Rural,1733,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307004,Marfil,2024,Rural,1875,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307005,Novele,2024,Rural,2649,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307006,Poblacion,2024,Urban,5519,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307007,Santa Cruz,2024,Urban,10359,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307008,Tagbayagan,2024,Rural,2610,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307009,Wasi-an,2024,Rural,4729,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307010,Libuac,2024,Rural,3296,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n1600307011,Maligaya,2024,Rural,1712,,,,,,,,,,,,https://psa.gov.ph/classification/psgc/barangays/1600307000,Not yet obtained\n'
DEMO='psgc,barangay,year,urban_rural,population,total_households,households_safe_water,households_improved_water,acute_watery_diarrhea_cases,acute_bloody_diarrhea_cases,cholera_cases,typhoid_cases,water_samples_tested,water_samples_passing,latitude,longitude,population_source,wash_health_status\n1600307001,Bayugan 3,2024,Urban,14754,3270,1607,1813,190,8,2,6,26,13,8.351411,125.948278,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n1600307002,Cabantao,2024,Rural,1971,472,336,352,23,3,1,1,24,17,8.369819,126.034037,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n1600307003,Cabawan,2024,Rural,1733,433,368,418,12,1,0,1,33,28,8.346792,125.984488,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n1600307004,Marfil,2024,Rural,1875,439,264,280,24,4,1,1,41,25,8.33725,126.01415,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n1600307005,Novele,2024,Rural,2649,563,364,394,25,2,0,4,16,10,8.399085,126.040313,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n1600307006,Poblacion,2024,Urban,5519,1282,883,1050,58,4,0,6,22,15,8.38019,125.952854,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n1600307007,Santa Cruz,2024,Urban,10359,2298,1668,1804,102,21,2,6,41,30,8.340671,126.029514,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n1600307008,Tagbayagan,2024,Rural,2610,645,553,635,18,2,2,4,37,32,8.339615,126.017098,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n1600307009,Wasi-an,2024,Rural,4729,1096,987,1080,26,8,2,3,28,25,8.369304,126.043761,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n1600307010,Libuac,2024,Rural,3296,763,443,557,43,5,0,2,44,26,8.322598,126.019853,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n1600307011,Maligaya,2024,Rural,1712,382,251,290,20,3,0,2,41,27,8.317601,126.042327,https://psa.gov.ph/classification/psgc/barangays/1600307000,"SYNTHETIC DEMO ONLY - household, disease, water tests and coordinates are simulated; not official records"\n'
WATER='municipality,year,total_households,own_faucet_community_system,shared_faucet_community_system,own_piped_deep_well,source\nRosario,2020,11671,1740,1813,634,PSA Caraga Table 1.19 https://rssocaraga.psa.gov.ph/system/files/publication/RSSO-Pub-WPR2026938.pdf#page=130\n'
st.set_page_config(page_title='AquaWatch Rosario 2.0',page_icon='💧',layout='wide')
st.markdown("""<style>.block-container{padding-top:2rem;max-width:1500px}[data-testid="stMetric"]{border:1px solid #9fcbd0;border-radius:14px;padding:16px;border-top:4px solid #087e8b} h1,h2,h3{color:#168a98;letter-spacing:-.025em} [data-testid="stSidebar"]{border-right:1px solid #b2d8dc}</style>""",unsafe_allow_html=True)
st.sidebar.title('💧 AquaWatch Rosario 2.0')
st.sidebar.caption('WASH INTELLIGENCE • CAPSTONE 1')
page=st.sidebar.radio('Navigation',['Overview','Data exploration','Data mining','Spatial visualization','Insights & decision support','Reporting','Research & data sources'])
mode=st.sidebar.radio('Dataset mode',['Demonstration','Research baseline / authorized upload'])
base=pd.read_csv(StringIO(BASE),dtype={'psgc':str}); water=pd.read_csv(StringIO(WATER))
upload=st.sidebar.file_uploader('Authorized aggregate CSV',type='csv') if mode!='Demonstration' else None
try:
    raw=pd.read_csv(StringIO(DEMO),dtype={'psgc':str}) if mode=='Demonstration' else pd.read_csv(upload,dtype={'psgc':str}) if upload is not None else base
    if raw.empty: raise ValueError('Empty dataset')
    if not set(raw.psgc).issubset(set(base.psgc)): raise ValueError('Unknown PSGC; compare with supplied baseline and official reference.')
    if not raw.psgc.map(base.set_index('psgc').barangay).eq(raw.barangay).all(): raise ValueError('Barangay and code mismatch.')
    d=prepare(raw)
except Exception as e: st.error(str(e)); st.stop()
synthetic=mode=='Demonstration' or raw.astype(str).apply(lambda c:c.str.contains('synthetic|simulated|demo only',case=False,regex=True)).any().any()
status='SIMULATED DEMONSTRATION — NOT OFFICIAL FINDINGS' if synthetic else 'SUPPLIED BASELINE / UPLOADED DATA — VERIFY PROVENANCE'
st.title('AquaWatch Rosario 2.0'); st.caption('Spatial WASH Intelligence & Decision Support | Rosario, Agusan del Sur'); st.warning(status)
st.sidebar.caption('Only authorized aggregate records; never upload patient identifiers.')
year=st.sidebar.selectbox('Observation year',sorted(d.year.unique(),reverse=True)); names=sorted(d[d.year==year].barangay.unique()); chosen=st.sidebar.multiselect('Barangays',names,default=names,key=f'areas_{year}')
f=d[(d.year==year)&d.barangay.isin(chosen)].copy()
disease=st.sidebar.selectbox('Disease indicator',CASES,format_func=lambda s:s.replace('_cases','').replace('_',' ').title()); x='safe_water_pct'; y=disease+'_rate'
access=st.sidebar.slider('Water access screening threshold (%)',0,100,80); incidence=st.sidebar.number_input('Disease rate threshold / 1,000',min_value=0.,value=5.); quality=st.sidebar.slider('Test pass screening threshold (%)',0,100,90)
if f.empty: st.warning('Select barangays.'); st.stop()
def priority(r):
    if pd.isna(r[x]) or pd.isna(r[y]) or pd.isna(r.pass_pct): return 'Unknown'
    n=int(r[x]<access)+int(r[y]>=incidence)+int(r.pass_pct<quality)
    return ['Monitor','Review','High','High'][n]
f['priority']=f.apply(priority,axis=1)
def action(r):
    a=[]
    if pd.isna(r[x]) or pd.isna(r[y]) or pd.isna(r.pass_pct): a.append('Complete missing records')
    if r[x]<access: a.append('Assess water access and infrastructure')
    if r[y]>=incidence: a.append('Review disease surveillance and exposures')
    if r.pass_pct<quality: a.append('Review failed water tests and retesting needs')
    return '; '.join(a) or 'Continue monitoring'
f['recommendation']=f.apply(action,axis=1); f['analysis_status']=status

def total(c): return f'{f[c].sum():,.0f}' if f[c].notna().all() else 'N/A'
def pooled(a,b,m=100,suffix='%'):
    return f'{m*f[a].sum()/f[b].sum():.1f}{suffix}' if f[[a,b]].notna().all().all() and f[b].sum()>0 else 'N/A'
def chart(fig):
    fig.update_layout(margin=dict(l=10,r=10,t=55,b=10),colorway=['#087e8b','#2463a0','#e2a43c','#d45a54']); st.plotly_chart(fig,use_container_width=True)
def download(data,name):
    data=data.copy(); data['analysis_status']=status; st.download_button('Download '+name,data.to_csv(index=False).encode(),name+'.csv','text/csv',key=name)
labels={x:'Safe water access (%)',y:'Selected disease cases / 1,000', 'pass_pct':'Water test pass rate (%)','population':'Population','priority':'Screening priority'}
colors={'High':'#cb4141','Review':'#e2a43c','Monitor':'#087e8b','Unknown':'#9098a0'}
if page=='Overview':
    st.header(f'Community overview | {year}')
    for col,(name,val) in zip(st.columns(3),[('Barangays',len(f)),('Population',total('population')),('Safe water access',pooled('households_safe_water','total_households'))]): col.metric(name,val)
    for col,(name,val) in zip(st.columns(3),[('Selected disease incidence / 1,000',pooled(disease,'population',1000,'')),('Water test compliance',pooled('water_samples_passing','water_samples_tested')),('High screening priority',str((f.priority=='High').sum())+f' / {len(f)}')]): col.metric(name,val)
    a,b=st.columns(2)
    with a: chart(px.bar(f.sort_values('population'),x='population',y='barangay',orientation='h',title='Population by barangay'))
    with b: chart(px.bar(f,x='barangay',y=x,color='priority',color_discrete_map=colors,title='Safe water access and screening priority',labels=labels))
    chart(px.bar(f,x='barangay',y=y,color='priority',color_discrete_map=colors,title='Population-adjusted reported disease incidence',labels=labels))
    st.caption('Priority thresholds are user-selected planning screens, not validated health standards. Unknown records are not low risk.')
elif page=='Data exploration':
    st.header('Data quality & exploration'); st.dataframe(f,hide_index=True,use_container_width=True)
    missing=f[NUM].isna().sum().rename('missing').reset_index(); chart(px.bar(missing,x='missing',y='index',orientation='h',title='Missing records per field'))
    col=st.selectbox('Distribution variable',NUM); chart(px.histogram(f,x=col,title='Distribution')); st.dataframe(f[NUM].describe().T); download(f,'filtered_records')
elif page=='Data mining':
    st.header('Association and spatial mining'); method=st.selectbox('Correlation method',['Pearson','Spearman']); result=correlation(f,x,y,method)
    if result:
        n,r,p=result; a,b,c=st.columns(3); a.metric('Paired observations',n); b.metric('Coefficient',f'{r:.3f}'); c.metric('Permutation p',f'{p:.3f}'); chart(px.scatter(f,x=x,y=y,hover_name='barangay',labels=labels)); st.write(f'{"Negative" if r<0 else "Positive" if r>0 else "Zero"} association; magnitude {abs(r):.3f}. Correlation does not establish causation; spatial dependence limits inference.')
    else: st.info('At least five complete, varying pairs required.')
    st.subheader('Global Moran’s I'); mi=moran(f,y)
    if mi: st.metric('Moran’s I',f'{mi[1]:.3f}'); st.write(f'Permutation p = {mi[2]:.3f}; n = {mi[0]}. Expected I = {-1/(mi[0]-1):.3f}.'); st.caption('Inverse-distance, row-standardized weights; 999 permutations; exploratory only.')
    else: st.info('Requires five distinct locations with varying disease rates.')
    st.subheader('Spatial K-means'); k=st.slider('Number of clusters',2,4,3); res=clusters(f,x,y,k)
    if res:
        a,s=res; st.metric('Silhouette score',f'{s:.3f}'); chart(px.scatter(a,x=x,y=y,color='cluster',hover_name='barangay',labels=labels)); st.dataframe(a[['barangay',x,y,'cluster']],hide_index=True); st.caption('Standardized water access, disease rate and coordinates; cluster numbers are not priority levels.'); download(a,'kmeans_results')
    else: st.info('Insufficient complete records for selected k.')
    st.subheader('DBSCAN geographic concentrations'); eps=st.slider('Neighborhood radius (km)',0.5,20.,5.,0.5); ms=st.slider('Minimum locations',2,5,2); a=f[f[y]>=incidence]; result=density(a,y,eps,ms)
    if result:
        a,s=result; st.metric('Density clusters',a.loc[a.density_cluster!='Noise','density_cluster'].nunique()); st.write('Silhouette (non-noise locations): '+(f'{s:.3f}' if s is not None else 'Not defined')); chart(px.scatter(a,x='longitude',y='latitude',color='density_cluster',hover_name='barangay')); st.dataframe(a[['barangay',y,'density_cluster']],hide_index=True); download(a,'dbscan_results')
    else: st.info('Too few geocoded locations above the screening threshold.')
    st.caption('DBSCAN uses haversine distance on above-threshold barangay centroids. This is not a confirmed outbreak or statistically significant hotspot test.')
elif page=='Spatial visualization':
    st.header('Barangay spatial visualization'); col=st.selectbox('Map indicator',['priority',x,y,'pass_pct','population'],format_func=lambda v:labels[v]); a=f.dropna(subset=['latitude','longitude',col]);
    if len(a):
        fig=px.scatter_map(a,lat='latitude',lon='longitude',color=col,hover_name='barangay',hover_data={x:':.1f',y:':.1f','priority':True},color_discrete_map=colors,map_style='open-street-map',zoom=10,height=620,labels=labels); fig.update_traces(marker={'size':15}); chart(fig)
    else: st.info('No usable coordinates. Request official centroids from MPDO.')
    st.caption('Point markers only; hover for barangay names. Demo coordinates are fictional, not actual barangay boundaries or verified locations.'); st.dataframe(f[['barangay','latitude','longitude',col]].loc[:,lambda t:~t.columns.duplicated()],hide_index=True)
elif page=='Insights & decision support':
    st.header('Intervention planning'); st.caption('Screening rules: two or three flagged indicators = High; one = Review; none = Monitor; missing inputs = Unknown. LGU approval required.')
    st.dataframe(f[['barangay',x,y,'pass_pct','priority','recommendation']],hide_index=True,use_container_width=True); chart(px.bar(f.priority.value_counts().rename_axis('priority').reset_index(name='barangays'),x='priority',y='barangays',color='priority',color_discrete_map=colors)); download(f[['barangay',x,y,'pass_pct','priority','recommendation']],'intervention_screening')
elif page=='Reporting':
    st.header('Analytical reports'); download(f,'wash_report_v2'); summary=pd.DataFrame({'indicator':['Year','Barangays','Population','Safe water access','Disease incidence / 1000','Water test compliance','High priority'],'value':[year,len(f),total('population'),pooled('households_safe_water','total_households'),pooled(disease,'population',1000,''),pooled('water_samples_passing','water_samples_tested'),int((f.priority=='High').sum())]}); st.dataframe(summary); download(summary,'summary_v2')
    records=[]
    for method in ['Pearson','Spearman']:
        r=correlation(f,x,y,method)
        if r: records.append({'method':method,'n':r[0],'statistic':r[1],'permutation_p':r[2]})
    mi=moran(f,y)
    if mi: records.append({'method':'Moran I','n':mi[0],'statistic':mi[1],'permutation_p':mi[2]})
    if records: download(pd.DataFrame(records),'association_results')
else:
    st.header('Research profile & provenance'); st.markdown('**Title:** Potable Water Access and Waterborne Disease Correlation Analysis Using Spatial Data Mining with an Interactive WASH Dashboard in Rosario, Agusan del Sur  \n**Researcher:** Nelson Percingcula Jr. — BSIS 3-A  \n**Institution:** Agusan del Sur State University  \n**Instructor:** Dr. Jeannie R. Delos Arcos  \n**Domain 5:** Health and Community Welfare')
    st.markdown('**Population baseline:** supplied preliminary extract, [PSA PSGC](https://psa.gov.ph/classification/psgc/barangays/1600307000). Verify codes and counts before use. **Pending:** authorized CBMS water access, MHO/RHU disease counts, sanitary inspector test results, MPDO centroids.'); st.dataframe(water,hide_index=True); st.caption('Municipal water source extract (2020), separate from barangay analysis (2024); verify source table. Source type does not establish potability.'); download(base,'research_collection_template'); st.warning('Demo results are not evidence for policy. Do not upload confidential records on public Streamlit.')
