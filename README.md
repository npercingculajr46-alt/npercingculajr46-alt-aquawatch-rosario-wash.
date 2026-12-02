# AquaWatch Rosario
Capstone 1 WASH decision support prototype.

## Deploy
Create repository `aquawatch-rosario-wash`, upload all files from this archive directly into the root, commit to `main`. In Streamlit Community Cloud select the repository, branch `main`, main file `app.py`. Python 3.12 is recommended. Local: `pip install -r requirements.txt` then `streamlit run app.py`. The CSVs are embedded in app.py as a fallback-independent baseline; upload authorized updated aggregate data via the sidebar.

## Data limitations
The baseline is the supplied preliminary PSA extract, not independently reverified in this rebuild. Missing WASH, disease and coordinates are intentionally blank. No synthetic health data is included. See Data sources in the dashboard. Correlations use 499 unrestricted permutations; Moran’s I uses 999 permutations with inverse-distance weights; standardized spatial K-means uses 20 initializations and silhouette evaluation. These are exploratory, not causal or clinical conclusions. Only publish approved aggregate records.
