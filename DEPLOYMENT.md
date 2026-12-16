# Deployment

## 1. Push to GitHub

Make the **contents of this folder** the repository root (`app.py` and `requirements.txt` must sit at the top level).

```bash
cd financial_analytics_studio
git init -b main
git add .
git commit -m "Initial commit: Financial Analytics Studio"
git remote add origin https://github.com/<your-username>/financial-analytics-studio.git
git push -u origin main
```

Before pushing, check that nothing private is included: no credentials, no proprietary datasets, and that you are comfortable publishing the bundled Bloomberg-derived workbooks in `sample_data/` and the notebooks in `examples/`.

## 2. Streamlit Community Cloud

1. Sign in at <https://share.streamlit.io> with GitHub.
2. **Create app** → choose the repository, branch `main`, main file path `app.py`.
3. In **Advanced settings**, pick Python 3.12 (or 3.11/3.13).
4. Deploy. Dependencies are installed from `requirements.txt`.

## 3. Verify

- Overview loads and the sidebar lists all eight modules.
- Banking Analysis shows charts with the bundled IDFC sample.
- Data Manager → upload a small CSV → run Machine Learning.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Build is slow or runs out of resources | Delete `xgboost` and `catboost` from `requirements.txt`. The app detects missing boosters and still compares the four scikit-learn models. |
| `catboost` fails to build on a very new Python | Choose an older Python in Advanced settings, or remove the package as above. |
| App is "asleep" | Free-tier apps sleep after inactivity; open the URL to wake it. |
| Uploaded Bloomberg sheet won't parse in Banking Analysis | Untick **First row contains column names** in Data Manager so the sheet keeps its original layout. |
