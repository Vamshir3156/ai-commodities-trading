# AI in Commodities Trading (ML + NLP Signals + Streamlit Dashboard)

End-to-end pipeline: **data generation/ingest → clean/merge/validate → feature engineering → model training/evaluation → interactive dashboard**.

## What you get
- **Time-series forecasting**: Ridge baseline + optional LSTM (TensorFlow)
- **NLP sentiment signals**: lexicon sentiment on news/social (no external API needed)
- **Pipelines**: clean → merge → validate → train → evaluate
- **Dashboard**: Streamlit + Plotly (signals, KPIs, forecasts, metrics)
- **Containerized**: Dockerfile + docker-compose
- **Tests**: unit tests for key components

## Quickstart (local)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.data_ops.generate_sample_data
python -m src.pipelines.run_all
streamlit run src/app/streamlit_app.py
```

## Quickstart (Docker)
```bash
docker compose up --build
```

## Layout
```
ai-commodities-trading/
  data/
    raw/
    processed/
    models/
    reports/
  src/
    app/
    data_ops/
    features/
    models/
    pipelines/
    utils/
  tests/
```

## License
MIT
