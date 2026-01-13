FROM python:3.11-slim

WORKDIR /app
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY tests ./tests
COPY data ./data
COPY pyproject.toml .

EXPOSE 8501

CMD ["bash", "-lc", "python -m src.data_ops.generate_sample_data && python -m src.pipelines.run_all && streamlit run src/app/streamlit_app.py --server.port=8501 --server.address=0.0.0.0"]
