FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless tini \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
ENV PYSPARK_PYTHON=python3 \
    PYSPARK_SUBMIT_ARGS="--master local[4] --driver-memory 4g --conf spark.sql.shuffle.partitions=8 pyspark-shell" \
    HOME=/home/student
RUN useradd -m -u 1000 student
USER student
WORKDIR /workspace
ENTRYPOINT ["/usr/bin/tini", "-g", "--"]
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/workspace"]
