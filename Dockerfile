FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        python3 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN cmake -S /app/llama.cpp -B /app/llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /app/llama.cpp/build --config Release -j"$(nproc)"

RUN cmake -S /app/stable-diffusion.cpp -B /app/stable-diffusion.cpp/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /app/stable-diffusion.cpp/build --config Release -j"$(nproc)"

RUN python3 -m py_compile /app/mening_modelim.py /app/site_server.py /app/ui_beta_entrypoint.py /app/kb_engine.py /app/kb_manager.py /app/kb_online_ingest.py /app/internet_fallback.py


FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        libstdc++6 \
        libgomp1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/mening_modelim.py /app/mening_modelim.py
COPY --from=builder /app/site_server.py /app/site_server.py
COPY --from=builder /app/ui_beta_entrypoint.py /app/ui_beta_entrypoint.py
COPY --from=builder /app/kb_engine.py /app/kb_engine.py
COPY --from=builder /app/kb_manager.py /app/kb_manager.py
COPY --from=builder /app/kb_online_ingest.py /app/kb_online_ingest.py
COPY --from=builder /app/internet_fallback.py /app/internet_fallback.py
COPY --from=builder /app/README_MENING_MODELIM.md /app/README_MENING_MODELIM.md
COPY --from=builder /app/my_model_config.json /app/my_model_config.json
COPY --from=builder /app/webapp /app/webapp
COPY --from=builder /app/llama.cpp/build /app/llama.cpp/build
COPY --from=builder /app/stable-diffusion.cpp/build /app/stable-diffusion.cpp/build

RUN mkdir -p /app/models/llm /app/models/image /app/outputs /app/kb /app/kb_data

ENV LLAMA_OFFLINE=1
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

EXPOSE 8088

ENTRYPOINT ["python3", "/app/mening_modelim.py"]
CMD ["doctor"]
