FROM ubuntu:24.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends build-essential git cmake

WORKDIR /llama.cpp
COPY . .

RUN cmake -B build -DLLAMA_BUILD_SERVER=ON
RUN cmake --build build --config Release --parallel -t llama-server

FROM ubuntu:24.04 AS runtime

RUN apt-get update && \
    apt-get install --yes --no-install-recommends libgomp1 && \
    apt-get clean

COPY --from=build /llama.cpp/build/bin/llama-server /llama-server
COPY --from=build /llama.cpp/build/bin/*.so* /usr/lib/
RUN ldconfig

EXPOSE 8080

ENTRYPOINT [ "/llama-server" ]
