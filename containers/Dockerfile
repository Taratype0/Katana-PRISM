FROM python:3.12-slim

ARG APP_VERSION=1.1.1
ARG VCS_REF=unknown

LABEL org.opencontainers.image.title="Katana-PRISM" \
      org.opencontainers.image.authors="Dhruba Tara Maharjan <dhruba.tara.maharjan@ki.se>" \
      org.opencontainers.image.source="https://github.com/Taratype0/Katana-PRISM" \
      org.opencontainers.image.version="${APP_VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.description="Standalone & nf-core downstream runtime for SpliceManifold, SpliceLink, SpliceTrace, scSpliceLink, scSpliceTrace, and Katana Studio"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
        procps \
        samtools \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/katana-prism
COPY packages/ /opt/katana-prism/packages/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        "numba>=0.59" \
        "umap-learn>=0.5.5" \
        /opt/katana-prism/packages/splicemanifold \
        /opt/katana-prism/packages/splicelink \
        /opt/katana-prism/packages/splicetrace \
        /opt/katana-prism/packages/scsplicelink \
        /opt/katana-prism/packages/scsplicetrace \
        /opt/katana-prism/packages/katana_studio

WORKDIR /workspace
