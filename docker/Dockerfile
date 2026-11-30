# PostgreSQL 16.15 with the STATS-CEB cardinality-injection patch (ported), pg_hint_plan and Bao's extension.
# Built optimized and without assertions so runtimes are comparable to a stock server.
FROM debian:bookworm-slim

ARG PG_VERSION=16.15
ARG PG_SHA256=c1575341fa7bd40f5274ea465b34390f4dc64cdd0770af327005caaeb9f6b7ed
ARG PG_HINT_PLAN_TAG=REL16_1_6_3
ARG BAO_COMMIT=1c15600a6d0a5bf09b08405702889eb1783579ca

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential bison flex libreadline-dev zlib1g-dev \
        ca-certificates wget git patch bzip2 \
    && rm -rf /var/lib/apt/lists/*

COPY patches/ /tmp/patches/

RUN cd /tmp \
    && wget -q https://ftp.postgresql.org/pub/source/v${PG_VERSION}/postgresql-${PG_VERSION}.tar.bz2 \
    && echo "${PG_SHA256}  postgresql-${PG_VERSION}.tar.bz2" | sha256sum -c - \
    && tar xjf postgresql-${PG_VERSION}.tar.bz2 \
    && cd postgresql-${PG_VERSION} \
    && for p in /tmp/patches/*.patch; do patch -p1 < "$p"; done \
    && ./configure --prefix=/usr/local/pgsql --without-icu CFLAGS="-O2" \
    && make -j"$(nproc)" \
    && make install \
    && cd contrib && make -j"$(nproc)" && make install \
    && cd /tmp \
    && git clone -q --depth 1 --branch ${PG_HINT_PLAN_TAG} https://github.com/ossc-db/pg_hint_plan.git \
    && cd pg_hint_plan \
    && make PG_CONFIG=/usr/local/pgsql/bin/pg_config \
    && make PG_CONFIG=/usr/local/pgsql/bin/pg_config install \
    && rm -rf /tmp/postgresql-* /tmp/pg_hint_plan /tmp/patches

# Bao (learnedsystems/BaoForPostgreSQL) predates PG13's planner API; bao/ ports it to 16.
COPY bao/ /tmp/bao-patches/
RUN cd /tmp \
    && git clone -q https://github.com/learnedsystems/BaoForPostgreSQL.git bao \
    && cd bao && git checkout -q ${BAO_COMMIT} \
    && patch -p0 < /tmp/bao-patches/0001-pg16-api.patch \
    && cd pg_extension \
    && make USE_PGXS=1 PG_CONFIG=/usr/local/pgsql/bin/pg_config \
    && make USE_PGXS=1 PG_CONFIG=/usr/local/pgsql/bin/pg_config install \
    && rm -rf /tmp/bao /tmp/bao-patches

ENV PATH=/usr/local/pgsql/bin:$PATH \
    PGDATA=/var/lib/postgresql/data

RUN groupadd -r postgres --gid=999 \
    && useradd -r -g postgres --uid=999 --home-dir=/var/lib/postgresql --shell=/bin/bash postgres \
    && mkdir -p "$PGDATA" /estimates \
    && chown -R postgres:postgres /var/lib/postgresql /estimates

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

USER postgres
EXPOSE 5432
ENTRYPOINT ["entrypoint.sh"]
CMD ["postgres"]
