# Mind tool sandbox. One container per mind, started from this image.
# The container runs as root so `dnf install -y` and `pip install` work.
# PIP_BREAK_SYSTEM_PACKAGES and pip.conf turn off PEP 668 for that pip.
# ./start.sh builds this image when it is missing.
# ./start.sh --rebuild-sandbox refreshes fedora:latest (--pull). Existing
# mind containers keep their old base until they are recreated.
FROM fedora:latest

LABEL org.marmot.base="fedora:latest"

ENV LANG=C.UTF-8 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN dnf install -y --setopt=install_weak_deps=False \
        python3 \
        python3-pip \
        python3-devel \
        git \
        curl \
        wget \
        ca-certificates \
        gcc \
        gcc-c++ \
        make \
        tar \
        gzip \
        unzip \
        findutils \
        diffutils \
        patch \
        procps-ng \
        which \
        bash \
        coreutils \
    && dnf clean all \
    && if [ -x /usr/bin/pip3 ] && [ ! -e /usr/bin/pip ]; then ln -s pip3 /usr/bin/pip; fi \
    && printf '%s\n' '[global]' 'break-system-packages = true' > /etc/pip.conf

# Root's pip warns that it may break the system. This container is the system.
ENV PIP_ROOT_USER_ACTION=ignore

WORKDIR /workspace
# Create passes --init, so this sleep is a child of the runtime init.
# The init reaps exited tool processes. sleep only holds the container open.
CMD ["sleep", "infinity"]
