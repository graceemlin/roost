# Roost Environmental Go trainer image for rented GPU machines.
#
#   docker build -t roost-train .
#   docker run --gpus all -it -v $PWD/runs:/roost/runs \
#     -v $PWD/checkpoints:/roost/checkpoints roost-train
#
# The base must be a *devel* CUDA image (nvcc is needed to build the C++
# engine against CUDA LibTorch). Override with --build-arg BASE_IMAGE=...
ARG BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    ROOST_NO_TMUX=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      build-essential cmake git libgtest-dev tmux curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /roost
COPY . /roost

# GPUs are usually invisible during `docker build`, so the engine is built
# (and cached in the container) by rent_setup.sh at container start.
ENTRYPOINT ["scripts/rent_setup.sh"]
CMD []
