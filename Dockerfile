# 声呐弱目标轨迹提取系统 —— 命令行版镜像
#
# 适用范围：只打包批量处理链路（python -m sonar.cli）与出图、出表。
# 不包含：图形界面（sonar/ui）与人工复核窗口 —— 它们依赖桌面环境，
#         容器里没有显示器，本来也打不开。需要复核请在 Windows 桌面端做。
#
# 构建：docker build -t sonar-cli .
# 运行：docker run --rm -v /你的数据目录:/data sonar-cli
#
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    LANG=C.UTF-8 \
    TZ=Asia/Shanghai

# fonts-wqy-zenhei：Linux 侧的中文字体。镜像里没有 SimHei，
#                   不装它图上所有中文会变成方框（代码里已按平台回退字体）。
# libgomp1：scipy 依赖的 OpenMP 运行库，slim 镜像默认没有。
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        fontconfig \
        fonts-wqy-zenhei \
        libgomp1 \
        tzdata \
 && fc-cache -f \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 依赖先单独拷一层，改代码时不必重装依赖
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY sonar ./sonar

# 非 root 运行；/data 是被挂载的数据目录，/app 里要能生成 .sonar_cache
# 不同 Debian 基底带的建用户工具不同，这里两种都兜住
RUN if command -v useradd >/dev/null 2>&1; then \
        useradd --create-home --uid 1000 appuser; \
    else \
        adduser --disabled-password --uid 1000 --gecos "" appuser; \
    fi \
 && mkdir -p /data \
 && chown -R appuser:appuser /app /data

USER appuser

VOLUME ["/data"]

# 默认把 /data 整个目录当输入：程序会按 npz 键名自己配对强度图/真值/标签，
# 结果写在数据旁边的「输出_xxx」文件夹里，直接落回宿主机。
ENTRYPOINT ["python", "-m", "sonar.cli"]
CMD ["/data"]
