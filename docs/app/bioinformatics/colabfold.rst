ColabFold
=============

ColabFold 是 Sergey Ovchinnikov 等人开发的快速蛋白结构预测软件，使用 MMseqs2 替代 MSA，能够快速精准预测包含复合体在内的蛋白结构。开源代码：`https://github.com/sokrypton/ColabFold <https://github.com/sokrypton/ColabFold>`__

思源一号已部署 ColabFold 1.6.3，并配置好本地数据库、模型权重与模板库，通过 ``module load colabfold/1.6.3`` 即可直接使用，检索与预测过程均无需访问外网。

交大计算平台同时也部署了 AlphaFold 和 ParaFold，欢迎查看：:doc:`alphafold2`

模块加载
-----------------------------------------------

.. code-block:: bash

    module load colabfold/1.6.3

加载后可用的命令：

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - 命令
     - 说明
   * - ``colabfold_search_local in.fasta out_dir``
     - 单条/少量序列生成 MSA（ ``--prefilter-mode 1`` ，ungapped）
   * - ``colabfold_search_batch in.fasta out_dir``
     - 批量序列生成 MSA（ ``--prefilter-mode 0`` ，on-the-fly k-mer，吞吐更高）
   * - ``colabfold_search ...``
     - 原生 ColabFold 检索接口，参数自行给全
   * - ``colabfold_batch ...``
     - 结构预测（需 GPU 节点）
   * - ``mmseqs ...``
     - MMseqs2（ ``18-8cc5c`` 静态版）

相关环境变量： ``COLABFOLD_DB`` （本地库）、 ``COLABFOLD_PARAMS`` （权重）、 ``COLABFOLD_PDB_MMCIF`` （模板 mmCIF）、 ``COLABFOLD_MMSEQS`` （MMseqs2 可执行文件）。

数据目录： ``/dssg/share/data/colabfold/`` （数据库 817 GB、权重 5.3 GB、模板 mmCIF 135,901 条）。

使用方法
-----------------------------------------------

ColabFold 的完整流程分两步：**① CPU 生成 MSA → ② GPU 预测结构**，也可以只做其中一步。

生成 MSA（CPU 分区）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

单条或少量序列，使用 ``colabfold_search_local`` ，建议把整节点 64 核都用上：

.. code-block:: bash

    #!/bin/bash
    #SBATCH --job-name=cf_msa
    #SBATCH --partition=64c512g
    #SBATCH --ntasks=1
    #SBATCH --cpus-per-task=64
    #SBATCH --mem=128G
    #SBATCH --time=02:00:00
    #SBATCH --output=cf_msa_%j.log

    module load colabfold/1.6.3
    colabfold_search_local input.fasta msas --threads 64

批量序列（几十到上万条）改用批处理 wrapper，总吞吐更高：

.. code-block:: bash

    colabfold_search_batch input_many.fasta msas_batch --threads 64

产物：

* ``msas/<序列名>.a3m`` ：最终 MSA（含 uniref30、colabfold_envdb 与模板命中）
* ``msas/<序列名>_pdb100_230517.m8`` ：模板检索结果，供预测时 ``--pdb-hit-file`` 使用

.. note::

   ``--prefilter-mode 1`` （ungapped）单条无启动开销但吞吐低； ``--prefilter-mode 0`` （on-the-fly k-mer）单条有几分钟额外开销，批量时被分摊，总吞吐更高。这是 ColabFold 官方建议的分工。

预测结构（GPU 分区）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    #!/bin/bash
    #SBATCH --job-name=cf_pred
    #SBATCH --partition=a100
    #SBATCH --ntasks-per-node=1
    #SBATCH --cpus-per-task=16
    #SBATCH --gres=gpu:1
    #SBATCH --time=02:00:00
    #SBATCH --output=cf_pred_%j.log

    module load colabfold/1.6.3

    colabfold_batch \
      --templates \
      --pdb-hit-file $(ls msas/*_pdb100_230517.m8 | head -1) \
      --local-pdb-path $COLABFOLD_PDB_MMCIF \
      msas preds

复合物预测在 ``colabfold_batch`` 后加 ``--model-type alphafold2_multimer_v3`` 。

产物（每条序列）：

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - 文件
     - 说明
   * - ``*_unrelaxed_rank_001_*.pdb``
     - 最佳模型结构
   * - ``*_pae.png`` / ``*_plddt.png`` / ``*_coverage.png``
     - 质量图
   * - ``*_scores_rank_001_*.json``
     - pLDDT / pTM / PAE 数值
   * - ``*.done.txt``
     - 完成标记

交互式调试（短序列）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    srun -p a100 -N 1 -n 1 --cpus-per-task=16 --gres=gpu:1 --pty /bin/bash
    module load colabfold/1.6.3
    colabfold_batch --num-recycle 1 test.fasta out

资源建议
-----------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 14 12 10 14 24

   * - 任务
     - 分区
     - CPU
     - GPU
     - 内存
     - 参考时间
   * - MSA（单条 76 aa）
     - 64c512g
     - 64
     - —
     - 128 G
     - 约 54 分钟
   * - MSA（单条约 200 aa）
     - 64c512g
     - 64
     - —
     - 128–200 G
     - 1–2 小时
   * - 预测（76 aa，1 model）
     - debuga100（MIG 5G）
     - 8
     - 1
     - 64 G
     - 约 2 分钟
   * - 预测（300 aa，5 models）
     - a100
     - 16
     - 1
     - 128 G
     - 20–40 分钟
   * - 复合物（multimer_v3）
     - a100
     - 16
     - 1
     - 128–256 G
     - 30–90 分钟

要点：

* MSA 属于 I/O 与 CPU 混合负载，64 核比 16 核快约 15%，不要只申请 4~8 核
* 想进一步压缩 MSA 时间，可加 ``--use-env 0`` （只用 uniref30，不用环境库，MSA 略少，时间约减半）
* MIG 5 GB 显存只够小蛋白（建议 MSA 降采样到 512 条以内），常规预测请用 a100 整卡

性能基准（实测）
-----------------------------------------------

ubiquitin（76 aa），本地库全流程（uniref30 + colabfold_envdb + pdb100 模板）：

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - 配置
     - MSA 耗时
   * - 16 线程，ungapped（ ``--prefilter-mode 1`` ）
     - 63 分 25 秒
   * - 64 线程，ungapped（ ``--prefilter-mode 1`` ）
     - **54 分 16 秒**
   * - 64 线程，预计算索引（ ``--prefilter-mode 0`` ）
     - 78 分 32 秒（更慢，故未采用）

预测（512 条 MSA + 12 个模板，1 model / 1 recycle，MIG 5 GB）：1 分 51 秒， ``pLDDT=94.1`` ， ``pTM=0.799`` 。

注意事项
-----------------------------------------------

1. **平台不提供预计算索引，这是官方推荐做法。**
   ColabFold 官方文档指出：预计算索引只有在索引能全部驻留内存（官方建议 2 TB 内存的 MSA 服务器）时才划算；普通节点上会反复读盘反而更慢。平台实测也验证了这一点（见上一节），因此本地数据库为无索引状态，wrapper 内已设置 ``MMSEQS_IGNORE_INDEX=1`` 。

2. **公共 MSA 服务器不可用。** ``api.colabfold.com`` 在平台出口不可达， ``colabfold_batch`` 默认的在线取 MSA 会失败，请先用 ``colabfold_search_local`` 生成 MSA。

3. **``--amber`` 松弛不可用。** ``openmm`` 新版仅提供 ``manylinux_2_34`` 轮子，与集群 glibc 2.28 不兼容；除该选项外功能完整。

4. **不要在登录节点运行检索或预测。** 登录节点仅供提交作业与轻量查看。

5. 预测作业建议 ``--mem=128G`` 以上；使用多个 model 时显存与内存都要留余量。

常见问题
-----------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 现象
     - 处理
   * - ``command not found: colabfold_batch``
     - 忘记执行 ``module load colabfold/1.6.3``
   * - MSA 跑很久没有输出
     - 正常现象：uniref 检索后进入 ``expandaln`` 阶段无日志输出，可能持续 10–20 分钟
   * - ``api.colabfold.com`` 连接超时
     - 平台不可达，改用本地 MSA 生成流程
   * - GPU 报 CUDA 或显存不足
     - 确认在 GPU 分区作业内；小蛋白用 debuga100，大蛋白用 a100；可降低 ``--num-models``
   * - 想加快 MSA
     - 使用 64 核并加 ``--use-env 0`` ；批量场景改用 ``colabfold_search_batch``

参考资料
-----------------------------------------------

- AlphaFold GitHub: https://github.com/deepmind/alphafold
- ColabFold GitHub: https://github.com/sokrypton/ColabFold
- ColabFold 官方 Wiki（本地 MSA 与 ``--prefilter-mode`` 说明）: https://github.com/sokrypton/ColabFold/wiki
- ParaFold 网站：https://parafold.sjtu.edu.cn
