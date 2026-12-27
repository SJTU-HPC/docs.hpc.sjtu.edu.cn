.. _app-benchtools-hpl:

HPL
===

简介
----

HPL（The High-Performance Linpack Benchmark）是测试高性能计算集群系统浮点性能的基准程序。HPL 通过求解 N 阶双精度稠密线性方程组来衡量集群的浮点计算性能。

浮点计算峰值是指计算机每秒可以完成的浮点计算次数，包括理论浮点峰值和实测浮点峰值。理论浮点峰值是该计算机理论上每秒可以完成的浮点计算次数，主要由CPU的主频决定。理论浮点峰值＝CPU主频×CPU核数×CPU每周期执行浮点运算的次数。本文将为您介绍如何利用HPL测试实测浮点峰值。

导入HPL环境
-----------

+--------+-------+----------+--------------------------------------------+
| 版本   | 平台  | 构建方式 | 模块名                                     |
+========+=======+==========+============================================+
| 2.3    | |cpu| | spack    | oneapi/2021.4.0  思源一号                  |
+--------+-------+----------+--------------------------------------------+
| 2.3    | |cpu| | spack    | oneapi/2021.4.0  π2.0                      |
+--------+-------+----------+--------------------------------------------+
| 2.3    | |cpu| | spack    | hpl/2.3-gcc-9.3.0-openblas-openmpi ARM集群 |
+--------+-------+----------+--------------------------------------------+

π2.0 和思源一号使用 Intel 版本。请在对应集群上准备独立的工作目录，ARM 用户直接参考 `ARM平台`_ 。

.. code:: bash

   mkdir ~/HPL && cd ~/HPL && \
       module load oneapi/2021.4.0 && \
       cp -r "$MKLROOT/benchmarks/mp_linpack" ./ && cd mp_linpack/

进入 ``mp_linpack`` 后，目录中的主要文件如下：

.. code:: bash

   $ tree .
   .
   ├── build.sh
   ├── COPYRIGHT
   ├── HPL.dat
   ├── HPL_main.c
   ├── libhpl_intel64.a
   ├── readme.txt
   ├── runme_intel64_dynamic
   ├── runme_intel64_prv
   └── xhpl_intel64_dynamic

测试平台
--------

下列命令适用于 `HPL 2.3 的标准 HPL.dat 格式 <https://www.netlib.org/benchmark/hpl/tuning.html>`_ 。
第 5、7、10 行分别指定问题规模、分块大小和进程网格的组数，第 6、8、11、12 行分别给出 ``Ns``、``NBs``、``Ps`` 和 ``Qs`` 的值。
请先用 ``sed -n '5,12p;17p' HPL.dat`` 核对布局。各示例使用 GNU sed 同时核对行号与行内标记。若布局或标记不同，请按本节说明手动编辑工作副本。运行后可用 ``diff -u HPL.dat.bak HPL.dat`` 检查改动，确认各项计数和值符合预期且第 17 行 ``NBMINs`` 未变，再提交作业。再次运行会覆盖上一次备份。

双精度矩阵本身约占 ``8 × N²`` 字节，另需为工作区等预留内存。若按可用总内存（字节）的 80% 估算矩阵规模，可取 ``N ≈ sqrt(0.8 × 可用总内存 / 8)``。

下文采用原测试规模。首次运行建议先调小 ``N``，并检查其他参数的组数。例如，将下文 ARM 示例应用于 Netlib 2.3 原始样本后，仍会因 ``PFACTs``、``NBMINs`` 和 ``RFACTs`` 的取值组合运行 18 次测试。若只试跑一次，可在另一份副本中把这三项对应的计数（第 14、16、20 行）也设为 1，保留各参数行的原值。

- `π2.0`_

- `思源一号平台`_

- `ARM平台`_
  
.. _π2.0:

π2.0
----

使用 2 个双路节点，每个 CPU 插槽启动 1 个 MPI 进程，共 4 个进程。本例的进程网格为 ``2 × 2``，使 ``P × Q`` 等于 MPI 进程总数。
将 ``N`` 设为 176640（矩阵约占 232.5 GiB），问题规模和进程网格各设为一组，保留原有的分块设置和 ``NBMINs``。

.. code:: bash

   sed -b -E -i.bak '
     5s/[0-9]+([[:blank:]]+# of problems? sizes\>)/1\1/
     6s/^[0-9[:blank:]]+Ns\>/176640 Ns/
     10s/[0-9]+([[:blank:]]+# of process grids\>)/1\1/
     11s/^[0-9[:blank:]]+Ps\>/2 Ps/
     12s/^[0-9[:blank:]]+Qs\>/2 Qs/
   ' HPL.dat

在 ``runme_intel64_dynamic`` 中将 ``MPI_PROC_NUM`` 设为 4，确认 ``MPI_PER_NODE`` 为 2。

Intel 2021.4.0 的启动脚本通过 ``tee`` 保存输出，默认即使 ``mpirun`` 失败也可能打印 ``Done``。两个 Intel 示例均用 ``bash -e -o pipefail`` 调用脚本，以便将启动失败传给作业系统。脚本会将环境变量追加到 ``xhpl_intel64_dynamic_outputs.txt``。请使用独立工作目录，分享日志前检查并移除敏感信息。

.. code:: bash

   sed -i '/^export MPI_PROC_NUM=2$/s/2$/4/' runme_intel64_dynamic
   grep -E '^export MPI_(PROC_NUM|PER_NODE)=' runme_intel64_dynamic

将以下脚本保存为 ``run.slurm``：

.. code:: bash

   #!/bin/bash

   #SBATCH --job-name=hpl2node
   #SBATCH --partition=cpu
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   #SBATCH -n 4
   #SBATCH --ntasks-per-node=2
   #SBATCH --cpus-per-task=20
   #SBATCH --exclusive
   
   ulimit -s unlimited
   ulimit -l unlimited
   
   module load oneapi/2021.4.0 || exit 1
   umask 077
   bash -e -o pipefail ./runme_intel64_dynamic

使用 ``-n`` 指定MPI进程总数， ``--ntasks-per-node`` 指定每节点启动的MPI进程数， ``--cpus-per-task`` 指定每个MPI进程使用的CPU核心数

使用如下命令提交脚本：

.. code:: bash

   sbatch run.slurm

下列历史结果使用 ``NB = 256``，实际分块大小以 ``HPL.dat`` 中启用的 ``NBs`` 为准：

.. code:: text

   T/V                  N    NB   P   Q      Time        Gflops
   WC00C2R100000   176640   256   2   2    973.53   3.77426e+03

.. _思源一号平台:

思源一号
--------

使用 2 个节点，每节点 2 个 MPI 进程，进程网格同样为 ``2 × 2``，问题规模为 209510（矩阵约占 327.0 GiB）。

.. code:: bash

   sed -b -E -i.bak '
     5s/[0-9]+([[:blank:]]+# of problems? sizes\>)/1\1/
     6s/^[0-9[:blank:]]+Ns\>/209510 Ns/
     10s/[0-9]+([[:blank:]]+# of process grids\>)/1\1/
     11s/^[0-9[:blank:]]+Ps\>/2 Ps/
     12s/^[0-9[:blank:]]+Qs\>/2 Qs/
   ' HPL.dat
   sed -i '/^export MPI_PROC_NUM=2$/s/2$/4/' runme_intel64_dynamic
   grep -E '^export MPI_(PROC_NUM|PER_NODE)=' runme_intel64_dynamic

确认 ``MPI_PROC_NUM=4``、``MPI_PER_NODE=2`` 后，将以下脚本保存为 ``run.slurm``，使用 ``sbatch run.slurm`` 提交。

.. code:: bash

   #!/bin/bash

   #SBATCH --job-name=hpl2node
   #SBATCH --partition=64c512g
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   #SBATCH -n 4
   #SBATCH --ntasks-per-node=2
   #SBATCH --cpus-per-task=32
   #SBATCH --exclusive
   
   ulimit -s unlimited
   ulimit -l unlimited
   
   module load oneapi/2021.4.0 || exit 1
   umask 077
   bash -e -o pipefail ./runme_intel64_dynamic

.. _ARM平台:

ARM集群
-------

在 :doc:`ARM 节点 </job/arm>` 上加载模块，将 ``xhpl`` 同目录中的配置文件复制到工作目录。

.. code:: bash

   mkdir arm_hpl && cd arm_hpl && \
       module load openmpi/4.0.3-gcc-9.2.0 && \
       module load hpl/2.3-gcc-9.3.0-openblas-openmpi && \
       xhpl_path=$(command -v xhpl) && cp "$(dirname "$xhpl_path")/HPL.dat" ./

本例使用 1 个节点、128 个 MPI 进程，进程网格为 ``8 × 16``。问题规模为 147840（矩阵约占 162.8 GiB），分块大小为 384。
三项均只取一组值。第 7 行的 ``# of NBs`` 是分块大小的个数，应为 1。实际的分块大小写在第 8 行。

.. code:: bash

   sed -b -E -i.bak '
     5s/[0-9]+([[:blank:]]+# of problems? sizes\>)/1\1/
     6s/^[0-9[:blank:]]+Ns\>/147840 Ns/
     7s/[0-9]+([[:blank:]]+# of NBs\>)/1\1/
     8s/^[0-9[:blank:]]+NBs\>/384 NBs/
     10s/[0-9]+([[:blank:]]+# of process grids\>)/1\1/
     11s/^[0-9[:blank:]]+Ps\>/8 Ps/
     12s/^[0-9[:blank:]]+Qs\>/16 Qs/
   ' HPL.dat

将以下脚本保存为 ``hpl.slurm``，使用 ``sbatch hpl.slurm`` 提交。``-N`` 指定节点数，``--ntasks-per-node`` 指定每个节点的任务数。

.. code:: bash

   #!/bin/bash

   #SBATCH --job-name=arm_hpl       
   #SBATCH --partition=arm128c256g       
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=128
   #SBATCH --exclusive
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
    
   module load openmpi/4.0.3-gcc-9.2.0 || exit 1
   module load hpl/2.3-gcc-9.3.0-openblas-openmpi || exit 1
   export OMP_NUM_THREADS=1
   export OPENBLAS_NUM_THREADS=1
   ulimit -s unlimited
   ulimit -l unlimited
   mpirun -np "$SLURM_NTASKS" xhpl

运行结果如下所示：

.. code:: text

   T/V                  N    NB   P   Q      Time        Gflops
   WR00L2L2        147840   384   8  16   2489.13    8.6545e+02

核对测试结果
------------

请检查本次输出的 ``N``、``NB``、``P``、``Q`` 和测试次数。启用残差检查时，核对末尾通过、失败和跳过的次数。预期的测试应全部通过，失败和跳过均为 0。仅看到 ``Gflops``、``Done`` 或作业退出码 0，不能证明结果通过了残差检查。

运行结果时间比较
----------------

以下历史测试未列出各次的问题规模，不能仅根据耗时计算相同问题规模下的加速比。

π2.0集群
~~~~~~~~

+-----------------------------------------+
|             oneapi/2021.4.0             |
+===========+=========+=========+=========+
| 核数      | 40      | 80      | 160     |
+-----------+---------+---------+---------+
| Time(s)   | 705.40  | 973.53  | 1439.61 |
+-----------+---------+---------+---------+
| Gflops    | 1847.25 | 3774.26 | 7117.28 |
+-----------+---------+---------+---------+

思源一号集群
~~~~~~~~~~~~

+-----------------------------------------+
|            oneapi/2021.4.0              |
+===========+=========+=========+=========+
| 核数      | 64      | 128     | 256     |
+-----------+---------+---------+---------+
| Time(s)   | 1548.69 | 2247.28 | 3111.47 |
+-----------+---------+---------+---------+
| Gflops    | 3958.81 | 7728.58 | 15798.2 |
+-----------+---------+---------+---------+

参考资料
--------

- `Running the Intel Distribution for LINPACK Benchmark <https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2023-2/run-the-intel-distribution-for-linpack-benchmark.html>`_
- HOW DO I TUNE MY HPL.DAT FILE? https://www.advancedclustering.com/act_kb/tune-hpl-dat-file/
