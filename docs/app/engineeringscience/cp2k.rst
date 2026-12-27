.. _cp2k:

CP2k
====

CP2K是一个量子化学和固态物理软件包，可以对固态，液态，分子，周期性，材料，
晶体和生物系统进行原子模拟。CP2K为不同的建模方法提供了通用框架。支持的理论
水平包括DFTB，LDA，GGA，MP2，RPA，半经验方法（AM1，PM3，PM6，RM1，
MNDO等）和经典力场（AMBER，CHARMM等）。CP2K可以使用NEB或二聚体方法
进行分子动力学，元动力学，蒙特卡洛，埃伦菲斯特动力学，振动分析，核心能谱，
能量最小化和过渡态优化的模拟。

更多信息请访问：https://www.cp2k.org/

语言：Fortran 2008

开源协议：GPL

一句话描述：是一个量子化学和固态物理软件包，可以对固态，液态，分子，周期
性，材料，晶体和生物系统进行原子模拟。

可用的版本
----------

+-----------+---------+----------+---------------------------------------------------------+
| 版本      | 平台    | 构建方式 | 模块名                                       | 集群     |
+===========+=========+==========+=========================================================+
| 8.2       | |cpu|   | spack    | cp2k/8.2-gcc-11.2.0-openblas-openmpi         | 思源一号 |
+-----------+---------+----------+---------------------------------------------------------+
| 8.2       | |gpu|   | spack    | cp2k/8.2-gcc-11.2.0-cuda-openblas-openmpi    | 思源一号 |
+-----------+---------+----------+---------------------------------------------------------+
| 2024.1    | |cpu|   | spack    | cp2k/2024.1-intel-2021.4.0                   | 思源一号 |
+-----------+---------+----------+---------------------------------------------------------+
| 2024.1    | |cpu|   | spack    | cp2k/2024.1-intel-2021.4.0                   | Pi2.0    |
+-----------+---------+----------+---------------------------------------------------------+
| 8.2       | |arm|   | spack    | cp2k/8.2-gcc-10.3.1                          | Kunpeng  |
+-----------+---------+----------+---------------------------------------------------------+

运行示例前，先将对应版本的 ``H2O-256.inp`` 保存到作业提交目录（`8.2 <https://raw.githubusercontent.com/cp2k/cp2k/v8.2.0/benchmarks/QS/H2O-256.inp>`__、`2023.2 <https://raw.githubusercontent.com/cp2k/cp2k/v2023.2/benchmarks/QS/H2O-256.inp>`__、`2024.1 <https://raw.githubusercontent.com/cp2k/cp2k/v2024.1/benchmarks/QS/H2O-256.inp>`__）。``cp2k.psmp`` 支持 MPI 和 OpenMP，以下 CPU 算例每个 MPI 进程使用 1 个线程。

三个版本的算例均需要 ``GTH_BASIS_SETS`` 和 ``POTENTIAL``。若提示找不到这些文件，请检查模块提供的数据目录。也可以将 ``CP2K_DATA_DIR`` 设为实际存放这两个文件的目录，或将匹配版本的文件放在作业目录。

思源一号上的CP2K
--------------------

思源一号上已经预装 CP2K(GPU+CPU 版本)。若不指定版本，将加载默认的 module（标记为 D）。

思源一号上CPU版本cp2k-8.2示例脚本cp2k-8.2-cpu.slurm
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

这里申请了一个节点示例脚本如下：

.. code:: bash

    #!/bin/bash

    #SBATCH --job-name=cp2k_cpu
    #SBATCH --partition=64c512g
    #SBATCH -N 1
    #SBATCH --ntasks-per-node=64
    #SBATCH --output=%j.out
    #SBATCH --error=%j.err
    
    module purge
    module load cp2k/8.2-gcc-11.2.0-openblas-openmpi
    module load openmpi/4.1.1-gcc-11.2.0

    ulimit -s unlimited
    ulimit -l unlimited

    INPUT_FILE=H2O-256.inp
    mpirun -np $SLURM_NTASKS -x OMP_NUM_THREADS=1 cp2k.psmp ${INPUT_FILE}

思源一号上CPU版本cp2k-2024.1示例脚本cp2k-2024.1-cpu.slurm
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

这里申请了一个节点示例脚本如下：

.. code:: bash

    #!/bin/bash

    #SBATCH --job-name=cp2k_cpu
    #SBATCH --partition=64c512g
    #SBATCH -N 1
    #SBATCH --ntasks-per-node=64
    #SBATCH --output=%j.out
    #SBATCH --error=%j.err
    
    module purge
    module load oneapi/2021.4.0
    module load cp2k/2024.1-intel-2021.4.0

    ulimit -s unlimited
    ulimit -l unlimited

    export OMP_NUM_THREADS=1
    INPUT_FILE=H2O-256.inp
    mpirun -np $SLURM_NTASKS cp2k.psmp ${INPUT_FILE}


思源一号上GPU版本cp2k-8.2示例脚本cp2k-8.2-gpu.slurm
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code:: bash

    #!/bin/bash

    #SBATCH --job-name=cp2k_gpu
    #SBATCH --partition=a100
    #SBATCH -N 1
    #SBATCH --ntasks-per-node=1
    #SBATCH --cpus-per-task=16
    #SBATCH --gres=gpu:1          # use 1 GPU
    #SBATCH --output=%j.out
    #SBATCH --error=%j.err
    
    module purge
    module load cp2k/8.2-gcc-11.2.0-cuda-openblas-openmpi
    module load cuda/11.5.0
    module load openmpi/4.1.1-gcc-11.2.0

    ulimit -s unlimited
    ulimit -l unlimited

    INPUT_FILE=H2O-256.inp
    mpirun -np $SLURM_NTASKS --mca opal_common_ucx_opal_mem_hooks 1 -x OMP_NUM_THREADS=1 cp2k.psmp ${INPUT_FILE}

根据所选版本和节点类型，只提交对应的一个脚本。例如使用 CPU 版 2024.1：

.. code:: bash

    sbatch cp2k-2024.1-cpu.slurm


π 集群上的CP2K
-----------------

π 集群系统中已经预装 CP2K (2024.1,2023.2 版本)。若不指定版本，将加载默认的 module（标记为 D）。

π 集群上CPU版本cp2k示例脚本cp2k-2024.1-cpu.slurm
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

在 cpu 队列上申请 1 个节点，使用 40 核。

.. code:: bash

   #!/bin/bash

   #SBATCH --job-name=cp2k_cpu_test
   #SBATCH --partition=cpu
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=40
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module purge
   module load oneapi
   module load cp2k/2024.1-intel-oneapi-2021.4.0

   ulimit -s unlimited
   ulimit -l unlimited

   export OMP_NUM_THREADS=1
   INPUT_FILE=H2O-256.inp
   mpirun -np $SLURM_NTASKS cp2k.psmp ${INPUT_FILE}

π 集群上CPU版本cp2k示例脚本cp2k-2023.2-cpu.slurm
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

在 cpu 队列上，总共使用 80 核
cpu 队列每个节点配有 40核，所以这里使用了 2 个节点：

.. code:: bash

   #!/bin/bash

   #SBATCH --job-name=cp2k_cpu_test
   #SBATCH --partition=cpu
   #SBATCH -N 2
   #SBATCH --ntasks-per-node=40
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module purge
   module load oneapi
   module load cp2k/2023.2-intel-oneapi-2021.4.0

   ulimit -s unlimited
   ulimit -l unlimited

   export OMP_NUM_THREADS=1
   INPUT_FILE=H2O-256.inp
   mpirun -np $SLURM_NTASKS cp2k.psmp ${INPUT_FILE}

例如，提交 2023.2 版本的脚本。若使用 2024.1，请将文件名换为 ``cp2k-2024.1-cpu.slurm``。

.. code:: bash

   sbatch cp2k-2023.2-cpu.slurm

ARM集群上的cp2k
-------------------

请通过 :doc:`ARM 集群登录入口 </login/sshlogin>` 登录，使用 ``module avail cp2k`` 查看可用版本。

ARM集群上Slurm脚本 cp2k.slurm
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

示例脚本如下：

.. code:: bash

   #!/bin/bash

   #SBATCH --job-name=test
   #SBATCH --partition=arm128c256g
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=128
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module load cp2k/8.2-gcc-9.3.0-openblas-openmpi
   module load openmpi/4.0.3-gcc-9.3.0

   ulimit -s unlimited
   ulimit -l unlimited

   export OMP_NUM_THREADS=1
   INPUT_FILE=H2O-256.inp
   mpirun -np $SLURM_NTASKS cp2k.psmp ${INPUT_FILE} 

在 ARM 集群上提交作业：

.. code:: bash

   sbatch cp2k.slurm


参考资料
--------

-  `CP2K 官网 <https://manual.cp2k.org/#gsc.tab=0>`__
