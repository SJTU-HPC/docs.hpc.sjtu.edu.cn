.. _croco:

Croco 
================

简介
-------
CROCO 是一个基于 ROMS_AGRIF 构建的海洋建模系统，由 IRD、INRIA、CNRS、IFREMER 和 SHOM（法国致力于环境科学和应用数学的机构）维护。 CROCO 的一个重要目标是解决非常精细的尺度（特别是在沿海地区）及其与更大尺度的相互作用。它包括非静水力求解器、海浪-大气耦合、不断演变的沉积物动力学和海洋生物地球化学、用于平流和混合的新高阶数值方案以及专用 I/O 服务器 (XIOS) 等新功能。源代码附带了一个用于预处理和后处理的工具箱 CROCO_TOOLS。 

自行安装croco步骤，以在Pi2.0 KOS系统中安装为例
------------------------------------------------

以下示例使用 CROCO 和 CROCO_TOOLS v1.3。请在空目录中下载并解压。若历史归档地址有变，请从 `CROCO 官方下载页 <https://www.croco-ocean.org/download-and-documentation/>`__ 查找相应版本。

.. code:: console
    
    $ wget https://data-croco.ifremer.fr/ARCHIVES_toberem/croco-v1.3.tar.gz
    $ wget https://data-croco.ifremer.fr/ARCHIVES_toberem/croco_tools-v1.3.tar.gz
    $ tar zxvf croco-v1.3.tar.gz
    $ mv croco-v1.3 croco
    $ tar zxvf croco_tools-v1.3.tar.gz
    $ mv croco_tools-v1.3 croco_tools


新建编译文件夹Run

.. code:: console

    $ cd croco
    $ ./create_config.bash

本例运行 Basin 测试。进入默认生成的 ``Run`` 目录，编辑 ``cppdefs.h``。

.. code:: console

    $ cd Run
    $ vim cppdefs.h

- 在文件开头的测试算例列表中，将 ``#undef BASIN`` 改为 ``#define BASIN``，并将 ``#define REGIONAL`` 改为 ``#undef REGIONAL``。宏名区分大小写。
- 在 ``#elif defined BASIN`` 分支中，将 ``# undef MPI`` 改为 ``# define MPI``。文件中还有其他算例的 MPI 开关，请勿全部替换。

Basin 的水平网格为 60 × 50。本例保留 ``param.h`` 中的默认设置 ``NP_XI=1``、``NP_ETA=4``，启动 4 个 MPI 进程。更改分区时需重新编译，并确保每个子域都有足够的网格点，MPI 进程总数等于 ``NNODES = NP_XI × NP_ETA``。

编辑 ``jobcomp``，将其中的编译器设置 ``FC=gfortran`` 和 ``MPIF90="mpif90"`` 分别改为 ``FC=ifort`` 和 ``MPIF90=mpiifort``。脚本通过 ``nf-config`` 获取 NetCDF Fortran 编译和链接选项。

申请计算节点并加载编译环境，确认可找到编译器和 ``nf-config``。

.. code:: console

    $ srun -p cpu -n 1 --pty /bin/bash
    $ module load oneapi/2021.4.0
    $ module load netcdf-fortran/4.5.2-intel-2021.4.0
    $ command -v ifort mpiifort nf-config

开始编译

.. code:: console

    $ ./jobcomp > jobcomp.log

编译完成后，检查 ``Run`` 目录下是否生成了可执行文件 ``croco``。用 ``exit`` 退出交互式计算节点。

提交任务脚本，以Pi2.0集群为例
--------------------------------

在 ``Run`` 目录下保存以下脚本为 ``croco.slurm``。使用 Basin 对应的输入文件；目录中默认的 ``croco.in`` 用于 Benguela 算例。

.. code:: bash

    #!/bin/bash

    #SBATCH --job-name=test       
    #SBATCH --partition=cpu       
    #SBATCH -N 1
    #SBATCH -n 4
    #SBATCH --output=%j.out
    #SBATCH --error=%j.err

    ulimit -s unlimited
    ulimit -l unlimited
    ulimit -n 4096

    module load oneapi/2021.4.0
    module load netcdf-fortran/4.5.2-intel-2021.4.0

    mpirun -np "$SLURM_NTASKS" ./croco TEST_CASES/croco.in.Basin

在同一目录下提交作业。

.. code:: console

    $ sbatch croco.slurm

参考资料
-----------

-  `croco <https://www.croco-ocean.org>`__
-  `croco documentation <https://croco-ocean.gitlabpages.inria.fr/croco_doc/index.html>`__