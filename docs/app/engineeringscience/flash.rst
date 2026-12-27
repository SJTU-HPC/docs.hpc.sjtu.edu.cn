.. _flash:

FLASH
======

简介
----
FLASH是一款开源的适用于等离子物理和天体物理的磁流体动力学（MHD）模拟软件，它是由罗切斯特大学物理与天文学系Flash计算科学中心开发。其包含流体动力学（Unsplit PPM, WENO, PCM, GP; Split PPM; 2T+Radiation）、磁流体动力学（Unsplit Staggered Mesh; Split 8 wave）、扩展磁动力学（Magnetic Resistivity, Hall, Biermann Battery）、状态方程（理想气体, Degenerate电离等离子体）、辐射输运（Multigroup Flux-limited Diffusion）等物理求解器

Flash软件依赖项
-----------------

- 支持Fortran 90的编译器
- MPICH
- HDF5串行版本
- PnetCDF
- Chombo
- HYPRE
- ...


pi2.0上自定义编译FLASH
----------------------

- 软件下载。FLASH软件下载需要在官网（https://flash.rochester.edu/site/flashcode）填写申请，获批后才能下载。

- 申请计算节点并加载模块。（本示例使用的依赖项包括：平台已编译的mpich和hdf5、需自编译的PnetCDF）

.. code:: bash

    srun -p cpu -N 1 -n 1 -c 4 --pty /bin/bash
    module load mpich/3.4.2-gcc-9.2.0 hdf5/1.10.6-gcc-9.2.0

- 编译并安装PnetCDF。Flash输出文件使用并行的NetCDF格式，因此需额外编译

.. code:: bash

    git clone https://github.com/Parallel-NetCDF/PnetCDF.git && cd PnetCDF && \
        autoreconf -i && \
        ./configure --prefix="$HOME/pnetcdf" && \
        make -j "$SLURM_CPUS_PER_TASK" && make install

- 安装成功后，返回放有 FLASH 压缩包的上级目录。将下例中的 ``X.Y`` 换成实际版本号，按下载的文件名和解压目录调整命令。这里以二维 Sedov 爆炸问题为例。

.. code:: bash

    cd .. && tar -xvf FLASHX.Y.tar && cd FLASHX.Y && ./setup Sedov -auto

- 修改编译文件。配置完成后源目录下将生成object文件夹，其中包含配置Flash求解2D Sedov爆炸问题所需的流体动力学求解器、状态方程、网格单元等模块。但其中的编译文件Makefile.h为默认值，需将其中的MPI_PATH、HDF5_PATH和NCMPI_PATH变量进行修改（为便于展示，本示例只使用mpich、hdf5和pnetcdf三个依赖项）。

.. code:: bash

    cd object && vi Makefile.h

- 将 ``NCMPI_PATH`` 设置为 ``echo "$HOME/pnetcdf"`` 显示的绝对路径，按加载的模块设置 ``MPI_PATH`` 和 ``HDF5_PATH``。保存后在 ``object`` 目录下编译，将生成的 ``flash4`` 复制到新建的运行目录。

.. code:: bash

    make -j "$SLURM_CPUS_PER_TASK" && mkdir ~/flash-run && cp ./flash4 ~/flash-run/

- 确认复制成功后用 ``exit`` 退出交互式作业。回到登录节点，进入运行目录，按 `官方示例 <https://flash.rochester.edu/site/flashcode/user_support/flash4_ug_4p62/node13.html>`__ 编写 ``flash.par``。

.. code:: bash

    cd ~/flash-run

.. code:: bash

    # runtime parameters
    basenm  = "sedov_"
    lrefine_max = 5
    refine_var_1 = "dens"
    refine_var_2 = "pres"
    restart = .false.
    checkpointFileIntervalTime = 0.01
    nend = 10000
    tmax = 0.05
    gamma = 1.4
    xl_boundary_type = "outflow"
    xr_boundary_type = "outflow"
    yl_boundary_type = "outflow"
    yr_boundary_type = "outflow"
    plot_var_1 = "dens"
    plot_var_2 = "temp"
    plot_var_3 = "pres"
    sim_profFileName = "/dev/null"

- 在同一目录下编写 ``flash.slurm``。

.. code:: bash

    #!/bin/bash
    #SBATCH --job-name=test
    #SBATCH --partition=cpu
    #SBATCH -N 1
    #SBATCH --ntasks-per-node=40
    #SBATCH --time=1-00:00:00
    #SBATCH --output=%j.out
    #SBATCH --error=%j.err

    module purge
    module load mpich/3.4.2-gcc-9.2.0 hdf5/1.10.6-gcc-9.2.0

    ulimit -s unlimited
    ulimit -l unlimited

    export LD_LIBRARY_PATH="$HOME/pnetcdf/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    mpirun -np "$SLURM_NTASKS" ./flash4 -par_file flash.par

- 使用 ``sbatch`` 提交作业：

.. code:: bash

   sbatch flash.slurm

- 作业运行后在当前目录下生成输出文件，例如：

.. code:: bash

    ./
    ├── amr_runtime_parameters.dump
    ├── flash4
    ├── flash.par
    ├── flash.slurm
    ├── LargestSummary.out
    ├── sedov.dat
    ├── sedov_forced_hdf5_plt_cnt_0000
    ├── sedov_hdf5_chk_0000
    ├── sedov_hdf5_chk_0001
    ├── sedov_hdf5_chk_0002
    ├── sedov_hdf5_chk_0003
    ├── sedov_hdf5_chk_0004
    ├── sedov_hdf5_chk_0005
    ├── sedov_hdf5_plt_cnt_0000
    └── sedov.log
