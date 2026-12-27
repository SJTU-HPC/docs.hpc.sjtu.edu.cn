.. _Neper-FEPX:

Neper-FEPX
==========

简介
----

Neper是一款用于多晶体生成和网格划分的免费/开源软件包。
它可用于生成具有各种形态特性的多晶体，从非常简单的形态到涉及晶粒细分的复杂、多相或多尺度微结构。
生成的网格可以划分成适合有限元模拟的高质量网格。

FEPX是一款用于多晶塑性的有限元软件包，与Neper配合使用。
它可以通过一个可扩展的并行框架，对具有复杂微观结构的大型多晶聚集体的整体和局部力学行为进行建模。

可用版本
--------

+--------+---------+----------+---------------------------------------------+
| 版本   | 平台    | 构建方式 | 模块名                                      |
+========+=========+==========+=============================================+
| 4.6.1  | |cpu|   | 源码     | Neper/4.6.1-gcc-11.2.0 思源一号             |
+--------+---------+----------+---------------------------------------------+
| 1.3.0  | |cpu|   | 源码     | FEPX/1.3.0-gcc-11.2.0 思源一号              |
+--------+---------+----------+---------------------------------------------+

集群上的Neper和FEPX
-----------------------

- `思源一号上的Neper和FEPX`_


.. _思源一号上的Neper和FEPX:

思源一号上的Neper和FEPX
-----------------------
   
自定义编译Neper和FEPX
~~~~~~~~~~~~~~~~~~~~~

以下各步在计算节点上执行。两个编译示例使用 CMake 3.13 或以上版本。请在自己的工作目录下分别准备源码和构建目录。

自安装依赖库
>>>>>>>>>>>>

.. code:: bash

   module load gcc
   spack install nlopt
   spack install povray
   spack install gsl
   spack install gmsh

思源一号上已部署所依赖的库及版本
>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

.. code:: bash

   nlopt/2.7.0-gcc-11.2.0-openblas
   gmsh/4.8.4-gcc-11.2.0-hdf5-openblas
   gsl/2.7.1-gcc-11.2.0
   imagemagick/7.0.8-7-gcc-11.2.0
   povray/3.7.0.8-gcc-11.2.0
   openmpi/4.1.5-gcc-11.2.0
   gcc/11.2.0


编译Neper和FEPX前导入所需的环境变量

.. code:: bash

   module load nlopt/2.7.0-gcc-11.2.0-openblas
   module load gmsh/4.8.4-gcc-11.2.0-hdf5-openblas
   module load gsl/2.7.1-gcc-11.2.0
   module load imagemagick/7.0.8-7-gcc-11.2.0
   module load povray/3.7.0.8-gcc-11.2.0
   module load openmpi/4.1.5-gcc-11.2.0
   module load gcc/11.2.0

自定义编译Neper
>>>>>>>>>>>>>>>

.. code:: bash

   git clone --branch v4.6.1 https://github.com/neperfepx/neper.git neper-4.6.1 && \
       cmake -S neper-4.6.1/src -B neper-build \
       -DCMAKE_INSTALL_PREFIX="$HOME/neper/build" \
       -DCMAKE_INSTALL_PREFIX_COMPLETION="$HOME/completions" && \
       cmake --build neper-build --target install

自定义编译FEPX
>>>>>>>>>>>>>>

将 `FEPX v1.3.0 源码包 <https://codeload.github.com/neperfepx/FEPX/zip/refs/tags/v1.3.0>`__ 保存为 ``FEPX-1.3.0.zip``。解压得到的目录为大写的 ``FEPX-1.3.0``。请区分源码目录和安装目录。

.. code:: bash

   unzip FEPX-1.3.0.zip && \
       cmake -S FEPX-1.3.0/src -B fepx-build -DCMAKE_INSTALL_PREFIX="$HOME/fepx-v1.3.0" && \
       cmake --build fepx-build --target install

若使用自行安装的版本，加载编译时的依赖，并将 ``$HOME/neper/build/bin`` 和 ``$HOME/fepx-v1.3.0/bin`` 加到 ``PATH`` 前面。不要把安装目录设为平台的共享软件目录。

思源一号上使用预编译的Neper和FEPX
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   module load nlopt/2.7.0-gcc-11.2.0-openblas
   module load gmsh/4.8.4-gcc-11.2.0-hdf5-openblas
   module load gsl/2.7.1-gcc-11.2.0
   module load imagemagick/7.0.8-7-gcc-11.2.0
   module load povray/3.7.0.8-gcc-11.2.0
   module load openmpi/4.1.5-gcc-11.2.0
   module load gcc/11.2.0
   export PATH=/dssg/opt/icelake/linux-centos8-icelake/gcc-11.2.0/neper-v4.6.1/build/bin:$PATH
   export PATH=/dssg/opt/icelake/linux-centos8-icelake/gcc-11.2.0/fepx-v1.3.0/bin:$PATH

将上述命令保存为 ``mysource.sh``。可将以下脚本头及后面五个步骤的命令按顺序写入同一个 ``fepx.slurm``，在含 ``mysource.sh`` 的目录执行 ``sbatch fepx.slurm``。请使用新的工作目录。网格划分为 4 份，对应 4 个 MPI 进程。

.. code:: bash

   #!/bin/bash
   #SBATCH -p 64c512g
   #SBATCH -N 1
   #SBATCH -n 4
   #SBATCH -c 1
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   set -e
   source ./mysource.sh
   export OMP_NUM_THREADS=1


Step1-Create microstructure
>>>>>>>>>>>>>>>>>>>>>>>>>>>>

.. code:: bash
   
   mkdir fepx_example && cd fepx_example || exit 1
   neper -T -n 50 -reg 1 -morpho gg -o simulation
   neper -V simulation.tess -datacellcol id -print Image_Polycrystal

运行完成后生成 simulation.tess 和 Image_Polycrystal.png ，如图1所示。
|image1|

Step2-Create mesh
>>>>>>>>>>>>>>>>>>>>>>>>>>>>

.. code:: bash
   
   neper -M simulation.tess -order 2 -part 4
   neper -V simulation.tess,simulation.msh -dataelsetcol id -print Image_Mesh

运行完成后生成 simulation.msh 和 Image_Mesh.png 图2所示。
|image2|

Step-3 Apply material properties, BC and simulate;将 “simulation.config” 文件复制到当前文件夹
>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>


.. code:: bash

   cp /dssg/opt/icelake/linux-centos8-icelake/gcc-11.2.0/fepx-v1.3.0/data/simulation.config .
   mpirun -np 4 fepx

使用自编译版本时，请根据算例指定配置文件路径。上游 v1.3.0 的 `单轴加载示例 <https://github.com/neperfepx/FEPX/blob/v1.3.0/examples/1_uniaxial/simulation.config>`__ 位于源码包内的 ``examples/1_uniaxial/simulation.config``。本例后处理需要第 2 步的坐标和应力输出。

Step-4 Postprocess raw results
>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

.. code:: bash

   cd ..
   neper -S fepx_example

在当前目录生成 ``fepx_example.sim`` 目录。

step-5 Visualize the results
>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

.. code:: bash

   neper -V fepx_example.sim \
   -simstep 2 \
   -datanodecoo coo \
   -dataelt1drad 0.004 \
   -dataelt3dedgerad 0.0015 \
   -datanodecoofact 10 \
   -dataelt3dcol stress33 \
   -dataeltscaletitle "Stress 33 (MPa)" \
   -dataeltscale 0:850 \
   -showelt1d all \
   -cameraangle 13.5 \
   -imagesize 800:800 \
   -print 1_s33_deform

运行后生成文件1_s33_deform.png和1_s33_deform-scale3d.png，如图3所示
|image3|

参考资料
--------

-  `Neper 官网 <https://neper.info>`__
-  `FEPX 官网 <https://fepx.info>`__

.. |image1| image:: ../../img/Neper-FEPX1.png
.. |image2| image:: ../../img/Neper-FEPX2.png
.. |image3| image:: ../../img/Neper-FEPX3.png
