.. _OpenRadioss:

OpenRadioss
====================

简介
----

OpenRadioss 是用于碰撞、冲击等问题的有限元求解器。以下为旧版本的编译记录。

.. warning::

   原网站已转至 `Siemens 的 Radioss 说明页 <https://www.siemens.com/en-us/products/simcenter/mechanical-simulation/radioss/rd/>`__。原 GitHub 仓库及本页 KOS 示例使用的 ``latest-20231220`` 压缩包链接当前返回 404。请在申请计算资源前确认已取得来源可信、版本匹配的源码。没有对应源码时，请勿直接照抄以下步骤。编译器、MPI 和 NetCDF 的模块与路径也要按当前集群环境核对。

OpenRadioss安装以及说明
-----------------------------

在思源一号上自行安装OpenRadioss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. 首先在思源一号上自己的家目录下新建一个目录作为安装目录,并进入该目录：

.. code::
        
    mkdir ~/OpenRadioss && cd ~/OpenRadioss


2. 申请计算资源并加载所需模块：

.. code::
        
    srun -p 64c512g -N 1 -n 1 -c 10 --pty /bin/bash
    module load netcdf-fortran/4.5.3-gcc-8.3.1-hdf5-openmpi
    module load openmpi/4.1.1-gcc-9.3.0
    module load gcc/9.3.0


3. 确认目录中已放入对应版本的压缩包。以下以 ``OpenRadioss-latest-20221205.tar.gz`` 为例。


4. 解压上传的压缩文件并进入该目录：

.. code::

  tar -xzvf OpenRadioss-latest-20221205.tar.gz && cd OpenRadioss-latest-20221205


5. 进入starter目录并开始第一步编译：

.. code::

  cd starter
  ./build_script.sh -arch=linux64_gf


6. 退出starter目录，进入engine目录，开始第二步编译：

.. code::

  cd ../engine
  ./build_script.sh -arch=linux64_gf -mpi=ompi  -mpi-root=/dssg/opt/icelake/linux-centos8-icelake/gcc-9.3.0/openmpi-4.1.1-usre7vgur4rv6jllqd4yuf5gg57kothm -mpi-include=/dssg/opt/icelake/linux-centos8-icelake/gcc-9.3.0/openmpi-4.1.1-usre7vgur4rv6jllqd4yuf5gg57kothm/include -mpi-libdir=/dssg/opt/icelake/linux-centos8-icelake/gcc-9.3.0/openmpi-4.1.1-usre7vgur4rv6jllqd4yuf5gg57kothm/lib








在pi2.0上自行安装OpenRadioss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. 此步骤和上文完全相同；
2. 申请计算资源并加载所需模块：

.. code::
        
  srun -p cpu -N 1 -n 1 -c 40  --exclusive --pty /bin/bash
  module load netcdf-fortran/4.5.2-gcc-8.3.0-openmpi
  module load openmpi/4.0.5-gcc-9.2.0
  module load gcc/9.2.0


3. 此步骤和上文完全相同；
4. 此步骤和上文完全相同；
5. 此步骤和上文完全相同；

6. 退出starter目录，进入engine目录，开始第二步编译：

.. code::

  cd ../engine
  ./build_script.sh -arch=linux64_gf -mpi=ompi  -mpi-root=/lustre/opt/cascadelake/linux-centos7-cascadelake/gcc-9.2.0/openmpi-4.0.5-vpswzpisyoc6gl6e5isbal66yykxdc6k -mpi-include=/lustre/opt/cascadelake/linux-centos7-cascadelake/gcc-9.2.0/openmpi-4.0.5-vpswzpisyoc6gl6e5isbal66yykxdc6k/include -mpi-libdir=/lustre/opt/cascadelake/linux-centos7-cascadelake/gcc-9.2.0/openmpi-4.0.5-vpswzpisyoc6gl6e5isbal66yykxdc6k/lib

在pi2.0 kos系统上自行安装OpenRadioss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. 使用已取得的 ``latest-20231220.tar.gz``。在空目录下解压，确认目录名与以下示例一致后申请计算节点。

.. code::
        
  tar zxvf latest-20231220.tar.gz && cd OpenRadioss-latest-20231220/ && \
      srun -p cpu -N 1 -n 1 -c 8 --pty /bin/bash #申请计算节点

2. 加载编译所需模块：

.. code::
        
  module load openmpi/4.1.5-gcc-8.5.0
  module load netcdf-fortran/4.5.2-gcc-8.5.0-openmpi
  module load cmake/3.26.3-gcc-8.5.0
  module load python/3.10.10-gcc-8.5.0

3. 第一步编译
  
.. code::

  cd starter
  ./build_script.sh -arch=linux64_gf

4. 第二步编译

.. code::

  cd ../engine
  ./build_script.sh -arch=linux64_gf -mpi=ompi  -mpi-root=/lustre/opt/cascadelake/linux-rhel8-skylake_avx512/gcc-8.5.0/openmpi-4.1.5-sjnibarr4bwsceb3ncopdeyfigesuzfk/ -mpi-include=/lustre/opt/cascadelake/linux-rhel8-skylake_avx512/gcc-8.5.0/openmpi-4.1.5-sjnibarr4bwsceb3ncopdeyfigesuzfk/include -mpi-libdir=/lustre/opt/cascadelake/linux-rhel8-skylake_avx512/gcc-8.5.0/openmpi-4.1.5-sjnibarr4bwsceb3ncopdeyfigesuzfk/lib
