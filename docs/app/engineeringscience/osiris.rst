Osiris
======

简介
----

Osiris是一个在完全相对论性下的，大规模并行计算胞内粒子（PIC）的程序。

软件安装
----------

以下采用 `OSIRIS 官方快速入门 <https://osiris-code.github.io/quickstart/>`__ 使用的公开源码。请在计算节点上编译，按目标集群准备 GNU 编译器、MPI 和所需的 I/O 库。

1.将需要的软件分支版本克隆至超算集群中
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   git clone https://github.com/osiris-code/osiris.git

2.修改配置
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash
  
   vim osiris/config/osiris_sys.linux.gnu
   
``config/osiris_sys.linux.gnu`` 是配置模板。请对照所加载的模块核对 ``F90``、``CC``、``FPP``、``MPI_FCOMPILEFLAGS``、``MPI_FLINKFLAGS`` 等设置。模板中有指定版本的 ``gcc-4.8`` 和特定系统的编译、链接选项，需要按实际工具链调整。使用 Open MPI 时请勿直接沿用 MPICH 的设置。如使用 HDF5，还要核实头文件目录和库名。

3.分维度进行编译
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash
  
   cd osiris
   chmod u+x configure
   ./configure -t production -s linux.gnu -d 2 && make  # 以二维为例

4.确认编译结果
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash
  
   ls -l bin/

请核对本次编译是否成功，并检查与维度匹配的可执行文件。默认二维构建可在 ``bin/`` 下查看 ``osiris-2D.e`` 链接及其指向的文件，实际名称以编译输出为准。
