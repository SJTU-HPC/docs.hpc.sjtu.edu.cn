.. _spooles:

SPOOLES
=======

SPOOLES的全称是SParse Object Oriented Linear Equations Solver，中文名大概就是面向对象的稀疏线性等式解析器。顾名思义，就是可以用来解稀疏矩阵为参数的线性方程组的数学函数库。所谓面向对象是指的应用了面向对象的封装思想，但实际上SPOOLES是用非面向对象的C语言来写的。

最新版是2.2，支持单线程，多线程和MPI三种计算模式。

安装教程
------------------------

首先，下载并解压软件包
~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   srun -p 64c512g -N 1 -n 1 -c 2 --pty /bin/bash
   mkdir ~/spooles && cd ~/spooles &&
       wget https://www.netlib.org/linalg/spooles/spooles.2.2.tgz &&
       tar xf spooles.2.2.tgz

然后，导入MPI环境
~~~~~~~~~~~~~~~~~

.. code:: bash

   module load openmpi/4.1.1-gcc-8.3.1


接下来，修改 ``Make.inc`` 文件即可  
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

确认加载的 Open MPI 提供 ``mpicc``，由编译器包装程序传入 MPI 的头文件和库路径。先检查实际命令和参数：

.. code:: bash

   command -v mpicc
   mpicc --showme:compile
   mpicc --showme:link

在解压目录的 ``Make.inc`` 中修改下列变量。请替换原文件中生效的赋值，确保没有其他同名设置覆盖它们。原文件中的 Solaris 编译器和 MPI 路径不适用于这里加载的 Open MPI。

.. code:: make

   CC = mpicc
   MPI_INSTALL_DIR =
   MPI_INCLUDE_DIR =
   MPI_LIB_PATH =
   MPI_LIBS = -lpthread

最后，执行编译命令
~~~~~~~~~~~~~~~~~~

.. code:: bash

   make lib && make

成功的标志
~~~~~~~~~~

生成 ``spooles.a`` 等库文件，既代表编译成功

参考资料
--------

- 官方网站 https://netlib.org/linalg/spooles/spooles.2.2.html
