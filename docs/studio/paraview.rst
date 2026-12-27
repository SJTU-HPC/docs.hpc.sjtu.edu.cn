.. _studio-paraview:

Paraview
====================
ParaView是对二维和三维数据进行分析和可视化的程序，它既是一个应用程序框架，也可以直接使用（Turn-Key）。
ParaView支持并行，可以运行于单处理器的工作站，也可以运行于分布式存储器的大型计算机。 ParaView用C++编写，基于VTK（Visualization ToolKit）开发，图形用户界面用Qt开发，开源、跨平台。
ParaView用户可以迅速的建立起可视化环境利用定量或者是定性的手段去分析数据。利用它的批量处理能力可以在三维或者是在报表中交互进行“数据挖掘”。


Paraview的基本使用
--------------------------

1. 首先根据 `OpenFOAM 使用说明文档 <https://docs.hpc.sjtu.edu.cn/app/engineeringscience/openfoam.html>`__ 的步骤运行cavity算例，运行成功后在对应cavity目录下会得到如下目录：

.. code:: bash

 0
 0.1
 0.2
 0.3
 0.4
 0.5
 constant
 system

2. 在cavity目录下新建mycase.foam文件(内容为空)：

.. code:: bash
 
  touch mycase.foam
  
3. 用pi集群帐号登录  `HPC Studio <https://studio.hpc.sjtu.edu.cn/>`__ 平台。然后在Interactive Apps面板中点击如下图所示ParaView选项申请Paraview GUI 界面(要排一会儿队，请耐心等待)：


|image1|

4. 申请成功后会看到如下界面：

|image2|

5. 点击左上角 File->Open，打开刚才在 cavity 目录中新建的 mycase.foam 文件。然后点击左下部 Properties->Apply 按钮，如下图所示：

|image3|

6. 结果如图所示(运行cavity算例得到的压强场分布)：

|image4|

Paraview的插件配置
--------------------------
本插件配置教程以PVGeo为例。

以下操作均在home目录完成，如需安装至其他目录，请自行修改相应路径。

Paraview的本地安装
~~~~~~~~~~~~~~~~~~~~~~~~~
.. code:: bash

   $ mkdir ~/paraview-download && cd ~/paraview-download

以下为 ParaView 5.6.1 配合 PVGeo 2.0.0 的历史示例。创建上方下载目录成功后，在该空目录中下载 Linux 版本，保存为 ``ParaView-5.6.1-MPI-Linux-64bit.tar.gz`` 。若原下载地址不可用，请查阅 `ParaView 官方下载页 <https://www.paraview.org/download/>`_ 。

.. code:: bash

   $ wget -O ParaView-5.6.1-MPI-Linux-64bit.tar.gz "https://www.paraview.org/paraview-downloads/download.php?submit=Download&version=v5.6&type=binary&os=Linux&downloadFile=ParaView-5.6.1-MPI-Linux-64bit.tar.gz"

解压：

.. code:: bash

   $ tar -x -f ParaView-5.6.1-MPI-Linux-64bit.tar.gz

改变文件目录名称：

.. code:: bash

   $ test ! -e ~/paraview5.6 && mv ParaView-5.6.1-MPI-Linux-64bit ~/paraview5.6


在虚拟环境下安装PVGeo
~~~~~~~~~~~~~~~~~~~~~~

本示例使用 Python 2.7 和 PVGeo 2.0.0。

.. code:: bash

   $ module load miniconda3
   $ conda create -n pvgeoenv python=2.7
   $ source activate pvgeoenv
   (pvgeoenv)$ python -m pip install imageio==2.0.0 PVGeo==2.0.0

修改环境变量：
~~~~~~~~~~~~~~~~~
执行命令：

.. code:: bash

   (pvgeoenv)$ python -m PVGeo install

会得到输出

.. code:: bash

   PYTHONPATH=/lustre/home/YOUR_ACCT/YOUR_USERNAME/.conda/envs/pvgeoenv/lib/python2.7/site-packages
   PV_PLUGIN_PATH=/lustre/home/YOUR_ACCT/YOUR_USERNAME/.conda/envs/pvgeoenv/lib/python2.7/site-packages/PVPlugins/

记下输出中的两个实际路径，运行 ``conda deactivate`` 退出虚拟环境。


启动paraview
~~~~~~~~~~~~~~~~~~~~

请在 HPC Studio 中申请远程桌面，在桌面终端中运行以下命令。将 ``PYTHONPATH`` 的示例值替换为上一步输出的实际路径，并确认 ``PV_PLUGIN_PATH`` 指向该路径下的 ``PVPlugins`` 目录。以下设置仅在括号内生效，避免影响其他 Python 环境。

.. code:: bash

   (
       export PATH="$HOME/paraview5.6/bin:$PATH"
       export LD_LIBRARY_PATH="$HOME/paraview5.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
       export PYTHONPATH="$HOME/.conda/envs/pvgeoenv/lib/python2.7/site-packages"
       export PV_PLUGIN_PATH="$PYTHONPATH/PVPlugins"
       MESA_GL_VERSION_OVERRIDE=3.3 paraview
   )

添加PVGeo插件
~~~~~~~~~~~~~~~~~
打开tools-manage plugins界面

.. image:: ../img/paraview_plugin_manager.png
   :alt: tools-manage plugins界面

点击右下角Load New…按钮 

.. image:: ../img/paraview_load_new.png
   :alt: Load New…按钮

加载PVGeo_All.py文件： 

.. image:: ../img/paraview_pvgeo.png
   :alt: 加载PVGeo_All.py文件

等待几分钟，即可成功加载该插件:

.. image:: ../img/paraview_pvgeo_loaded.png
   :alt: 成功加载该插件

此时可在Filters中看到PVGeo的filter:

.. image:: ../img/paraview_pvgeo_filters.png
   :alt: PVGeo的filter

参考资料
-----------------------
- PVGeo官方配置教程 \ https://pvgeo.org/overview/getting-started.html\ 。


.. |image1| image:: ../img/paraview1.png
.. |image2| image:: ../img/paraview2.png
.. |image3| image:: ../img/paraview3.png
.. |image4| image:: ../img/paraview4.png
