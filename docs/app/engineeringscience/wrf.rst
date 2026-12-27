.. _wrf:

WRF
====

简介
----

WRF(Weather Research and Forecasting Model)模式是有美国环境预报中心(NCEP),
美国国家大气研究中心（NCAR）以及多个大学、研究所和业务部门联合研发的一种统一的中尺度天气预报模式。
WRF模式适用范围很广，从中小尺度到全球尺度的数值预报和模拟都有广泛的应用。

WPS是预处理WRF运行数据的工具。

可用版本
--------

+--------+---------+----------+---------------------------------------------+
| 版本   | 平台    | 构建方式 | 模块名                                      |
+========+=========+==========+=============================================+
| 4.2.1  | |cpu|   | 源码     | wrf/4.2.1-oneapi-2021.4.0 思源一号          |
+--------+---------+----------+---------------------------------------------+
| 4.5.1  | |cpu|   | 源码     | wrf/4.5.1-oneapi-2021.4.0 思源一号          |
+--------+---------+----------+---------------------------------------------+
| 4.2    | |cpu|   | 源码     | wps/4.2-oneapi-2021.4.0   思源一号          |
+--------+---------+----------+---------------------------------------------+
| 4.5    | |cpu|   | 源码     | wps/4.5-oneapi-2021.4.0   思源一号          |
+--------+---------+----------+---------------------------------------------+
| 4.3.1  | |cpu|   | 源码     | wrf/4.3.1-intel-2021.4.0   Pi2.0            |
+--------+---------+----------+---------------------------------------------+
| 4.5.1  | |cpu|   | 源码     | wrf/4.5.1-intel-2021.4.0   Pi2.0            |
+--------+---------+----------+---------------------------------------------+
| 4.4    | |cpu|   | 源码     | wps/4.4-intel-2021.4.0     Pi2.0            |
+--------+---------+----------+---------------------------------------------+
| 4.5    | |cpu|   | 源码     | wps/4.5-intel-2021.4.0     Pi2.0            |
+--------+---------+----------+---------------------------------------------+
| 4.5.1  | |cpu|   | 源码     | wrf/4.5.1-gcc-10.3.0-openmpi ARM            |
+--------+---------+----------+---------------------------------------------+
| 4.5    | |cpu|   | 源码     | wps/4.5-gcc-10.3.1           ARM            |
+--------+---------+----------+---------------------------------------------+

算例位置 
---------

.. code:: bash

   思源一号 : /dssg/opt/icelake/linux-centos8-icelake/oneapi-2021.4.0/wrf_cmaq/wrf-4.2/wrf_data
   π2.0    : /lustre/opt/contribute/cascadelake/wrf_cmaq/wrf_data
   ARM     : 同π2.0
   
算例目录

.. code:: bash
               
   [hpc@node234 wrf-4.2]$ tree wrf_data/
   wrf_data/
   ├── fnl_20161006_00_00.grib2
   ├── fnl_20161006_06_00.grib2
   ├── fnl_20161006_12_00.grib2
   ├── fnl_20161006_18_00.grib2
   ├── fnl_20161007_00_00.grib2
   ├── fnl_20161007_06_00.grib2
   ├── fnl_20161007_12_00.grib2
   ├── fnl_20161007_18_00.grib2
   └── fnl_20161008_00_00.grib2

思源一号和π2.0两个集群上的数据均是模拟2016年10月06日00点至2016年10月08日0点的气象数据
   
geog_data_path的位置
--------------------

.. code:: bash

   思源一号 : /dssg/opt/icelake/linux-centos8-icelake/oneapi-2021.4.0/wrf_cmaq/geo/geog
   π2.0    : /lustre/opt/contribute/cascadelake/wrf_cmaq/geo

集群上的WRF和WPS
-----------------------

- `思源一号上的WRF和WPS`_
- `π2.0上的WRF和WPS`_

.. _思源一号上的WRF和WPS:

思源一号上的WRF和WPS
---------------------
   
自定义编译WRF和WPS
~~~~~~~~~~~~~~~~~~~

思源一号上已部署所依赖的库及版本
>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

.. code:: bash

   hdf5-1.10.5             
   libpng-1.6.37 
   netcdf-c-4.8.0
   netcdf-fortran-4.5.3         
   zlib-1.2.13
   jasper-1.900.1


自定义编译WRF
>>>>>>>>>>>>>
申请计算节点用于编译

.. code:: bash

   srun -N 1 -n 1 -c 20 -p 64c512g --pty /bin/bash

编译WRF前导入所需的环境变量

.. code:: bash

   module load oneapi
   export CC=icc
   export FC=ifort
   export F90=ifort
   export CXX=icpc
   export CPP="icpc -E"
   export DIR=/dssg/share/sample/wrf/WRF_4.1.1_Intel/wrflibs
   export PATH=$DIR/netcdf/bin:$DIR/hdf5-1.10.5/bin:$DIR/libpng-1.6.37/bin:$DIR/zlib-1.2.13/bin:$PATH
   export LD_LIBRARY_PATH=$DIR/netcdf/lib:$DIR/hdf5-1.10.5/lib:$DIR/libpng-1.6.37/lib64:$DIR/zlib-1.2.13/lib:$LD_LIBRARY_PATH
   export NETCDF=$DIR/netcdf
   export HDF5=$DIR/hdf5-1.10.5

拷贝WRF源码并进行configure配置选择

.. code:: bash

   cp /dssg/share/sample/wrf/WRF_4.1.1_Intel/src/v4.2.2.tar.gz .
   tar xvf v4.2.2.tar.gz
   cd WRF-4.2.2/
   ./configure 
   
本例使用 Intel 编译器进行多进程并行计算。请按编译器名称选择 ``INTEL (ifort/icc)`` 对应的 ``dmpar``。下面节选 WRF 4.2.2 的 Linux x86_64 菜单，应选第 15 项。其他版本的编号可能不同。

.. code:: text

   13. (serial)  14. (smpar)  15. (dmpar)  16. (dm+sm)   INTEL (ifort/icc)

修改configure.wrf

.. code:: bash

   DM_FC               = mpiifort
   DM_CC               = mpiicc

编译em_real

.. code:: bash

   ./compile em_real > compile.log 2>&1

检查本次生成的 ``compile.log`` 和 ``main/`` 目录下的可执行文件。成功编译时日志包含

.. code:: bash

   --->                  Executables successfully built                  <---
 
   -rwxrwxr-x 1 hpcxdy hpcxdy 48398000 Oct 22 10:19 main/ndown.exe
   -rwxrwxr-x 1 hpcxdy hpcxdy 48388496 Oct 22 10:19 main/real.exe
   -rwxrwxr-x 1 hpcxdy hpcxdy 47734360 Oct 22 10:19 main/tc.exe
   -rwxrwxr-x 1 hpcxdy hpcxdy 52544272 Oct 22 10:18 main/wrf.exe
   
   ==========================================================================

自定义编译WPS
>>>>>>>>>>>>>>>
   
在上一步编译完成的 ``WRF-4.2.2`` 目录下记录其绝对路径，再返回上级目录，使 WPS 与 WRF 位于同一层。

.. code:: bash
               
   export WRF_DIR="$PWD"
   cd ..
   export JASPERLIB=$DIR/jasper-1.900.1/lib/
   export JASPERINC=$DIR/jasper-1.900.1/include/
    
拷贝WPS源码

.. code:: bash

   cp /dssg/share/sample/wrf/src/v4.2.tar.gz .
   tar xvf v4.2.tar.gz
   cd WPS-4.2/
   ./configure
   
本例输入为 ``.grib2`` 文件。使用 Intel 编译器并行编译时，应选择支持 GRIB2 的 ``dmpar``（下表第 19 项）。第 20 项 ``dmpar_NO_GRIB2`` 不支持本例数据。若菜单编号不同，请以选项名称为准。

.. code:: bash

      Please select from among the following supported platforms.

      1.  Linux x86_64, gfortran    (serial)
      2.  Linux x86_64, gfortran    (serial_NO_GRIB2)
      3.  Linux x86_64, gfortran    (dmpar)
      4.  Linux x86_64, gfortran    (dmpar_NO_GRIB2)
      5.  Linux x86_64, PGI compiler   (serial)
      6.  Linux x86_64, PGI compiler   (serial_NO_GRIB2)
      7.  Linux x86_64, PGI compiler   (dmpar)
      8.  Linux x86_64, PGI compiler   (dmpar_NO_GRIB2)
      9.  Linux x86_64, PGI compiler, SGI MPT   (serial)
      10.  Linux x86_64, PGI compiler, SGI MPT   (serial_NO_GRIB2)
      11.  Linux x86_64, PGI compiler, SGI MPT   (dmpar)
      12.  Linux x86_64, PGI compiler, SGI MPT   (dmpar_NO_GRIB2)
      13.  Linux x86_64, IA64 and Opteron    (serial)
      14.  Linux x86_64, IA64 and Opteron    (serial_NO_GRIB2)
      15.  Linux x86_64, IA64 and Opteron    (dmpar)
      16.  Linux x86_64, IA64 and Opteron    (dmpar_NO_GRIB2)
      17.  Linux x86_64, Intel compiler    (serial)
      18.  Linux x86_64, Intel compiler    (serial_NO_GRIB2)
      19.  Linux x86_64, Intel compiler    (dmpar)
      20.  Linux x86_64, Intel compiler    (dmpar_NO_GRIB2)
      21.  Linux x86_64, Intel compiler, SGI MPT    (serial)
      22.  Linux x86_64, Intel compiler, SGI MPT    (serial_NO_GRIB2)
      23.  Linux x86_64, Intel compiler, SGI MPT    (dmpar)
      24.  Linux x86_64, Intel compiler, SGI MPT    (dmpar_NO_GRIB2)
      25.  Linux x86_64, Intel compiler, IBM POE    (serial)
      26.  Linux x86_64, Intel compiler, IBM POE    (serial_NO_GRIB2)
      27.  Linux x86_64, Intel compiler, IBM POE    (dmpar)
      28.  Linux x86_64, Intel compiler, IBM POE    (dmpar_NO_GRIB2)
      29.  Linux x86_64 g95 compiler     (serial)
      30.  Linux x86_64 g95 compiler     (serial_NO_GRIB2)
      31.  Linux x86_64 g95 compiler     (dmpar)
      32.  Linux x86_64 g95 compiler     (dmpar_NO_GRIB2)
      33.  Cray XE/XC CLE/Linux x86_64, Cray compiler   (serial)
      34.  Cray XE/XC CLE/Linux x86_64, Cray compiler   (serial_NO_GRIB2)
      35.  Cray XE/XC CLE/Linux x86_64, Cray compiler   (dmpar)
      36.  Cray XE/XC CLE/Linux x86_64, Cray compiler   (dmpar_NO_GRIB2)
      37.  Cray XC CLE/Linux x86_64, Intel compiler   (serial)
      38.  Cray XC CLE/Linux x86_64, Intel compiler   (serial_NO_GRIB2)
      39.  Cray XC CLE/Linux x86_64, Intel compiler   (dmpar)
      40.  Cray XC CLE/Linux x86_64, Intel compiler   (dmpar_NO_GRIB2)

修改configure.wps

.. code:: bash

   DM_FC               = mpiifort
   DM_CC               = mpiicc

编译安装

.. code:: bash

   ./compile

编译后确认 ``geogrid.exe``、``ungrib.exe`` 和 ``metgrid.exe`` 均已生成。请用 ``exit`` 退出交互式作业。

使用预编译版本时的注意事项
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

下列各平台的脚本按步骤分别提交。每段 ``#!/bin/bash`` 开头的脚本应保存为单独的文件，用 ``sbatch`` 提交。提交成功只表示进入调度系统，开始下一步前请检查上一步的日志和输出。

- 请在独立的算例副本中操作。``link_grib.csh`` 会重建当前目录的 ``GRIBFILE.*`` 链接。该步骤和串行的 ``ungrib.exe`` 各使用一个任务。请按输入规模核对内存配额。
- ``geogrid.exe``、``metgrid.exe`` 和 ``real.exe`` 直接执行时只启动一个进程。若要使用多个 MPI 进程，请先确认实际模块为 ``dmpar`` 版本，再按对应的 MPI 启动方式运行。仅修改 ``--ntasks-per-node`` 不会自动并行。
- 检查各阶段的 ``Successful completion`` 信息。本例单个区域从 10 月 6 日 00 时到 8 日 00 时，每 6 小时一个时次，含首尾共应得到 9 个 ``met_em.d01.*`` 文件。
- 运行 ``wrf.exe`` 前，先确认 ``real.exe`` 日志出现 ``SUCCESS EM_REAL INIT`` 并生成 ``wrfinput_d01`` 和 ``wrfbdy_d01``。并行计算完成后，检查本次的 ``rsl.out.0000`` 是否包含 ``SUCCESS COMPLETE WRF``。

详见官方的 `WPS 使用指南 <https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/wps.html>`__ 和 `WRF 运行指南 <https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/running_wrf.html>`__。

思源一号上使用预编译的WRF和WPS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

先用WPS处理数据
>>>>>>>>>>>>>>>>>

1. 由于WPS处理数据需要复杂的文件依赖关系，可先拷贝WPS目录中的文件到本地

.. code:: bash

   mkdir -p ~/data && mkdir ~/data/WRF && cd ~/data/WRF && \
       cp -r /dssg/opt/icelake/linux-centos8-icelake/oneapi-2021.4.0/wrf_cmaq/wrf-4.2/WPS-4.2 ./
 
2. 拷贝数据到WPS目录中进行数据处理

.. code:: bash

   cd WPS-4.2 && \
       cp -r /dssg/opt/icelake/linux-centos8-icelake/oneapi-2021.4.0/wrf_cmaq/wrf-4.2/wrf_data/* ./
   
3. namelist.wps文件内容设置如下：

.. code:: bash

   &share
   wrf_core = 'ARW',
   max_dom = 1,
   start_date = '2016-10-06_00:00:00'
   end_date   = '2016-10-08_00:00:00'
   interval_seconds = 21600
   io_form_geogrid = 2,
  /

  &geogrid
   parent_id         =   1,
   parent_grid_ratio =   1,
   i_parent_start    =   1,
   j_parent_start    =   1,
   e_we              =  515,
   e_sn              =  515,
   !
   !!!!!!!!!!!!!!!!!!!!!!!!!!!! IMPORTANT NOTE !!!!!!!!!!!!!!!!!!!!!!!!!!!!
   ! The default datasets used to produce the MAXSNOALB and ALBEDO12M
   ! fields have changed in WPS v4.0. These fields are now interpolated
   ! from MODIS-based datasets.
   !
   ! To match the output given by the default namelist.wps in WPS v3.9.1,
   ! the following setting for geog_data_res may be used:
   !
   ! geog_data_res = 'maxsnowalb_ncep+albedo_ncep+default',     'maxsnowalb_ncep+albedo_ncep+default', 
   !
   !!!!!!!!!!!!!!!!!!!!!!!!!!!! IMPORTANT NOTE !!!!!!!!!!!!!!!!!!!!!!!!!!!!
   !
   geog_data_res = 'default','default',
   dx = 12000,
   dy = 12000,
   map_proj = 'lambert',
   ref_lat   =  31.00,
   ref_lon   = 120.00,
   ref_x = 351
   ref_y = 208
   truelat1  =  30.0,
   truelat2  =  60.0,
   stand_lon = 120.0,
   geog_data_path = '/dssg/opt/icelake/linux-centos8-icelake/oneapi-2021.4.0/wrf_cmaq/geo/geog/'
  /

  &ungrib
   out_format = 'WPS',
   prefix = 'FILE',
  /

  &metgrid
   fg_name = 'FILE'
   io_form_metgrid = 2, 
  /
  
4. 运行geogrid.exe程序定义模型投影、区域范围，嵌套关系，对地表参数进行插值。

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=64c512g 
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=64
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load oneapi
   module load wps
   geogrid.exe 
   
5.根据模拟时期选择文件

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=64c512g 
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load oneapi
   module load wps
   ./link_grib.csh fnl_2016100*.grib2 && cp ungrib/Variable_Tables/Vtable.GFS Vtable

6.从grib数据中提取所需要的气象参数

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=64c512g 
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load oneapi
   module load wps
   ungrib.exe 
   
7.将气象参数插值到模拟区域

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=64c512g 
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=64
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load oneapi
   module load wps
   metgrid.exe 

WRF运行
>>>>>>>>

1. 由于WRF运行数据需要复杂的文件依赖关系，可先拷贝WRF目录中必要的文件到本地

.. code:: bash

   cd ~/data/WRF && mkdir WRF-4.2.1 && cd WRF-4.2.1 && \
       cp -r /dssg/opt/icelake/linux-centos8-icelake/oneapi-2021.4.0/wrf_cmaq/wrf-4.2/WRF-4.2.1/run/* ./

2. 拷贝WPS生成的met文件到WRF-4.2.1目录

.. code:: bash

   cp -r ../WPS-4.2/met_em.d01.2016-10-0* ./
   
3. namelist.input文件内容设置如下，参数需要与wps的namelist.wps参数一致：

.. code:: bash

    &time_control
    run_days                            = 2,
    run_hours                           = 0,
    run_minutes                         = 0,
    run_seconds                         = 0,
    start_year                          = 2016,
    start_month                         = 10,
    start_day                           = 06,
    start_hour                          = 00,
    end_year                            = 2016,
    end_month                           = 10,
    end_day                             = 08,
    end_hour                            = 00,
    interval_seconds                    = 21600
    input_from_file                     = .true.,.true.,
    history_interval                    = 60,   60,
    frames_per_outfile                  = 12,   12,
    restart                             = .false.,
    restart_interval                    = 5000,
    io_form_history                     = 2
    io_form_restart                     = 2
    io_form_input                       = 2
    io_form_boundary                    = 2
    /

    &domains
    time_step                           = 60,
    time_step_fract_num                 = 0,
    time_step_fract_den                 = 1,
    max_dom                             = 1,
    e_we                                = 515,    112,
    e_sn                                = 515,    97,
    e_vert                              = 33,    33,
    p_top_requested                     = 5000,
    num_metgrid_levels                  = 32,
    num_metgrid_soil_levels             = 4,
    dx                                  = 12000,
    dy                                  = 12000,
    grid_id                             = 1,     2,
    parent_id                           = 0,     1,
    i_parent_start                      = 1,     31,
    j_parent_start                      = 1,     17,
    parent_grid_ratio                   = 1,     3,
    parent_time_step_ratio              = 1,     3,
    feedback                            = 1,
    smooth_option                       = 0
    /

    &physics
    physics_suite                       = 'tropical'
    mp_physics                          = 6,    -1,
    cu_physics                          = 16,    -1,
    ra_lw_physics                       = 4,    -1,
    ra_sw_physics                       = 4,    -1,
    bl_pbl_physics                      = 8,    8,
    sf_sfclay_physics                   = 1,    1,
    sf_surface_physics                  = 2,    -1,
    radt                                = 12,    30,
    bldt                                = 0,     0,
    cudt                                = 5,     5,
    icloud                              = 1,
    num_land_cat                        = 21,
    sf_urban_physics                    = 0,     0,     0,
    /

    &fdda
    /

    &dynamics
    hybrid_opt                          = 2, 
    w_damping                           = 0,
    diff_opt                            = 1,      1,
    km_opt                              = 4,      4,
    diff_6th_opt                        = 0,      0,
    diff_6th_factor                     = 0.12,   0.12,
    base_temp                           = 290.
    damp_opt                            = 3,
    zdamp                               = 5000.,  5000.,
    dampcoef                            = 0.2,    0.2,
    khdif                               = 0,      0,
    kvdif                               = 0,      0,
    non_hydrostatic                     = .true., .true.,
    moist_adv_opt                       = 1,      1,     
    scalar_adv_opt                      = 1,      1,     
    gwd_opt                             = 0,      1,
    /

    &bdy_control
    spec_bdy_width                      = 5,
    specified                           = .true.
    /

    &grib2
    /

    &namelist_quilt
    nio_tasks_per_group = 0,
    nio_groups = 1,
    /
   

4. 运行real.exe程序，脚本如下：

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=64c512g 
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=64
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   
   module load oneapi
   module load wrf
   ulimit -s unlimited
   real.exe
  
5. 运行wrf.exe程序，脚本如下，该部分是最终也是最耗时的执行程序。

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=64c512g 
   #SBATCH -N 4
   #SBATCH --ntasks-per-node=64
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err

   module load oneapi
   module load wrf
   ulimit -s unlimited
   mpirun wrf.exe

.. _π2.0上的WRF和WPS:

π2.0上的WRF和WPS
--------------------

π2.0上先用WPS处理数据 
~~~~~~~~~~~~~~~~~~~~~~

1. 由于WPS处理数据需要复杂的文件依赖关系，可先拷贝WPS目录中的文件到本地

.. code:: bash

   mkdir -p ~/data && mkdir ~/data/WRF && cd ~/data/WRF && \
       cp -r /lustre/opt/contribute/cascadelake/wrf_cmaq/packet_1/WPS-4.3.1 ./
 
2. 拷贝数据到WPS目录中进行数据处理

.. code:: bash

   cd WPS-4.3.1 && \
       cp -r /lustre/opt/contribute/cascadelake/wrf_cmaq/wrf_data/* ./
   
3. namelist.wps文件内容设置如下：

.. code:: bash

   &share
   wrf_core = 'ARW',
   max_dom = 1,
   start_date = '2016-10-06_00:00:00'
   end_date   = '2016-10-08_00:00:00'
   interval_seconds = 21600
   io_form_geogrid = 2,
  /

  &geogrid
   parent_id         =   1,
   parent_grid_ratio =   1,
   i_parent_start    =   1,
   j_parent_start    =   1,
   e_we              =  515,
   e_sn              =  515,
   !
   !!!!!!!!!!!!!!!!!!!!!!!!!!!! IMPORTANT NOTE !!!!!!!!!!!!!!!!!!!!!!!!!!!!
   ! The default datasets used to produce the MAXSNOALB and ALBEDO12M
   ! fields have changed in WPS v4.0. These fields are now interpolated
   ! from MODIS-based datasets.
   !
   ! To match the output given by the default namelist.wps in WPS v3.9.1,
   ! the following setting for geog_data_res may be used:
   !
   ! geog_data_res = 'maxsnowalb_ncep+albedo_ncep+default',     'maxsnowalb_ncep+albedo_ncep+default', 
   !
   !!!!!!!!!!!!!!!!!!!!!!!!!!!! IMPORTANT NOTE !!!!!!!!!!!!!!!!!!!!!!!!!!!!
   !
   geog_data_res = 'default','default',
   dx = 12000,
   dy = 12000,
   map_proj = 'lambert',
   ref_lat   =  31.00,
   ref_lon   = 120.00,
   ref_x = 351
   ref_y = 208
   truelat1  =  30.0,
   truelat2  =  60.0,
   stand_lon = 120.0,
   geog_data_path = '/lustre/opt/contribute/cascadelake/wrf_cmaq/geo/'
  /

  &ungrib
   out_format = 'WPS',
   prefix = 'FILE',
  /

  &metgrid
   fg_name = 'FILE'
   io_form_metgrid = 2, 
  /
  
4. 运行geogrid.exe程序定义模型投影、区域范围，嵌套关系，对地表参数进行插值。

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=cpu
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=40
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load wrf/4.3.1-intel-2021.4.0
   
   geogrid.exe 
   
5.根据模拟时期选择文件

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=cpu
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load wrf/4.3.1-intel-2021.4.0
   
   ./link_grib.csh fnl_2016100*.grib2 && cp ungrib/Variable_Tables/Vtable.GFS Vtable

6.从grib数据中提取所需要的气象参数

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=cpu
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=1
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load wrf/4.3.1-intel-2021.4.0
   
   ungrib.exe 
   
7.将气象参数插值到模拟区域

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=cpu
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=40
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load wrf/4.3.1-intel-2021.4.0
   
   metgrid.exe 

π2.0上运行WRF
~~~~~~~~~~~~~~~~

1. 由于WRF运行数据需要复杂的文件依赖关系，可先拷贝WRF目录中必要的文件到本地

.. code:: bash

   cd ~/data/WRF && mkdir WRF-4.3.1 && cd WRF-4.3.1 && \
       cp -r /lustre/opt/contribute/cascadelake/wrf_cmaq/packet_1/WRF-master/run/* ./

2. 拷贝WPS生成的met文件到WRF-4.3.1目录

.. code:: bash

   cp -r  ~/data/WRF/WPS-4.3.1/met_em.d*  ./
   
3. namelist.input文件内容设置如下，参数需要与wps的namelist.wps参数一致：

.. code:: bash

    &time_control
    run_days                            = 2,
    run_hours                           = 0,
    run_minutes                         = 0,
    run_seconds                         = 0,
    start_year                          = 2016,
    start_month                         = 10,
    start_day                           = 06,
    start_hour                          = 00,
    end_year                            = 2016,
    end_month                           = 10,
    end_day                             = 08,
    end_hour                            = 00,
    interval_seconds                    = 21600
    input_from_file                     = .true.,.true.,
    history_interval                    = 60,   60,
    frames_per_outfile                  = 12,   12,
    restart                             = .false.,
    restart_interval                    = 5000,
    io_form_history                     = 2
    io_form_restart                     = 2
    io_form_input                       = 2
    io_form_boundary                    = 2
    /

    &domains
    time_step                           = 60,
    time_step_fract_num                 = 0,
    time_step_fract_den                 = 1,
    max_dom                             = 1,
    e_we                                = 515,    112,
    e_sn                                = 515,    97,
    e_vert                              = 33,    33,
    p_top_requested                     = 5000,
    num_metgrid_levels                  = 32,
    num_metgrid_soil_levels             = 4,
    dx                                  = 12000,
    dy                                  = 12000,
    grid_id                             = 1,     2,
    parent_id                           = 0,     1,
    i_parent_start                      = 1,     31,
    j_parent_start                      = 1,     17,
    parent_grid_ratio                   = 1,     3,
    parent_time_step_ratio              = 1,     3,
    feedback                            = 1,
    smooth_option                       = 0
    /

    &physics
    physics_suite                       = 'tropical'
    mp_physics                          = 6,    -1,
    cu_physics                          = 16,    -1,
    ra_lw_physics                       = 4,    -1,
    ra_sw_physics                       = 4,    -1,
    bl_pbl_physics                      = 8,    8,
    sf_sfclay_physics                   = 1,    1,
    sf_surface_physics                  = 2,    -1,
    radt                                = 12,    30,
    bldt                                = 0,     0,
    cudt                                = 5,     5,
    icloud                              = 1,
    num_land_cat                        = 21,
    sf_urban_physics                    = 0,     0,     0,
    /

    &fdda
    /

    &dynamics
    hybrid_opt                          = 2, 
    w_damping                           = 0,
    diff_opt                            = 1,      1,
    km_opt                              = 4,      4,
    diff_6th_opt                        = 0,      0,
    diff_6th_factor                     = 0.12,   0.12,
    base_temp                           = 290.
    damp_opt                            = 3,
    zdamp                               = 5000.,  5000.,
    dampcoef                            = 0.2,    0.2,
    khdif                               = 0,      0,
    kvdif                               = 0,      0,
    non_hydrostatic                     = .true., .true.,
    moist_adv_opt                       = 1,      1,     
    scalar_adv_opt                      = 1,      1,     
    gwd_opt                             = 0,      1,
    /

    &bdy_control
    spec_bdy_width                      = 5,
    specified                           = .true.
    /

    &grib2
    /

    &namelist_quilt
    nio_tasks_per_group = 0,
    nio_groups = 1,
    /
   

4. 运行real.exe程序，脚本如下：

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=cpu
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=40
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load wrf/4.3.1-intel-2021.4.0
   ulimit -s unlimited
   real.exe
  
5. 运行wrf.exe程序，脚本如下，该部分是最终也是最耗时的执行程序。

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=cpu
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=40
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load wrf/4.3.1-intel-2021.4.0
   ulimit -s unlimited
   mpirun wrf.exe

ARM上运行WRF
~~~~~~~~~~~~~~~~

以下假设已准备好与本例设置一致的 WPS 输出，且 ARM 节点能读取这些数据和运行所需的文件。若已在 π2.0 运行过算例，请为 ARM 新建独立的运行目录，避免混用结果。

1. 由于WRF运行数据需要复杂的文件依赖关系，可先拷贝WRF目录中必要的文件到本地

.. code:: bash

   cd ~/data/WRF && mkdir WRF-4.3.1 && cd WRF-4.3.1 && \
       cp -r /lustre/opt/contribute/cascadelake/wrf_cmaq/packet_1/WRF-master/run/* ./

2. 拷贝WPS生成的met文件到WRF-4.3.1目录

.. code:: bash

   cp -r  ~/data/WRF/WPS-4.3.1/met_em.d*  ./
   
3. namelist.input文件内容设置如下，参数需要与wps的namelist.wps参数一致：

.. code:: bash

    &time_control
    run_days                            = 2,
    run_hours                           = 0,
    run_minutes                         = 0,
    run_seconds                         = 0,
    start_year                          = 2016,
    start_month                         = 10,
    start_day                           = 06,
    start_hour                          = 00,
    end_year                            = 2016,
    end_month                           = 10,
    end_day                             = 08,
    end_hour                            = 00,
    interval_seconds                    = 21600
    input_from_file                     = .true.,.true.,
    history_interval                    = 60,   60,
    frames_per_outfile                  = 12,   12,
    restart                             = .false.,
    restart_interval                    = 5000,
    io_form_history                     = 2
    io_form_restart                     = 2
    io_form_input                       = 2
    io_form_boundary                    = 2
    /

    &domains
    time_step                           = 60,
    time_step_fract_num                 = 0,
    time_step_fract_den                 = 1,
    max_dom                             = 1,
    e_we                                = 515,    112,
    e_sn                                = 515,    97,
    e_vert                              = 33,    33,
    p_top_requested                     = 5000,
    num_metgrid_levels                  = 32,
    num_metgrid_soil_levels             = 4,
    dx                                  = 12000,
    dy                                  = 12000,
    grid_id                             = 1,     2,
    parent_id                           = 0,     1,
    i_parent_start                      = 1,     31,
    j_parent_start                      = 1,     17,
    parent_grid_ratio                   = 1,     3,
    parent_time_step_ratio              = 1,     3,
    feedback                            = 1,
    smooth_option                       = 0
    /

    &physics
    physics_suite                       = 'tropical'
    mp_physics                          = 6,    -1,
    cu_physics                          = 16,    -1,
    ra_lw_physics                       = 4,    -1,
    ra_sw_physics                       = 4,    -1,
    bl_pbl_physics                      = 8,    8,
    sf_sfclay_physics                   = 1,    1,
    sf_surface_physics                  = 2,    -1,
    radt                                = 12,    30,
    bldt                                = 0,     0,
    cudt                                = 5,     5,
    icloud                              = 1,
    num_land_cat                        = 21,
    sf_urban_physics                    = 0,     0,     0,
    /

    &fdda
    /

    &dynamics
    hybrid_opt                          = 2, 
    w_damping                           = 0,
    diff_opt                            = 1,      1,
    km_opt                              = 4,      4,
    diff_6th_opt                        = 0,      0,
    diff_6th_factor                     = 0.12,   0.12,
    base_temp                           = 290.
    damp_opt                            = 3,
    zdamp                               = 5000.,  5000.,
    dampcoef                            = 0.2,    0.2,
    khdif                               = 0,      0,
    kvdif                               = 0,      0,
    non_hydrostatic                     = .true., .true.,
    moist_adv_opt                       = 1,      1,     
    scalar_adv_opt                      = 1,      1,     
    gwd_opt                             = 0,      1,
    /

    &bdy_control
    spec_bdy_width                      = 5,
    specified                           = .true.
    /

    &grib2
    /

    &namelist_quilt
    nio_tasks_per_group = 0,
    nio_groups = 1,
    /
   

4. 运行real.exe程序，脚本如下：

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=arm128c256g
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=128
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load wrf/4.5.1-gcc-10.3.1
   ulimit -s unlimited
   real.exe
  
5. 运行wrf.exe程序，脚本如下，该部分是最终也是最耗时的执行程序。

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=test
   #SBATCH --partition=arm128c256g
   #SBATCH -N 1
   #SBATCH --ntasks-per-node=128
   #SBATCH --output=%j.out
   #SBATCH --error=%j.err
   module load wrf/4.5.1-gcc-10.3.1
   ulimit -s unlimited
   mpirun wrf.exe


运行时间（时:分:秒）
------------------------------

思源一号上WRF的运行时间
~~~~~~~~~~~~~~~~~~~~~~~~~

+------------------------------------------------+
|              wrf/4.2.1-oneapi-2021.4.0         |
+=============+==========+===========+===========+
| 核数        | 64       | 128       | 256       |
+-------------+----------+-----------+-----------+
| Exec time   | 0:36:21  | 0:18:05   | 0:10:44   |
+-------------+----------+-----------+-----------+

π2.0上WRF的运行时间
~~~~~~~~~~~~~~~~~~~~

+------------------------------------------------+
|           wrf/4.3.1-intel-2021.4.0             |
+=============+==========+===========+===========+
| 核数        | 40       | 80        | 160       |
+-------------+----------+-----------+-----------+
| Exec time   | 1:10:28  | 0:42:22   | 0:26:01   |
+-------------+----------+-----------+-----------+

ARM上WRF的运行时间
~~~~~~~~~~~~~~~~~~~~

+------------------------------------------------+
|           wrf/4.5.1-gcc-10.3.1                 |
+=============+==========+===========+===========+
| 核数        | 64       | 128       | 256       |
+-------------+----------+-----------+-----------+
| Exec time   | 1:48:51  | 1:00:02   | 0:50:49   |
+-------------+----------+-----------+-----------+

参考资料
--------

-  `WRF 官网 <https://www.mmm.ucar.edu/weather-research-and-forecasting-model>`__
