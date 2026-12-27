.. _numba:

Numba
==========

简介
----

Numba是一款可以将python函数编译为机器代码的JIT编译器，经过Numba编译的python代码(仅限数组运算)，其运行速度可以接近C或FORTRAN语言。





Numba安装以及使用说明
-----------------------------

思源一号上的Numba
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. 先创建一个目录Numbatest并进入该目录：

.. code::

    mkdir Numbatest
    cd Numbatest

2. 申请计算资源并通过conda安装Numba

.. code::

    srun -p 64c512g -N 1 -n 1 -c 2 --pty /bin/bash
    module load miniconda3
    conda create -n numbatest
    source activate numbatest
    conda install -c conda-forge numba

确认安装成功后，执行 ``exit`` 退出交互式作业。返回登录节点后，在第 1 步创建的目录中继续。

3. 在该目录下创建如下测试文件test.py。下面的两个 JIT 函数均设为 ``parallel=False``，第三个函数也只使用普通循环。首次测试使用 100 万个元素和一个任务，避免同时保留三份过大的结果列表。

.. code::

    import numba as nb
    import numpy as np
    from numba.typed import List
    import time


    @nb.jit('List(f4)(f4[:], f4[:], i4)', nopython=True, cache=True, parallel=False)
    def fun1(a, b, len):
        res = []
        for i in range(len):
            res.append(a[i]+b[i])
        return res
    @nb.jit('ListType(f4)(f4[:], f4[:], i4)', nopython=True, cache=True, parallel=False)
    def fun2(a, b, len):
        res = List()
        for i in range(len):
            res.append(a[i]+b[i])
        return res

    def fun3(a, b, len):
        res = []
        for i in range(len):
            res.append(a[i]+b[i])
        return res

    if __name__ == '__main__':
        len = 1000000
        a = np.random.randn(len).astype(np.float32)
        b = np.random.randn(len).astype(np.float32)
        t1 = time.time()
        c1 = fun1(a, b, len)
        t2 = time.time()
        c2 = fun2(a, b, len)
        t3 = time.time()
        c3 = fun3(a, b, len)
        t4 = time.time()

        print(f'fun1 cost: {t2-t1}s, \nfun2 cost: {t3-t2}s, \nfun3 cost: {t4-t3}s.')



4. 在该目录下创建如下作业提交脚本numbatest.slurm:

.. code::

    #!/bin/bash

    #SBATCH --job-name=numbatest      # 作业名
    #SBATCH --partition=64c512g      # 64c512g队列
    #SBATCH -N 1
    #SBATCH -n 1
    #SBATCH --output=%j.out
    #SBATCH --error=%j.err

    ulimit -s unlimited
    ulimit -l unlimited

    module load miniconda3
    source activate numbatest || exit 1

    python3 test.py

5. 使用如下命令提交作业：

.. code::

  sbatch numbatest.slurm

6. 作业完成后在 ``.out`` 文件中查看三段耗时。以下是原 1 亿个元素的历史输出，仅展示格式，不能与上面缩小后的算例直接比较。

.. code::

    fun1 cost: 2.0397536754608154s,
    fun2 cost: 1.9905965328216553s,
    fun3 cost: 17.56288480758667s.




pi2.0上的Numba
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. 此步骤和上文完全相同；



2. 申请计算资源并通过conda安装numba

.. code::

    srun -p cpu -N 1 -n 1 -c 2 --pty /bin/bash
    module load miniconda3
    conda create -n numbatest
    source activate numbatest
    conda install -c conda-forge numba

确认安装成功后，执行 ``exit`` 退出交互式作业。返回登录节点后，在第 1 步创建的目录中继续。

3. 此步骤和上文完全相同；

4. 在该目录下创建如下作业提交脚本numbatest.slurm:

.. code::

    #!/bin/bash

    #SBATCH --job-name=numbatest      # 作业名
    #SBATCH --partition=cpu        # cpu队列
    #SBATCH -N 1
    #SBATCH -n 1
    #SBATCH --output=%j.out
    #SBATCH --error=%j.err

    ulimit -s unlimited
    ulimit -l unlimited

    module load miniconda3
    source activate numbatest || exit 1

    python3 test.py


5. 此步骤和上文完全相同；
6. 此步骤和上文完全相同；









参考资料
-----------

-  `Numba 官网 <http://numba.pydata.org/>`__
-  `Numba github <https://github.com/numba/numba>`__
-  `Numba 知乎 <https://www.zhihu.com/tardis/bd/art/78882641?source_id=1001>`__

